package wan

// InfiniteTalk: a start image and a voice to a talking video as long as the
// voice, the way ComfyUI-WanVideoWrapper's multitalk_loop.py makes it in its
// "infinitetalk" mode. Wan 2.1 I2V with InfiniteTalk's audio attention
// samples the video in windows of Window frames. Each window after the first
// goes on from the last Motion frames of the one before, which it is given
// as known (their latent put over its first latent frames before every call
// and after every step) and remakes, and only the frames after them are
// kept.
//
// The card holds the talking DiT for the whole video with the VAE beside it,
// which encodes each window's condition and decodes its latent. The frames go
// out one by one as the decoder makes them, and only the last Motion of them
// are kept, for the next window.

import (
	"fmt"
	"image"
	"math"
	"runtime"
	"runtime/debug"
	"time"

	"github.com/ThiraSoft/golem/krea2"
	"github.com/ThiraSoft/golem/vk"
	"github.com/ThiraSoft/golem/wav2vec2"
)

// InfiniteTalk's defaults, as the wrapper's example workflow sets them.
const (
	DefaultTalkWindow = 81
	DefaultTalkMotion = 9
	DefaultTalkSteps  = 4
	DefaultTalkShift  = 11.0
	// TalkFPS is the frame rate of the video and of the audio features.
	TalkFPS = 25
	// talkRate is the voice's sample rate.
	talkRate = 16000
	// talkLUFS is the loudness the wrapper brings the voice to.
	talkLUFS = -23
)

// RequestError is a request Talk refuses for what it asks, as opposed to a
// failure of the files or the card.
type RequestError struct{ Err error }

func (e *RequestError) Error() string { return e.Err.Error() }
func (e *RequestError) Unwrap() error { return e.Err }

// TalkRequest is one talking video.
type TalkRequest struct {
	Image image.Image
	// Voice is the voice at 16 kHz, mono, in [-1, 1]. The video lasts as
	// long: ceil(seconds × 25) frames.
	Voice []float32
	// Prompt is what the video shows. Negative is not read: with
	// lightx2v's step distillation there is no guidance.
	Prompt, Negative string
	// Width and Height are the video's size, multiples of 16; 0 for 640.
	Width, Height int
	// Window is the frames sampled at once, 1 + 4k; Motion is how many of
	// a window's last frames the next one goes on from, 1 + 4k and fewer
	// than Window. A voice shorter than a window is made in one window cut
	// down to the voice.
	Window, Motion int
	// Attention selects self attention precision. Empty or "auto" uses
	// eight bits for long sequences. "fp16" always uses half precision.
	// "fp8" requests eight bits at any length, with the same fallback
	// as auto on unsupported cards or with GOLEM_WAN_FP16_ATTN set.
	Attention string
	Steps     int
	Shift     float32
	// AudioScale is how much of the audio attention is added; only 1, its
	// default, is supported.
	AudioScale float32
	Seed       uint64

	start []float32 // in tests, the start frame already sized
}

// talkCardSlack is what the talking DiT takes on the card besides its
// arena, its LoRA's room and the reserve, at the least: the weights outside
// the blocks and a slot for the blocks streamed from system memory (some
// 0.45 GB), with room to spare.
const talkCardSlack = 2 << 30

// settledFree is what the card has free once it has room for need, or
// after two seconds. The driver frees asynchronously: right after the VAE's
// trim the card read 3.3 GB short of what it read a second later.
func settledFree(d *vk.Device, need uint64) uint64 {
	free := d.DeviceLocalFree()
	for end := time.Now().Add(2 * time.Second); free != 0 && free < need && time.Now().Before(end); {
		time.Sleep(50 * time.Millisecond)
		free = d.DeviceLocalFree()
	}
	return free
}

// talkFrames is the frames a voice of n samples lasts: ceil(n × 25 / 16000).
func talkFrames(n int) int {
	return (n*TalkFPS + talkRate - 1) / talkRate
}

// talkWindows is where each window starts over a voice of frames frames:
// every window - motion frames, the last the first to reach the end, as
// multitalk_loop.py stops.
func talkWindows(frames, window, motion int) []int {
	starts := []int{0}
	for start := 0; start+window < frames; {
		start += window - motion
		starts = append(starts, start)
	}
	return starts
}

// talkSigmas is the wrapper's "euler" schedule: diffusers'
// FlowMatchEulerDiscreteScheduler at a shift, steps timesteps even from 1000
// to its smallest sigma, shifted (a second time), then zero.
func talkSigmas(steps int, shift float32) []float32 {
	sh := func(s float32) float32 { return shift * s / (1 + (shift-1)*s) }
	// The smallest of the training sigmas, 1/1000 shifted, in float32.
	smin := sh(float32(1) / 1000)
	hi, lo := 1000.0, float64(smin)*1000
	out := make([]float32, 0, steps+1)
	for i := 0; i < steps; i++ {
		t := hi
		switch {
		case i == steps-1 && steps > 1:
			t = lo
		case steps > 1:
			t = hi + float64(i)*(lo-hi)/float64(steps-1)
		}
		out = append(out, sh(float32(t/1000)))
	}
	return append(out, 0)
}

func (r TalkRequest) useAttn8(tokens int) bool {
	return r.Attention == "fp8" || (r.Attention != "fp16" && tokens >= 16384)
}

// resolveTalk fills in a request's defaults and checks it, the card left
// alone.
func (p *Pipeline) resolveTalk(r *TalkRequest) error {
	if r.Width == 0 {
		r.Width = DefaultWidth
	}
	if r.Height == 0 {
		r.Height = DefaultHeight
	}
	if r.Window == 0 {
		r.Window = DefaultTalkWindow
	}
	if r.Motion == 0 {
		r.Motion = DefaultTalkMotion
	}
	if r.Steps == 0 {
		r.Steps = DefaultTalkSteps
	}
	if r.Shift == 0 {
		r.Shift = DefaultTalkShift
	}
	if r.AudioScale == 0 {
		r.AudioScale = 1
	}
	switch {
	case p.o.Talk == (TalkFiles{}):
		return fmt.Errorf("wan: InfiniteTalk's files are not set")
	case r.Image == nil && r.start == nil:
		return fmt.Errorf("wan: no start image")
	case len(r.Voice) < talkRate/10:
		// wav2vec2's convolutions want some 400 samples; a tenth of a
		// second is less than a mouth moves in.
		return fmt.Errorf("wan: %d samples of voice, want a tenth of a second (%d) or more", len(r.Voice), talkRate/10)
	case r.Attention != "" && r.Attention != "auto" && r.Attention != "fp16" && r.Attention != "fp8":
		return fmt.Errorf("wan: attention %q, want auto, fp16 or fp8", r.Attention)
	case r.AudioScale != 1:
		return fmt.Errorf("wan: audio scale %g, only 1 is supported", r.AudioScale)
	case r.Width%16 != 0 || r.Height%16 != 0 || r.Width < 16 || r.Height < 16:
		return fmt.Errorf("wan: %d × %d, want multiples of 16", r.Width, r.Height)
	case r.Width*r.Height > 1280*720:
		return fmt.Errorf("wan: %d × %d is past 1280 × 720", r.Width, r.Height)
	case r.Window < 5 || (r.Window-1)%4 != 0:
		return fmt.Errorf("wan: windows of %d frames, want 1 + 4k from 5", r.Window)
	case r.Motion < 1 || (r.Motion-1)%4 != 0 || r.Motion >= r.Window:
		return fmt.Errorf("wan: going on from %d frames in windows of %d, want 1 + 4k and fewer", r.Motion, r.Window)
	case r.Steps < 1 || r.Steps > 100:
		return fmt.Errorf("wan: %d steps", r.Steps)
	case r.Shift < 0 || r.Shift > 100:
		return fmt.Errorf("wan: shift %g", r.Shift)
	}
	// A voice one window holds is made in a window as short as it allows.
	if frames := talkFrames(len(r.Voice)); frames <= r.Window {
		r.Window = 1 + 4*((frames-1+3)/4)
		r.Motion = min(r.Motion, r.Window-4)
	}
	perFrame := (r.Height / 16) * (r.Width / 16)
	T := 1 + (r.Window-1)/4
	limit := min(TalkMaxTokens(LightRank)/perFrame, talkMaxFrames)
	if T > limit {
		if limit < 2 {
			return fmt.Errorf("wan: %d × %d is past what the card holds in a window", r.Width, r.Height)
		}
		return fmt.Errorf("wan: windows of %d frames at %d × %d are past what the card holds: at most %d frames a window at that size",
			r.Window, r.Width, r.Height, 1+4*(limit-1))
	}
	return nil
}

// Talk makes the video and hands each frame to frame as the decoder makes
// it, at TalkFPS.
func (p *Pipeline) Talk(r TalkRequest, frame func(*image.NRGBA) error, progress func(stage string, done, total int)) error {
	if progress == nil {
		progress = func(string, int, int) {}
	}
	if err := p.resolveTalk(&r); err != nil {
		return &RequestError{err}
	}
	files := p.o.Talk
	// The size was checked for an arena with room for a LoRA of LightRank.
	if rank, err := loraRankOf(files.LoRA); err != nil {
		return err
	} else if rank > LightRank {
		return fmt.Errorf("wan: InfiniteTalk's LoRA %s has rank %d, at most %d", files.LoRA, rank, LightRank)
	}
	frames := talkFrames(len(r.Voice))
	starts := talkWindows(frames, r.Window, r.Motion)
	mark := time.Now()
	tick := func(part string) {
		if p.talkTimes != nil {
			p.talkTimes[part] += time.Since(mark)
		}
		mark = time.Now()
	}

	// The voice's features, then the projection that makes each window's
	// audio tokens out of them.
	progress("audio", 0, 1)
	emb, err := talkFeatures(files.Wav2Vec2, r.Voice, frames)
	if err != nil {
		return err
	}
	proj, err := OpenAudioProj(files.Model)
	if err != nil {
		return err
	}
	if p.talkFP8 {
		proj.roundFP8()
	}
	tick("audio")

	progress("text", 0, 1)
	conds, err := p.encode(r.Prompt)
	if err != nil {
		return err
	}
	tick("text")

	v, err := p.openVAE(r.Height, r.Width)
	if err != nil {
		return err
	}
	// The pipeline outlives the video: the VAE's working memory leaves the
	// card however Talk ends.
	defer v.Trim()
	T, h, w := 1+(r.Window-1)/4, r.Height/8, r.Width/8
	plane := T * h * w
	start := r.start
	if start == nil {
		start = StartFrame(r.Image, r.Width, r.Height)
	}
	// y, every window's: the start image and grey after it, as
	// multitalk_loop.py encodes cond_image for every window in this mode.
	// It is encoded before the DiT loads, the VAE's working memory given
	// back after it.
	cond := [][]float32{start}
	y, err := v.Encode(conditionFrames(cond, nil, r.Window), r.Height, r.Width)
	if err != nil {
		return err
	}
	latentIn(y)
	v.Trim()
	tick("vae open, y")

	// The DiT and VAE alternate. Keep their weights, but only one set
	// of working buffers. Count only the DiT arena as reusable space:
	// the attention scratch buffer is additional headroom at decode.
	arena := arenaBytes(plane/4, LightRank, true)
	peak := v.Peak()
	reserve := ditReserve + max(peak, arena) - arena
	need := reserve + arena + loraBytes(LightRank) + talkCardSlack
	if free := settledFree(p.d, need); free != 0 && need > free {
		return fmt.Errorf("wan: %d × %d in windows of %d frames wants %d MB of the card beside the talking DiT, %d MB are free",
			r.Width, r.Height, r.Window, need>>20, free>>20)
	}

	progress("load", 0, 1)
	l, err := OpenLoRA(files.LoRA)
	if err != nil {
		return err
	}
	m, err := OpenTalkDiT(p.d, files.Base, files.Model, plane/4, reserve, LightRank)
	if err != nil {
		return err
	}
	defer m.Close()
	m.Attn8 = r.useAttn8(plane / 4)
	err = m.SetLoRA(l, 1)
	l = nil
	runtime.GC()
	debug.FreeOSMemory()
	if err != nil {
		return err
	}
	// A trim releases memory asynchronously. Never start the next
	// allocation if the driver has not returned the previous one.
	room := func(stage string, bytes uint64) error {
		want := bytes + ditReserve
		if free := settledFree(p.d, want); free != 0 && free < want {
			return fmt.Errorf("wan: %s needs %d MiB free, have %d MiB", stage, want>>20, free>>20)
		}
		return nil
	}
	tick("load")
	if p.talkTimes != nil {
		v.times = p.talkTimes
		defer func() { v.times = nil }()
		m.times = p.talkTimes
		m.copyTimeline, err = p.d.NewTimeline(3)
		if err != nil {
			return err
		}
	}

	sig := talkSigmas(r.Steps, r.Shift)
	// The wrapper's generator: one draw the sampler makes before the loop
	// and never uses, then one a window.
	g := krea2.NewTorchCPURandn(r.Seed)
	g.Next(16 * plane)
	in := make([]float32, ditIn*plane)
	emitted := 0
	for wi, at := range starts {
		progress("window", wi, len(starts))
		name := fmt.Sprintf("w%d/", wi)
		// The latent of the frames the window goes on from: the start
		// image's, y's first latent frame (the VAE is causal), then the
		// last frames of the window before.
		known := 1 + (len(cond)-1)/4
		motion := make([]float32, 16*known*h*w)
		if wi == 0 {
			for c := 0; c < 16; c++ {
				copy(motion[c*h*w:(c+1)*h*w], y[c*plane:c*plane+h*w])
			}
		} else {
			if err := room("motion", peak); err != nil {
				return err
			}
			if motion, err = v.Encode(cond, r.Height, r.Width); err != nil {
				return err
			}
			// The encoder's histories leave before the decoder's come.
			v.Trim()
			latentIn(motion)
			tick("motion encode")
		}
		if err := room("DiT", arena+uint64(m.k.KVBytes())); err != nil {
			return err
		}
		// Trim discards the embedded prompt and the rotary table.
		if err := m.SetText(conds[0]); err != nil {
			return err
		}
		clear(in[16*plane:])
		markKnown(in, 1, false, T, h, w)
		copy(in[20*plane:], y)
		m.Audio = proj.Tokens(audioWindow(emb, at, r.Window))
		if p.probe != nil {
			p.probe(name+"y", in[16*plane:])
			p.probe(name+"motion", motion)
			p.probe(name+"audio", m.Audio)
		}
		x := g.Next(16 * plane)
		put := func() {
			for c := 0; c < 16; c++ {
				copy(x[c*plane:c*plane+known*h*w], motion[c*known*h*w:(c+1)*known*h*w])
			}
		}
		for s := 0; s < r.Steps; s++ {
			progress("sample", wi*r.Steps+s, len(starts)*r.Steps)
			put()
			copy(in, x)
			if p.probe != nil {
				p.probe(fmt.Sprintf("%scall%d/x", name, s), in[:16*plane])
			}
			tick("other")
			vel, err := m.Call(in, T, h, w, sig[s]*1000)
			if err != nil {
				return err
			}
			tick("dit")
			if p.probe != nil {
				p.probe(fmt.Sprintf("%scall%d/out", name, s), vel)
			}
			// diffusers' Euler step: x + (sigma' - sigma)·v.
			dt := sig[s+1] - sig[s]
			for i := range x {
				x[i] += dt * vel[i]
			}
			put()
		}
		m.Audio = nil
		m.Trim()
		if err := room("VAE", peak); err != nil {
			return err
		}
		if p.probe != nil {
			p.probe(fmt.Sprintf("latent_w%d", wi), x)
		}

		// The window's frames: all of the first window's, the ones after
		// the frames it went on from in the others, none past the voice.
		// The last Motion are the next window's condition.
		latentOut(x)
		skip := 0
		if wi > 0 {
			skip = len(cond)
		}
		next := make([][]float32, 0, r.Motion)
		// The wrapper's VAE does not clamp what it decodes: the frames the
		// next window goes on from are encoded past [0, 1] where they are.
		err = v.decode(x, T, h, w, false, func(i int, rgb []float32) error {
			if i >= r.Window-r.Motion {
				next = append(next, rgb)
			}
			if i < skip || emitted >= frames {
				return nil
			}
			emitted++
			out := make([]float32, len(rgb))
			for j, c := range rgb {
				out[j] = min(max(c, 0), 1)
			}
			return frame(Frame(out, r.Width, r.Height))
		})
		v.Trim()
		if err != nil {
			return err
		}
		tick("decode")
		cond = next
	}
	progress("window", len(starts), len(starts))
	return nil
}

// talkFeatures is the voice's wav2vec2 features, a row of 12 × 768 a frame,
// after the loudness the wrapper brings it to.
func talkFeatures(path string, voice []float32, frames int) ([][]float32, error) {
	model, err := wav2vec2.Open(path)
	if err != nil {
		return nil, err
	}
	pcm := wav2vec2.NormalizeLoudness(voice, talkRate, talkLUFS)
	emb := model.Features(pcm, frames)
	if len(emb) != frames || math.IsNaN(float64(emb[0][0])) {
		return nil, fmt.Errorf("wan: wav2vec2 made %d frames of features for %d", len(emb), frames)
	}
	return emb, nil
}
