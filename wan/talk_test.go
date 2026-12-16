package wan

// Pipeline.Talk, InfiniteTalk's window loop, against the loop
// ref/infinitetalk/dump.py records (the loop stage): 96 × 64, windows of 9
// frames going on from the last 5, 2 steps, seed 7, the 3 s voice.

import (
	"encoding/binary"
	"fmt"
	"image"
	_ "image/jpeg"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/ThiraSoft/golem/krea2"
)

// talkPipeline opens a pipeline with InfiniteTalk's files, or skips.
func talkPipeline(t *testing.T) *Pipeline {
	t.Helper()
	o := Default()
	o.High, o.Low = "", ""
	o.Talk = TalkComfyUI(comfyDir())
	for _, f := range append([]string{o.Encoder, o.VAE}, o.Talk.files()...) {
		needFile(t, f)
	}
	p, err := Open(o)
	if err != nil {
		t.Skip(err)
	}
	t.Cleanup(p.Close)
	return p
}

// talkStart is the recorded start image, [3, 1, H, W] in [-1, 1], as
// StartFrame lays a frame out: RGB in [0, 1], three floats a pixel.
func talkStart(t *testing.T, f *fixtures) []float32 {
	sh := f.shape(t, "loop/cond_image")
	planes := f.read(t, "loop/cond_image")
	P := sh[2] * sh[3]
	out := make([]float32, 3*P)
	for i := 0; i < P; i++ {
		for c := 0; c < 3; c++ {
			out[3*i+c] = (planes[c*P+i] + 1) / 2
		}
	}
	return out
}

// talkPSNR is the peak signal-to-noise ratio of frames in [0, 1].
func talkPSNR(got, want []float32) float64 {
	var se float64
	for i := range want {
		d := float64(got[i] - want[i])
		se += d * d
	}
	return 10 * math.Log10(1/(se/float64(len(want))))
}

const talkPrompt = "a clay golem talks to the camera, natural subtle head movements, its mouth moving with the words"

func TestTalkSigmasMatchWrapper(t *testing.T) {
	f := loadTalkFixtures(t)
	sig := talkSigmas(2, 11)
	for s, name := range []string{"loop/w0/call0/t", "loop/w0/call1/t"} {
		want := f.read(t, name)[0]
		if got := sig[s] * 1000; math.Abs(float64(got-want)) > 1e-3 {
			t.Errorf("step %d at t = %g, the wrapper's %g", s, got, want)
		}
	}
	if sig[2] != 0 {
		t.Errorf("the last sigma is %g", sig[2])
	}
}

// The wrapper's windows over the recorded voice: 18 of them every 4 frames,
// the last running 2 frames past the voice's 75.
func TestTalkWindows(t *testing.T) {
	starts := talkWindows(75, 9, 5)
	if len(starts) != 18 || starts[0] != 0 || starts[1] != 4 || starts[17] != 68 {
		t.Fatalf("windows at %v", starts)
	}
	if got := talkWindows(30, 33, 9); len(got) != 1 {
		t.Fatalf("a voice shorter than a window has windows at %v", got)
	}
	// 45 s at the defaults: every 72 frames, the last at 1080 reaching 1161.
	if got := talkWindows(1125, 81, 9); len(got) != 16 || got[15] != 1080 {
		t.Fatalf("45 s in windows of 81 from 9: %d windows, the last at %d", len(got), got[len(got)-1])
	}
	if got := talkFrames(48000); got != 75 {
		t.Errorf("3 s is %d frames", got)
	}
	if got := talkFrames(19201); got != 31 {
		t.Errorf("a sample past 1.2 s is %d frames, want 31", got)
	}
}

// A window past the talking DiT's arena is refused before anything loads,
// with the most frames a window that size takes; and that many fit.
func TestTalkRefusesTooLarge(t *testing.T) {
	p := &Pipeline{o: Options{Talk: TalkComfyUI("/nowhere")}}
	voice := make([]float32, 10*16000)
	img := image.NewNRGBA(image.Rect(0, 0, 16, 16))
	r := TalkRequest{Image: img, Voice: voice, Width: 1280, Height: 720, Window: 81, Prompt: "x"}
	err := p.Talk(r, func(*image.NRGBA) error { return nil }, nil)
	if err == nil || !strings.Contains(err.Error(), "at most 33 frames") {
		t.Fatalf("got %v, want a refusal that names 33 frames", err)
	}
	// 33 frames at 1280 × 720 is accepted, and the arena holds it.
	r.Window = 33
	if err := p.resolveTalk(&r); err != nil {
		t.Fatal(err)
	}
	tokens := 9 * 45 * 80
	if b := arenaBytes(tokens, LightRank, true); b >= 1<<32 {
		t.Errorf("a window of %d tokens takes %d bytes of arena", tokens, b)
	}
	// The plain DiT's limit is past what a talking one holds.
	if b := arenaBytes(MaxTokens(LightRank), LightRank, true); b < 1<<32 {
		t.Errorf("a talking DiT holds Wan's %d tokens", MaxTokens(LightRank))
	}
	if b := arenaBytes(TalkMaxTokens(LightRank), LightRank, true); b >= 1<<32 {
		t.Errorf("TalkMaxTokens's arena is %d bytes", b)
	}
	// The defaults, 640 × 640 in windows of 81, fit.
	d := TalkRequest{Image: img, Voice: voice}
	if err := p.resolveTalk(&d); err != nil || d.Width != 640 || d.Window != 81 || d.Motion != 9 || d.Steps != 4 || d.Shift != 11 {
		t.Fatalf("the defaults resolve to %+v: %v", d, err)
	}
	t.Logf("a talking DiT holds %d tokens (Wan's %d); 640 × 640 × 81 takes %d", TalkMaxTokens(LightRank), MaxTokens(LightRank), 21*40*40)
	// A voice under a tenth of a second is refused.
	r.Voice = voice[:1000]
	if err := p.resolveTalk(&r); err == nil {
		t.Error("a voice of 1000 samples is accepted")
	}
}

// The wrapper's draws from seed 7, which Talk makes in the same order: one
// the sampler makes and the loop never uses, then one a window.
func TestTalkNoiseIsTheWrapper(t *testing.T) {
	f := loadTalkFixtures(t)
	g := krea2.NewTorchCPURandn(7)
	compareRMS(t, "noise_init", g.Next(16*3*8*12), f.read(t, "loop/noise_init"), 1e-6)
	for w := 0; w < 18; w++ {
		name := "loop/noise_w" + itoa(w)
		if e := rmsError(g.Next(16*3*8*12), f.read(t, name)); e > 1e-6 {
			t.Errorf("%s: rms error %g", name, e)
		}
	}
}

// runTalk makes the recorded video with the wrapper's audio projection
// (rounded to fp8) and hands back its frames in [0, 1]. With force, each
// window's latent is replaced by the wrapper's once sampled (a probe may
// change what it is shown), so that every window starts from the wrapper's
// frames and its error is its own.
func runTalk(t *testing.T, f *fixtures, force bool) (frames []float32, n int, latents []float64) {
	p := talkPipeline(t)
	p.talkFP8 = true
	p.probe = func(name string, x []float32) {
		switch name {
		case "w0/y", "w1/y", "w0/motion", "w0/audio", "w1/audio":
			compareRMS(t, name, x, f.read(t, "loop/"+name), 0.01)
		case "w1/motion":
			// The wrapper's first window's frames, through the VAE.
			compareRMS(t, name, x, f.read(t, "loop/"+name), map[bool]float64{true: 0.01, false: 0.04}[force])
		case "w0/call0/x":
			compareRMS(t, name, x, f.read(t, "loop/"+name), 0.001)
		case "w0/call0/out":
			compareRMS(t, name, x, f.read(t, "loop/"+name), 0.02)
		}
		if strings.HasPrefix(name, "latent_w") {
			want := f.read(t, "loop/"+name)
			latents = append(latents, rmsError(x, want))
			if force {
				copy(x, want)
			}
		}
	}
	start := time.Now()
	var windows []time.Duration
	last := start
	err := p.Talk(TalkRequest{
		Voice:  f.read(t, "audio/raw"),
		Prompt: talkPrompt, Width: 96, Height: 64, Window: 9, Motion: 5, Steps: 2, Shift: 11, Seed: 7,
		start: talkStart(t, f),
	}, func(fr *image.NRGBA) error {
		n++
		for j := 0; j < len(fr.Pix); j += 4 {
			frames = append(frames, float32(fr.Pix[j])/255, float32(fr.Pix[j+1])/255, float32(fr.Pix[j+2])/255)
		}
		return nil
	}, func(stage string, done, total int) {
		if stage == "window" {
			now := time.Now()
			if done > 0 {
				windows = append(windows, now.Sub(last).Round(time.Millisecond))
			}
			last = now
		}
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("total %v, windows %v", time.Since(start).Round(time.Millisecond), windows)
	return frames, n, latents
}

// logLatents logs each window's latent error, in percent.
func logLatents(t *testing.T, latents []float64) {
	var b strings.Builder
	for w, e := range latents {
		fmt.Fprintf(&b, " w%d %.2f", w, 100*e)
	}
	t.Logf("latents' rms error (%%):%s", b.String())
}

// Each window from the wrapper's frames before it: the loop's own error.
func TestTalkWindowsMatchWrapper(t *testing.T) {
	f := loadTalkFixtures(t)
	f.shape(t, "loop/frames")
	got, n, latents := runTalk(t, f, true)
	logLatents(t, latents)
	if len(latents) != 18 || n != 75 {
		t.Fatalf("%d windows and %d frames, want 18 and 75", len(latents), n)
	}
	for w, e := range latents {
		if e > 0.03 {
			t.Errorf("window %d: rms error %.2f%%, beyond 3%%", w, 100*e)
		}
	}
	psnr := talkPSNR(got, f.read(t, "loop/frames")[:len(got)])
	t.Logf("frames: PSNR %.2f dB", psnr)
	if psnr < 45 {
		t.Errorf("frames at %.2f dB from the wrapper's, want 45", psnr)
	}
}

// The whole loop, each window going on from its own frames.
//
// Each DiT call is 0.6 to 1.5 % (rms) from the wrapper's on the same input,
// and the windows feed each other: the latents stay within 2 % for the
// first five windows and drift to about 11 % by the last ones, the frames to
// 28.3 dB overall (above 37 dB to frame 41, 25 dB at frame 74). Held to 27
// dB here; TestTalkWindowsMatchWrapper holds each window on its own.
func TestTalkMatchesWrapper(t *testing.T) {
	f := loadTalkFixtures(t)
	f.shape(t, "loop/frames")
	got, n, latents := runTalk(t, f, false)
	logLatents(t, latents)
	if n != 75 {
		t.Fatalf("%d frames, want 75", n)
	}
	for w := 0; w < 2; w++ {
		if latents[w] > 0.03 {
			t.Errorf("latent_w%d: rms error %.2f%%, beyond 3%%", w, 100*latents[w])
		}
	}
	want := f.read(t, "loop/frames")[:len(got)]
	per := len(got) / n
	var b strings.Builder
	for i := 0; i < n; i += 8 {
		fmt.Fprintf(&b, " %d:%.1f", i, talkPSNR(got[i*per:(i+1)*per], want[i*per:(i+1)*per]))
	}
	t.Logf("frames' PSNR (dB):%s", b.String())
	psnr := talkPSNR(got, want)
	t.Logf("frames: PSNR %.2f dB, rms error %.3f%%", psnr, rmsError(got, want)*100)
	if psnr < 27 {
		t.Errorf("frames at %.2f dB from the wrapper's, want 27", psnr)
	}
}

// 1.2 s of voice is one window and 30 frames.
func TestTalkShortVoiceIsOneWindow(t *testing.T) {
	f := loadTalkFixtures(t)
	p := talkPipeline(t)
	windows, n := 0, 0
	err := p.Talk(TalkRequest{
		Voice:  f.read(t, "audio/raw")[:19200],
		Prompt: talkPrompt, Width: 96, Height: 64, Steps: 2, Seed: 7,
		start: talkStart(t, f),
	}, func(*image.NRGBA) error { n++; return nil }, func(stage string, done, total int) {
		if stage == "window" {
			windows = total
		}
	})
	if err != nil {
		t.Fatal(err)
	}
	if windows != 1 || n != 30 {
		t.Fatalf("%d windows and %d frames, want 1 and 30", windows, n)
	}
}

// A LoRA of a rank past LightRank is refused before anything loads: the
// window's size was checked for an arena with room for LightRank.
func TestTalkRefusesALargerLoRA(t *testing.T) {
	const rank = 128
	hdr := fmt.Sprintf(`{"blocks.0.self_attn.q.lora_down.weight":{"dtype":"F32","shape":[%d,4],"data_offsets":[0,%d]}}`, rank, rank*4*4)
	for len(hdr)%8 != 0 {
		hdr += " "
	}
	file := make([]byte, 8, 8+len(hdr)+rank*4*4)
	binary.LittleEndian.PutUint64(file, uint64(len(hdr)))
	file = append(append(file, hdr...), make([]byte, rank*4*4)...)
	path := filepath.Join(t.TempDir(), "lora.safetensors")
	if err := os.WriteFile(path, file, 0o644); err != nil {
		t.Fatal(err)
	}
	p := &Pipeline{o: Options{Talk: TalkFiles{Base: "/nowhere", Model: "/nowhere", Wav2Vec2: "/nowhere", LoRA: path}}}
	r := TalkRequest{Voice: make([]float32, 16000), Width: 96, Height: 64, start: make([]float32, 3*96*64)}
	err := p.Talk(r, func(*image.NRGBA) error { return nil }, nil)
	if err == nil || !strings.Contains(err.Error(), "rank 128") {
		t.Fatalf("got %v, want a refusal of rank 128", err)
	}
}

// Two windows of 81 at 640 × 640, the size the decoder needs 4.8 GB of the
// card for beside the talking DiT: with too small a reserve the card was
// oversubscribed and a decode ran past the ring's timeout. Long (minutes):
// run with GOLEM_TALK_FULL=1. GOLEM_TALK_SIZE (WxH), GOLEM_TALK_STEPS and
// GOLEM_TALK_VOICE (1 for the 3 s voice, one window) change the request;
// GOLEM_TALK_PNG, a directory, gets every tenth frame; GOLEM_TALK_PROFILE=1
// says where the time went.
func TestTalkAtFullSize(t *testing.T) {
	if os.Getenv("GOLEM_TALK_FULL") == "" {
		t.Skip("GOLEM_TALK_FULL not set")
	}
	f := loadTalkFixtures(t)
	fh, err := os.Open("../assets/krea2-golem.jpg")
	if err != nil {
		t.Skip(err)
	}
	img, _, err := image.Decode(fh)
	fh.Close()
	if err != nil {
		t.Fatal(err)
	}
	p := talkPipeline(t)
	voice := f.read(t, "audio/raw")
	want := 75
	if os.Getenv("GOLEM_TALK_VOICE") != "1" {
		voice = append(voice, voice...) // 6 s: windows at 0 and 72
		want = 150
	}
	r := TalkRequest{Image: img, Voice: voice, Prompt: talkPrompt, Seed: 7}
	if s := os.Getenv("GOLEM_TALK_SIZE"); s != "" {
		if _, err := fmt.Sscanf(s, "%dx%d", &r.Width, &r.Height); err != nil {
			t.Fatal(err)
		}
	}
	if s := os.Getenv("GOLEM_TALK_STEPS"); s != "" {
		if _, err := fmt.Sscan(s, &r.Steps); err != nil {
			t.Fatal(err)
		}
	}
	steps := r.Steps
	if steps == 0 {
		steps = DefaultTalkSteps
	}
	if os.Getenv("GOLEM_TALK_PROFILE") != "" {
		p.talkTimes = map[string]time.Duration{}
	}
	dir := os.Getenv("GOLEM_TALK_PNG")
	start := time.Now()
	last := start
	n := 0
	err = p.Talk(r,
		func(im *image.NRGBA) error {
			if dir != "" && n%10 == 0 {
				fo, err := os.Create(filepath.Join(dir, fmt.Sprintf("frame%03d.png", n)))
				if err != nil {
					return err
				}
				defer fo.Close()
				if err := png.Encode(fo, im); err != nil {
					return err
				}
			}
			n++
			return nil
		},
		func(stage string, done, total int) {
			if stage == "sample" && done%steps != 0 {
				return
			}
			t.Logf("%8v %s %d/%d (free %d MB)", time.Since(last).Round(time.Millisecond), stage, done, total, p.d.DeviceLocalFree()>>20)
			last = time.Now()
		})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("total %v, %d frames", time.Since(start).Round(time.Millisecond), n)
	if p.talkTimes != nil {
		keys := make([]string, 0, len(p.talkTimes))
		for k := range p.talkTimes {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			t.Logf("%-28s %v", k, p.talkTimes[k].Round(time.Millisecond))
		}
	}
	if n != want {
		t.Fatalf("%d frames, want %d", n, want)
	}
}

func TestTalkAttention(t *testing.T) {
	p := &Pipeline{o: Options{Talk: TalkComfyUI("/nowhere")}}
	for _, tc := range []struct {
		mode        string
		short, long bool
	}{{"", false, true}, {"auto", false, true}, {"fp16", false, false}, {"fp8", true, true}, {"bad", false, false}} {
		r := TalkRequest{Image: image.NewNRGBA(image.Rect(0, 0, 16, 16)), Voice: make([]float32, 16000), Attention: tc.mode}
		err := p.resolveTalk(&r)
		if tc.mode == "bad" {
			if err == nil || !strings.Contains(err.Error(), "attention") {
				t.Fatalf("invalid mode: %v", err)
			}
			continue
		}
		if err != nil || r.useAttn8(16383) != tc.short || r.useAttn8(16384) != tc.long {
			t.Errorf("attention %q: %v", tc.mode, err)
		}
	}
}
