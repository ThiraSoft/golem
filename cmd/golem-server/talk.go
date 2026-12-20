package main

// Talk: POST /v1/videos/talk, InfiniteTalk's talking video. A start image and
// a voice (a WAV, base64, at any rate, mono or stereo) in; an MP4 out, as long
// as the voice, 25 frames a second, the voice mixed in, base64 in the answer.
// With stream set, the same server-sent events as /v1/videos/generations.
//
// The frames go to the encoder one by one as the decoder makes them: no more
// than a window of them is ever held here.

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"math"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/ThiraSoft/golem/wan"
)

type talkRequest struct {
	Image          string  `json:"image"`
	Audio          string  `json:"audio"`
	Prompt         string  `json:"prompt"`
	NegativePrompt string  `json:"negative_prompt"`
	Size           string  `json:"size"`
	Seed           *int64  `json:"seed"`
	Window         int     `json:"window"`
	Motion         int     `json:"motion"`
	Shift          float32 `json:"shift"`
	Attention      string  `json:"attention"`
	Steps          int     `json:"steps"`
	AudioScale     float32 `json:"audio_scale"`
	Stream         bool    `json:"stream"`
}

// talkOptions lets the client populate controls without loading a model.
func talkOptions(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"required": []string{"image", "audio"},
		"defaults": map[string]any{
			"size":  fmt.Sprintf("%dx%d", wan.DefaultWidth, wan.DefaultHeight),
			"steps": wan.DefaultTalkSteps, "window": wan.DefaultTalkWindow,
			"motion": wan.DefaultTalkMotion, "shift": wan.DefaultTalkShift,
			"attention": "auto", "stream": false, "audio_scale": 1,
			"prompt": "", "seed": -1,
		},
		"attention": []string{"auto", "fp16", "fp8"}, "fps": wan.TalkFPS,
		"size_multiple": 16, "max_pixels": 1280 * 720,
	})
}

// talkFunc is wan.Pipeline.Talk, which tests replace.
type talkFunc func(r wan.TalkRequest, frame func(*image.NRGBA) error, progress func(stage string, done, total int)) error

type talkMaker struct {
	own  sync.Mutex
	card *sync.Mutex // the video maker's, when the pipeline is shared
	talk talkFunc
}

// lock takes the card: one video at a time, whichever route asks for it.
func (v *talkMaker) lock() (unlock func()) {
	mu := &v.own
	if v.card != nil {
		mu = v.card
	}
	mu.Lock()
	return mu.Unlock
}

// SetTalk wires InfiniteTalk to answer talking video requests. Call it after
// SetWan when both share one pipeline.
func (s *Server) SetTalk(p *wan.Pipeline) {
	s.talker = &talkMaker{talk: p.Talk}
	if s.video != nil {
		s.talker.card = &s.video.mu
	}
}

// openWan opens the pipeline -wan and -talk share: Wan 2.2's files when -wan
// is given, InfiniteTalk's when -talk is. One process holds both, and the
// one pipeline's encoder and tokenizer, but the card runs one video at a
// time.
func openWan(wanDir, talkDir string) (*wan.Pipeline, error) {
	var o wan.Options
	if wanDir != "" {
		o = wan.ComfyUI(wanDir)
	} else {
		// InfiniteTalk alone: the text encoder and the VAE come from its
		// directory, and Wan 2.2's experts are not needed.
		o = wan.ComfyUI(talkDir)
		o.High, o.Low = "", ""
	}
	if talkDir != "" {
		o.Talk = wan.TalkComfyUI(talkDir)
	}
	return wan.Open(o)
}

func (req talkRequest) talkRequest() (wan.TalkRequest, []byte, error) {
	var r wan.TalkRequest
	if req.Image == "" {
		return r, nil, fmt.Errorf("a talking video wants a start image")
	}
	if req.Audio == "" {
		return r, nil, fmt.Errorf("a talking video wants a voice (a base64 WAV)")
	}
	img, err := decodeImageBase64(req.Image)
	if err != nil {
		return r, nil, err
	}
	raw, err := base64.StdEncoding.DecodeString(req.Audio)
	if err != nil {
		return r, nil, fmt.Errorf("audio: %w", err)
	}
	voice, err := decodeVoice(raw)
	if err != nil {
		return r, nil, err
	}
	// wav2vec2 panics under some 400 samples; a tenth of a second is also
	// Talk's own floor.
	if len(voice) < 1600 {
		return r, nil, fmt.Errorf("the voice lasts %.2f s, a talking video wants 0.1 s at least", float64(len(voice))/16000)
	}
	r = wan.TalkRequest{Image: img, Voice: voice, Prompt: req.Prompt, Negative: req.NegativePrompt,
		Window: req.Window, Motion: req.Motion, Shift: req.Shift, Steps: req.Steps, Attention: req.Attention, AudioScale: req.AudioScale}
	if req.Size != "" {
		w, h, ok := strings.Cut(req.Size, "x")
		wi, e1 := strconv.Atoi(w)
		hi, e2 := strconv.Atoi(h)
		if !ok || e1 != nil || e2 != nil {
			return r, nil, fmt.Errorf("size %q is not WIDTHxHEIGHT", req.Size)
		}
		r.Width, r.Height = wi, hi
	}
	if req.Seed != nil && *req.Seed >= 0 {
		r.Seed = uint64(*req.Seed)
	} else {
		r.Seed = uint64(time.Now().UnixNano() & (1<<48 - 1))
	}
	return r, raw, nil
}

// decodeVoice reads a WAV (8, 16, 24 or 32-bit PCM, or 32 or 64-bit float,
// any rate, any number of channels) into 16 kHz mono floats in [-1, 1].
func decodeVoice(b []byte) ([]float32, error) {
	if len(b) < 12 || string(b[:4]) != "RIFF" || string(b[8:12]) != "WAVE" {
		return nil, fmt.Errorf("the voice is not a WAV file")
	}
	var format, channels, bits, rate int
	var data []byte
	haveFmt := false
	for p := 12; p+8 <= len(b); {
		id, size := string(b[p:p+4]), int(binary.LittleEndian.Uint32(b[p+4:]))
		p += 8
		// A streamed file may carry a size too large, or zero, for data.
		if size < 0 || p+size > len(b) || (id == "data" && size == 0) {
			size = len(b) - p
		}
		body := b[p : p+size]
		switch id {
		case "fmt ":
			if len(body) < 16 {
				return nil, fmt.Errorf("the WAV's fmt chunk is cut short")
			}
			format = int(binary.LittleEndian.Uint16(body))
			channels = int(binary.LittleEndian.Uint16(body[2:]))
			rate = int(binary.LittleEndian.Uint32(body[4:]))
			bits = int(binary.LittleEndian.Uint16(body[14:]))
			if format == 0xFFFE && len(body) >= 26 {
				format = int(binary.LittleEndian.Uint16(body[24:]))
			}
			haveFmt = true
		case "data":
			data = body
		}
		p += size + size&1
		if data != nil && haveFmt {
			break
		}
	}
	if !haveFmt || data == nil {
		return nil, fmt.Errorf("the WAV has no fmt or no data chunk")
	}
	if channels < 1 || rate < 1000 || rate > 768000 {
		return nil, fmt.Errorf("the WAV has %d channels at %d Hz", channels, rate)
	}
	var sample func(b []byte) float64
	width := bits / 8
	switch {
	case format == 1 && bits == 8:
		sample = func(b []byte) float64 { return (float64(b[0]) - 128) / 128 }
	case format == 1 && bits == 16:
		sample = func(b []byte) float64 { return float64(int16(binary.LittleEndian.Uint16(b))) / 32768 }
	case format == 1 && bits == 24:
		sample = func(b []byte) float64 {
			return float64(int32(uint32(b[0])<<8|uint32(b[1])<<16|uint32(b[2])<<24)>>8) / 8388608
		}
	case format == 1 && bits == 32:
		sample = func(b []byte) float64 { return float64(int32(binary.LittleEndian.Uint32(b))) / 2147483648 }
	case format == 3 && bits == 32:
		sample = func(b []byte) float64 { return float64(math.Float32frombits(binary.LittleEndian.Uint32(b))) }
	case format == 3 && bits == 64:
		sample = func(b []byte) float64 { return math.Float64frombits(binary.LittleEndian.Uint64(b)) }
	default:
		return nil, fmt.Errorf("the WAV is format %d at %d bits, want PCM or float", format, bits)
	}
	n := len(data) / (width * channels)
	mono := make([]float64, n)
	for i := range mono {
		var sum float64
		for c := 0; c < channels; c++ {
			sum += sample(data[(i*channels+c)*width:])
		}
		mono[i] = sum / float64(channels)
	}
	if rate == 16000 {
		out := make([]float32, n)
		for i, v := range mono {
			out[i] = float32(v)
		}
		return out, nil
	}
	// Linear resampling. Going down, each output sample first averages the
	// input samples it covers, so the highest tones do not fold back.
	m := int(math.Round(float64(n) * 16000 / float64(rate)))
	ratio := float64(rate) / 16000
	out := make([]float32, m)
	for i := range out {
		pos := float64(i) * ratio
		var v float64
		if ratio > 1 {
			lo, hi := int(pos), min(int(math.Ceil(pos+ratio)), n)
			lo = min(lo, n-1)
			hi = max(hi, lo+1)
			for _, x := range mono[lo:hi] {
				v += x
			}
			v /= float64(hi - lo)
		} else {
			j := int(pos)
			frac := pos - float64(j)
			a := mono[min(j, n-1)]
			b := mono[min(j+1, n-1)]
			v = a + (b-a)*frac
		}
		out[i] = float32(max(-1, min(1, v)))
	}
	return out, nil
}

// make makes the video and returns the MP4 with the voice in it.
func (v *talkMaker) make(ctx context.Context, r wan.TalkRequest, voiceFile []byte, progress func(string, int, int)) ([]byte, error) {
	defer v.lock()()
	dir, err := os.MkdirTemp("", "golem-talk-*")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(dir)
	silent, voice, final := filepath.Join(dir, "video.mp4"), filepath.Join(dir, "voice.wav"), filepath.Join(dir, "talk.mp4")
	if err := os.WriteFile(voice, voiceFile, 0o600); err != nil {
		return nil, err
	}
	var mp4 *wan.MP4
	// The encoder is closed however this ends, a panic in Talk included:
	// closing its input makes ffmpeg finish and be waited for.
	closeMP4 := func() error {
		if mp4 == nil {
			return nil
		}
		m := mp4
		mp4 = nil
		return m.Close()
	}
	defer closeMP4()
	var frames int
	err = v.talk(r, func(fr *image.NRGBA) error {
		// A client that has gone stops the render between frames.
		if err := ctx.Err(); err != nil {
			return err
		}
		if mp4 == nil {
			var err error
			if mp4, err = wan.NewMP4(silent, fr.Rect.Dx(), fr.Rect.Dy(), wan.TalkFPS); err != nil {
				return err
			}
		}
		frames++
		return mp4.Write(fr)
	}, progress)
	if cerr := closeMP4(); err == nil {
		err = cerr
	}
	if err != nil {
		return nil, err
	}
	if frames == 0 {
		return nil, fmt.Errorf("talk made no frame")
	}
	out, err := exec.Command("ffmpeg", "-loglevel", "error", "-y", "-i", silent, "-i", voice,
		"-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
		"-movflags", "+faststart", final).CombinedOutput()
	if err != nil {
		return nil, fmt.Errorf("ffmpeg: %w: %s", err, bytes.TrimSpace(out))
	}
	return os.ReadFile(final)
}

func (s *Server) talks(w http.ResponseWriter, r *http.Request) {
	var req talkRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		refuse(w, http.StatusBadRequest, "invalid_request_error", "the request body is not the JSON this endpoint reads: "+err.Error())
		return
	}
	tr, raw, err := req.talkRequest()
	if err != nil {
		refuse(w, http.StatusBadRequest, "invalid_request_error", err.Error())
		return
	}
	width, height := tr.Width, tr.Height
	if width == 0 {
		width = wan.DefaultWidth
	}
	if height == 0 {
		height = wan.DefaultHeight
	}
	frames := (len(tr.Voice)*wan.TalkFPS + 15999) / 16000
	start, clock := time.Now(), &talkClock{}
	answer := func(data []byte) map[string]any {
		return map[string]any{
			"created_at": time.Now().Unix(),
			"b64_mp4":    base64.StdEncoding.EncodeToString(data),
			"seed":       tr.Seed,
			"size":       fmt.Sprintf("%dx%d", width, height),
			"frames":     frames,
			"fps":        wan.TalkFPS,
			"timings":    clock.json(time.Since(start)),
		}
	}
	note := func() {
		if rec, ok := w.(*recorder); ok {
			rec.reason = fmt.Sprintf("%dx%d, %d frames, seed %d, %s", width, height, frames, tr.Seed, time.Since(start).Round(time.Millisecond))
		}
	}

	// Talk checks the request before it does anything else and reports what
	// is wrong with it as a wan.RequestError; that, before the first progress,
	// is a 400. Streaming headers wait for the first progress for that.
	var started bool
	var send func(kind string, body map[string]any)
	var progress func(stage string, step, steps int)
	if req.Stream {
		flusher, ok := w.(http.Flusher)
		if !ok {
			refuse(w, http.StatusInternalServerError, "server_error", "this connection cannot be streamed to")
			return
		}
		var smu sync.Mutex
		send = func(kind string, body map[string]any) {
			smu.Lock()
			defer smu.Unlock()
			body["type"] = kind
			data, _ := json.Marshal(body)
			fmt.Fprintf(w, "event: %s\ndata: %s\n\n", kind, data)
			flusher.Flush()
		}
		progress = func(stage string, step, steps int) {
			if !started {
				started = true
				w.Header().Set("Content-Type", "text/event-stream")
				w.Header().Set("Cache-Control", "no-cache")
				w.WriteHeader(http.StatusOK)
			}
			send("video_generation.progress", map[string]any{"stage": stage, "step": step, "steps": steps})
		}
	} else {
		progress = func(string, int, int) { started = true }
	}
	data, err := s.talker.make(r.Context(), tr, raw, clock.wrap(progress))
	note()
	switch {
	case err != nil && !started && errors.As(err, new(*wan.RequestError)):
		refuse(w, http.StatusBadRequest, "invalid_request_error", err.Error())
	case err != nil && !started:
		refuse(w, http.StatusInternalServerError, "server_error", err.Error())
	case err != nil && req.Stream:
		send("error", map[string]any{"error": map[string]any{"type": "server_error", "message": err.Error()}})
	case err != nil:
		refuse(w, http.StatusInternalServerError, "server_error", err.Error())
	case req.Stream:
		send("video_generation.completed", answer(data))
	default:
		writeJSON(w, http.StatusOK, answer(data))
	}
}

// talkClock times Talk's sampling steps from its progress calls: a "sample"
// call starts a step, so the gap to the next one in the same window is that
// step's time. The gap across a window's end holds its decoding and is left
// out; sampling is the mean step times the steps called.
type talkClock struct {
	last        time.Time
	lastStep    int
	steps, gaps int
	gapTotal    time.Duration
}

func (c *talkClock) wrap(next func(string, int, int)) func(string, int, int) {
	return func(stage string, step, steps int) {
		if stage == "sample" {
			now := time.Now()
			if c.steps > 0 && step == c.lastStep+1 && !c.last.IsZero() {
				c.gapTotal += now.Sub(c.last)
				c.gaps++
			}
			c.last, c.lastStep = now, step
			c.steps++
		} else {
			c.last = time.Time{} // a window boundary: the next gap is not a step
		}
		next(stage, step, steps)
	}
}

func (c *talkClock) json(total time.Duration) map[string]int64 {
	var step int64
	if c.gaps > 0 {
		step = (c.gapTotal / time.Duration(c.gaps)).Milliseconds()
	}
	return map[string]int64{"total_ms": total.Milliseconds(), "sample_ms": step * int64(c.steps), "step_ms": step}
}
