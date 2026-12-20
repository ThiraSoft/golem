package main

// Videos: POST /v1/videos/generations, Wan 2.2's image to video. A start
// image (base64, as the pictures' references are sent) and a prompt in; an
// MP4 out, base64 in the answer. With stream set, server-sent events as the
// pictures' are: video_generation.progress with the stage and its step, then
// video_generation.completed with the video, or error. One video at a time.
//
// The answer carries b64_latent besides: the clip's anchor and last latent
// frames (wan.Latent's file), which a request's latent sends back to go on
// from the clip the way Stable Video Infinity 2.0 Pro does.

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image"
	"net/http"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/ThiraSoft/golem/wan"
)

type videoRequest struct {
	Prompt         string   `json:"prompt"`
	NegativePrompt string   `json:"negative_prompt"`
	Image          string   `json:"image"`
	Size           string   `json:"size"`
	Frames         int      `json:"frames"`
	FPS            int      `json:"fps"`
	Steps          int      `json:"steps"`
	CFG            *float32 `json:"cfg"`
	Seed           *int64   `json:"seed"`
	NoLoRA         bool     `json:"no_lora"`
	// Context is the frames to go on from (base64 pictures), the last of a
	// video this one continues; Image is then not needed.
	Context []string `json:"context"`
	// End (base64) is the frame the video ends on (wan.Request.End).
	End string `json:"end"`
	// HoldColour, from 0 to 1, pulls every frame's levels towards those of
	// Reference (base64), or of the first frame when there is none.
	HoldColour float32 `json:"hold_colour"`
	Reference  string  `json:"reference"`
	// Loras are Wan LoRAs on top of lightx2v's, {high, low, strength}.
	Loras []wan.LoRAUse `json:"loras"`
	// Latent is a b64_latent of an answer: this clip goes on from it,
	// with SVI's LoRAs (wan.Request.Motion); Image is then not needed.
	Latent        string `json:"latent"`
	MotionLatents int    `json:"motion_latents"`
	// SVI makes a first clip SVI's way too.
	SVI bool `json:"svi"`
	// Light is lightx2v's strength on the high-noise and the low-noise
	// expert; absent for golem's choice.
	Light  []float32 `json:"light"`
	Stream bool      `json:"stream"`
	// Preview makes it quickly and a little worse (wan.Request.Preview).
	Preview bool `json:"preview"`
	// Attn8: the self attention in eight bits (wan.Request.Attn8).
	Attn8 bool `json:"attn8"`
}

type videoMaker struct {
	mu sync.Mutex
	p  *wan.Pipeline
}

// SetWan wires Wan 2.2 to answer video requests.
func (s *Server) SetWan(p *wan.Pipeline) { s.video = &videoMaker{p: p} }

func (req videoRequest) wanRequest() (wan.Request, int, error) {
	r := wan.Request{Prompt: req.Prompt, Negative: req.NegativePrompt, Frames: req.Frames, Steps: req.Steps, NoLoRA: req.NoLoRA, Preview: req.Preview, Attn8: req.Attn8}
	if strings.TrimSpace(req.Prompt) == "" {
		return r, 0, fmt.Errorf("a video wants a prompt")
	}
	if req.Image == "" && len(req.Context) == 0 && req.Latent == "" {
		return r, 0, fmt.Errorf("a video wants a start image, or frames to go on from")
	}
	if req.Image != "" {
		img, err := decodeImageBase64(req.Image)
		if err != nil {
			return r, 0, err
		}
		r.Image = img
	}
	for i, c := range req.Context {
		img, err := decodeImageBase64(c)
		if err != nil {
			return r, 0, fmt.Errorf("context frame %d: %w", i, err)
		}
		r.Context = append(r.Context, img)
	}
	r.LoRAs = req.Loras
	r.HoldColour = req.HoldColour
	r.SVI, r.MotionLatents = req.SVI, req.MotionLatents
	if req.Latent != "" {
		data, err := base64.StdEncoding.DecodeString(req.Latent)
		if err != nil {
			return r, 0, fmt.Errorf("latent: %w", err)
		}
		r.Motion = &wan.Latent{}
		if err := r.Motion.UnmarshalBinary(data); err != nil {
			return r, 0, err
		}
	}
	switch len(req.Light) {
	case 0:
	case 2:
		r.Light = [2]float32{req.Light[0], req.Light[1]}
	default:
		return r, 0, fmt.Errorf("light is two strengths, high and low")
	}
	if req.End != "" {
		img, err := decodeImageBase64(req.End)
		if err != nil {
			return r, 0, fmt.Errorf("end: %w", err)
		}
		r.End = img
	}
	if req.Reference != "" {
		img, err := decodeImageBase64(req.Reference)
		if err != nil {
			return r, 0, fmt.Errorf("reference: %w", err)
		}
		r.Reference = img
	}
	if req.Size != "" {
		w, h, ok := strings.Cut(req.Size, "x")
		wi, e1 := strconv.Atoi(w)
		hi, e2 := strconv.Atoi(h)
		if !ok || e1 != nil || e2 != nil {
			return r, 0, fmt.Errorf("size %q is not WIDTHxHEIGHT", req.Size)
		}
		r.Width, r.Height = wi, hi
	}
	if req.CFG != nil {
		r.CFG = *req.CFG
	}
	if req.Seed != nil && *req.Seed >= 0 {
		r.Seed = uint64(*req.Seed)
	} else {
		r.Seed = uint64(time.Now().UnixNano() & (1<<48 - 1))
	}
	fps := req.FPS
	if fps <= 0 {
		fps = wan.DefaultFPS
	}
	return r, fps, nil
}

// make makes the video into an MP4 and returns its bytes, and its latent's.
func (v *videoMaker) make(r wan.Request, fps int, progress wan.Progress) ([]byte, []byte, wan.Timings, error) {
	v.mu.Lock()
	defer v.mu.Unlock()
	f, err := os.CreateTemp("", "golem-wan-*.mp4")
	if err != nil {
		return nil, nil, wan.Timings{}, err
	}
	var latent []byte
	r.Latent = func(l *wan.Latent) { latent, _ = l.MarshalBinary() }
	path := f.Name()
	f.Close()
	defer os.Remove(path)
	var mp4 *wan.MP4
	tm, err := v.p.Generate(r, func(i int, fr *image.NRGBA) error {
		if mp4 == nil {
			var err error
			if mp4, err = wan.NewMP4(path, fr.Rect.Dx(), fr.Rect.Dy(), fps); err != nil {
				return err
			}
		}
		return mp4.Write(fr)
	}, progress)
	if mp4 != nil {
		if cerr := mp4.Close(); err == nil {
			err = cerr
		}
	}
	if err != nil {
		return nil, nil, tm, err
	}
	data, err := os.ReadFile(path)
	return data, latent, tm, err
}

func (s *Server) videos(w http.ResponseWriter, r *http.Request) {
	var req videoRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		refuse(w, http.StatusBadRequest, "invalid_request_error", "the request body is not the JSON this endpoint reads: "+err.Error())
		return
	}
	wr, fps, err := req.wanRequest()
	if err == nil {
		err = s.video.p.Resolve(&wr)
	}
	if err != nil {
		refuse(w, http.StatusBadRequest, "invalid_request_error", err.Error())
		return
	}
	note := func(tm wan.Timings) {
		if rec, ok := w.(*recorder); ok {
			rec.reason = fmt.Sprintf("%dx%d, %d frames, %d steps, seed %d, %s", wr.Width, wr.Height, wr.Frames, wr.Steps, wr.Seed, tm.Total.Round(time.Millisecond))
		}
	}
	// Going on from a latent, the clip's first frames are not in the video.
	emitted := wr.Frames
	if wr.Motion != nil {
		emitted -= 1 + 4*wr.MotionLatents
	}
	if !req.Stream {
		data, latent, tm, err := s.video.make(wr, fps, nil)
		note(tm)
		if err != nil {
			refuse(w, http.StatusInternalServerError, "server_error", err.Error())
			return
		}
		writeJSON(w, http.StatusOK, videoAnswer(data, latent, wr, emitted, fps, tm))
		return
	}
	flusher, ok := w.(http.Flusher)
	if !ok {
		refuse(w, http.StatusInternalServerError, "server_error", "this connection cannot be streamed to")
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.WriteHeader(http.StatusOK)
	var smu sync.Mutex
	send := func(kind string, body map[string]any) {
		smu.Lock()
		defer smu.Unlock()
		body["type"] = kind
		data, _ := json.Marshal(body)
		fmt.Fprintf(w, "event: %s\ndata: %s\n\n", kind, data)
		flusher.Flush()
	}
	data, latent, tm, err := s.video.make(wr, fps, func(stage string, step, steps int) {
		send("video_generation.progress", map[string]any{"stage": stage, "step": step, "steps": steps})
	})
	note(tm)
	if err != nil {
		send("error", map[string]any{"error": map[string]any{"type": "server_error", "message": err.Error()}})
		return
	}
	send("video_generation.completed", videoAnswer(data, latent, wr, emitted, fps, tm))
}

// videoAnswer is a made video as the route answers it, streamed or not.
func videoAnswer(data, latent []byte, wr wan.Request, frames, fps int, tm wan.Timings) map[string]any {
	return map[string]any{
		"created_at": time.Now().Unix(),
		"b64_mp4":    base64.StdEncoding.EncodeToString(data),
		"b64_latent": base64.StdEncoding.EncodeToString(latent),
		"seed":       wr.Seed,
		"size":       fmt.Sprintf("%dx%d", wr.Width, wr.Height),
		"frames":     frames,
		"fps":        fps,
		"timings":    videoTimingsJSON(tm),
	}
}

// videoTimingsJSON is where a video's time went, in milliseconds, with the
// mean of its sampling steps.
func videoTimingsJSON(tm wan.Timings) map[string]int64 {
	var step int64
	if n := len(tm.Steps); n > 0 {
		step = tm.Sample.Milliseconds() / int64(n)
	}
	return map[string]int64{
		"text_ms": tm.Text.Milliseconds(), "vae_encode_ms": tm.VAEEncode.Milliseconds(),
		"load_ms": tm.Load.Milliseconds(), "sample_ms": tm.Sample.Milliseconds(),
		"decode_ms": tm.Decode.Milliseconds(), "total_ms": tm.Total.Milliseconds(),
		"step_ms": step,
	}
}
