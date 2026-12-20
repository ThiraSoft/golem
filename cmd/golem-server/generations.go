package main

// POST /v1/images/generations: a picture from a sentence, with Krea 2 or FLUX 3.
//
// It is OpenAI's endpoint with what the ComfyUI mobile front sends beside it:
// the negative prompt, the steps, the guidance, the seed and reference images.
// The answer is the picture as a base64 PNG, and the seed that drew it, so that
// a client that asked for a random one can ask for the same picture again. The
// PNG carries the request too, and the golem that drew it. A LoRA is named as the
// front names it, lora and lora_strength. hide_prompt keeps the prompt out of the
// PNG. With stream, the answer is server-sent events, one a step. Krea 2 reads
// one image as the picture to start from, with denoise, as ComfyUI's VAEEncode
// into KSampler, drawn at the image's own size unless size is given.

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"io"
	"math/rand/v2"
	"net/http"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/ThiraSoft/golem/flux3"
	"github.com/ThiraSoft/golem/krea2"
	_ "golang.org/x/image/webp"
)

// PictureRequest carries what any pipeline needs to draw one picture.
type PictureRequest struct {
	Prompt         string
	Negative       string
	Width          int
	Height         int
	Steps          int
	CFG            float32
	Seed           uint64
	Lora           string
	LoraStrength   float32
	Loras          []krea2.LoRAUse
	Chroma         string
	ChromaStrength float32
	ChromaSpread   float32
	HidePrompt     bool
	Images         []image.Image
	// MatchImage sizes the picture after Images[0], the workflows'
	// match_input_image.
	MatchImage bool
	// Denoise is how much of the schedule a picture started from Images[0]
	// runs, Krea 2 only; 0 is the default.
	Denoise float64
	// Speed is krea2.SpeedRamp, Krea 2 from text only: the first steps drawn
	// smaller. Empty is the normal way.
	Speed     string
	Precision krea2.Precision
	// SizeAsked says the request named its size; Krea 2 draws a picture
	// started from an image at the image's own size otherwise.
	SizeAsked bool
}

// Imager draws pictures. krea2Imager and flux3Imager are two; the tests have another.
type Imager interface {
	Generate(r PictureRequest, progress krea2.Progress) (*image.NRGBA, krea2.Timings, error)
	WritePNG(w io.Writer, img image.Image, r PictureRequest) error
	Defaults() (size string, steps int)
	SupportsImages() bool
	SupportsLoRA() bool
}

func toKrea2(r PictureRequest) krea2.Request {
	return krea2.Request{
		Prompt:         r.Prompt,
		Negative:       r.Negative,
		Width:          r.Width,
		Height:         r.Height,
		Steps:          r.Steps,
		CFG:            r.CFG,
		Seed:           r.Seed,
		Lora:           r.Lora,
		LoraStrength:   r.LoraStrength,
		Loras:          r.Loras,
		Chroma:         r.Chroma,
		ChromaStrength: r.ChromaStrength,
		ChromaSpread:   r.ChromaSpread,
		HidePrompt:     r.HidePrompt,
		Image:          firstImage(r.Images),
		Denoise:        r.Denoise,
		Speed:          r.Speed,
		Precision:      r.Precision,
	}
}

func firstImage(images []image.Image) image.Image {
	if len(images) == 0 {
		return nil
	}
	return images[0]
}

func toFlux3(r PictureRequest) flux3.Request {
	return flux3.Request{
		Prompt:     r.Prompt,
		Negative:   r.Negative,
		Width:      r.Width,
		Height:     r.Height,
		Steps:      r.Steps,
		CFG:        r.CFG,
		Seed:       r.Seed,
		Images:     r.Images,
		HidePrompt: r.HidePrompt,
		MatchImage: r.MatchImage,
	}
}

type krea2Imager struct {
	p         *krea2.Pipeline
	maxPixels int // the pipeline's, for sizing a picture after its image
}

func (ki *krea2Imager) Generate(r PictureRequest, progress krea2.Progress) (*image.NRGBA, krea2.Timings, error) {
	return ki.p.Generate(toKrea2(r), progress)
}

func (ki *krea2Imager) WritePNG(w io.Writer, img image.Image, r PictureRequest) error {
	return ki.p.WritePNG(w, img, toKrea2(r))
}

func (ki *krea2Imager) Defaults() (string, int) {
	return defaultSize, defaultSteps
}

func (ki *krea2Imager) SupportsImages() bool  { return true }
func (ki *krea2Imager) SupportsLoRA() bool    { return true }
func (ki *krea2Imager) SupportsDenoise() bool { return true }

// krea2DefaultDenoise is the denoise of a picture started from an image when
// the request names none, the one krea2's comparison with ComfyUI is
// recorded at.
const krea2DefaultDenoise = 0.7

// Check refuses what Krea 2 would, before the picture is queued.
func (ki *krea2Imager) Check(r PictureRequest) error {
	if len(r.Images) > 1 {
		return fmt.Errorf("images: Krea 2 starts from one picture, got %d", len(r.Images))
	}
	if krea2.Partial(r.Denoise) && len(r.Images) == 0 {
		return fmt.Errorf("denoise %g needs an image to start from", r.Denoise)
	}
	if ki.p != nil {
		return ki.p.Check(toKrea2(r))
	}
	return nil
}

// Resolve fills in what the image decides: its size, unless the request
// named one and did not ask for match_image, and the default denoise.
func (ki *krea2Imager) Resolve(r PictureRequest) PictureRequest {
	if len(r.Images) == 0 {
		return r
	}
	if r.MatchImage || !r.SizeAsked {
		r.Width, r.Height = krea2.StartSize(r.Images[0], ki.maxPixels)
	}
	if r.Denoise == 0 {
		r.Denoise = krea2DefaultDenoise
	}
	return r
}

type flux3Imager struct {
	p *flux3.Pipeline
}

func (fi *flux3Imager) Generate(r PictureRequest, progress krea2.Progress) (*image.NRGBA, krea2.Timings, error) {
	return fi.p.Generate(toFlux3(r), progress)
}

func (fi *flux3Imager) WritePNG(w io.Writer, img image.Image, r PictureRequest) error {
	return fi.p.WritePNG(w, img, toFlux3(r))
}

func (fi *flux3Imager) Defaults() (string, int) {
	return "2048x2048", flux3.Defaults.Steps
}

// Check refuses what the pipeline would, before the picture is queued.
func (fi *flux3Imager) Check(r PictureRequest) error { return fi.p.Check(toFlux3(r)) }

// checker is an Imager that can say beforehand that it would refuse a picture.
type checker interface {
	Check(r PictureRequest) error
}

func (fi *flux3Imager) SupportsImages() bool { return true }
func (fi *flux3Imager) SupportsLoRA() bool   { return false }

// denoiser is an Imager that can start a picture from an image at a denoise.
type denoiser interface {
	SupportsDenoise() bool
}

// resolver is an Imager that fills in what a request leaves to it, before
// the picture is checked, drawn and logged.
type resolver interface {
	Resolve(r PictureRequest) PictureRequest
}

// lockedImager lets one picture be drawn at a time: the card holds one.
type lockedImager struct {
	mu sync.Mutex
	im Imager
}

func (l *lockedImager) WritePNG(w io.Writer, img image.Image, r PictureRequest) error {
	return l.im.WritePNG(w, img, r)
}

func (l *lockedImager) Generate(r PictureRequest, p krea2.Progress) (*image.NRGBA, krea2.Timings, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.im.Generate(r, p)
}

// Check needs no lock: it reads the request, not the card.
func (l *lockedImager) Check(r PictureRequest) error {
	if c, ok := l.im.(checker); ok {
		return c.Check(r)
	}
	return nil
}

func (l *lockedImager) Defaults() (string, int) {
	return l.im.Defaults()
}

func (l *lockedImager) SupportsImages() bool {
	return l.im.SupportsImages()
}

func (l *lockedImager) SupportsLoRA() bool {
	return l.im.SupportsLoRA()
}

func (l *lockedImager) SupportsDenoise() bool {
	d, ok := l.im.(denoiser)
	return ok && d.SupportsDenoise()
}

func (l *lockedImager) Resolve(r PictureRequest) PictureRequest {
	if rs, ok := l.im.(resolver); ok {
		return rs.Resolve(r)
	}
	return r
}

// SetImager lets this server draw pictures.
func (s *Server) SetImager(im Imager) { s.imager = &lockedImager{im: im} }

// SetKrea2 wires Krea 2 to answer picture generation requests.
func (s *Server) SetKrea2(p *krea2.Pipeline) {
	s.SetImager(&krea2Imager{p: p, maxPixels: p.MaxPixels()})
}

// SetFlux3 wires FLUX 3 to answer picture generation requests.
func (s *Server) SetFlux3(p *flux3.Pipeline) { s.SetImager(&flux3Imager{p: p}) }

type generationRequest struct {
	Prompt         string   `json:"prompt"`
	NegativePrompt string   `json:"negative_prompt"`
	N              int      `json:"n"`
	Size           string   `json:"size"`
	ResponseFormat string   `json:"response_format"`
	Steps          int      `json:"steps"`
	CFG            *float32 `json:"cfg"`
	Seed           *int64   `json:"seed"`
	Images         []string `json:"images"`
	// A LoRA by its file name in ComfyUI's models/loras, as the front's
	// lora_name, and its strength, 1 when not given.
	Lora         string   `json:"lora"`
	LoraStrength *float32 `json:"lora_strength"`
	// Loras are more LoRAs on top of that one, each {name, strength}.
	Loras []krea2.LoRAUse `json:"loras"`
	// HidePrompt leaves the prompt out of the PNG's metadata.
	HidePrompt bool `json:"hide_prompt"`
	// Stream answers with server-sent events: one a step, then the picture.
	Stream bool `json:"stream"`
	// MatchImage sizes the picture after the first image.
	MatchImage bool `json:"match_image"`
	// Denoise is how much of the schedule runs from the image, above 0 and
	// at most 1 (Krea 2); 0.7 when an image is given without it.
	Denoise *float64 `json:"denoise"`
	// Speed is "ramp" (Krea 2): the first steps drawn at a smaller size,
	// about a third faster, another picture for a seed (krea2/README.md);
	// "" or "normal" for the reference.
	Speed     string          `json:"speed"`
	Precision krea2.Precision `json:"precision"`
}

// The mobile front's defaults.
const (
	defaultSize  = "768x1024"
	defaultSteps = 8
)

func (s *Server) generations(w http.ResponseWriter, r *http.Request) {
	if s.imager == nil {
		refuse(w, http.StatusNotFound, "not_found", "this server does not draw pictures")
		return
	}
	var req generationRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		refuse(w, http.StatusBadRequest, "invalid_request_error", "the request body is not the JSON this endpoint reads: "+err.Error())
		return
	}
	k, err := req.pictureRequest(s.imager)
	if rs, ok := s.imager.(resolver); ok && err == nil {
		k = rs.Resolve(k)
	}
	if c, ok := s.imager.(checker); ok && err == nil {
		err = c.Check(k)
	}
	if err != nil {
		refuse(w, http.StatusBadRequest, "invalid_request_error", err.Error())
		return
	}
	if req.Stream {
		s.streamGeneration(w, req, k)
		return
	}
	png, tm, err := s.draw(w, k, nil)
	if err != nil {
		refuse(w, http.StatusInternalServerError, "server_error", err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"created": time.Now().Unix(),
		"data": []map[string]any{{
			"b64_json":       base64.StdEncoding.EncodeToString(png),
			"revised_prompt": req.Prompt,
			"seed":           k.Seed,
			"timings":        timingsJSON(tm),
		}},
	})
}

// timingsJSON is where a picture's time went, in milliseconds: encode
// (the prompt, a starting picture), load (the DiT, when it was not on the
// card), sample, decode.
func timingsJSON(tm krea2.Timings) map[string]int64 {
	return map[string]int64{
		"encode_ms": tm.Encode.Milliseconds(), "load_ms": tm.Load.Milliseconds(),
		"sample_ms": tm.Sample.Milliseconds(), "decode_ms": tm.Decode.Milliseconds(),
		"total_ms": tm.Total.Milliseconds(),
	}
}

// draw draws the picture and returns it as a PNG, noting its cost for the
// log line.
func (s *Server) draw(w http.ResponseWriter, k PictureRequest, progress krea2.Progress) ([]byte, krea2.Timings, error) {
	img, tm, err := s.imager.Generate(k, progress)
	if err != nil {
		return nil, tm, err
	}
	var buf bytes.Buffer
	if err := s.imager.WritePNG(&buf, img, k); err != nil {
		return nil, tm, err
	}
	if rec, ok := w.(*recorder); ok {
		rec.reason = fmt.Sprintf("%dx%d, %d steps, seed %d, %s", k.Width, k.Height, k.Steps, k.Seed, tm.Total.Round(time.Millisecond))
	}
	return buf.Bytes(), tm, nil
}

// streamGeneration answers with server-sent events, named as OpenAI names
// those of a streamed picture: image_generation.progress after each step
// (step, steps), then image_generation.completed with the picture, or error.
// A client waiting behind another picture hears nothing until its own starts.
func (s *Server) streamGeneration(w http.ResponseWriter, req generationRequest, k PictureRequest) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		refuse(w, http.StatusInternalServerError, "server_error", "this connection cannot be streamed to")
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.WriteHeader(http.StatusOK)
	send := func(kind string, body map[string]any) {
		body["type"] = kind
		data, _ := json.Marshal(body)
		fmt.Fprintf(w, "event: %s\ndata: %s\n\n", kind, data)
		flusher.Flush()
	}
	png, tm, err := s.draw(w, k, func(step, steps int) {
		send("image_generation.progress", map[string]any{"step": step, "steps": steps})
	})
	if err != nil {
		send("error", map[string]any{"error": map[string]any{"type": "server_error", "message": err.Error()}})
		return
	}
	send("image_generation.completed", map[string]any{
		"created_at":     time.Now().Unix(),
		"b64_json":       base64.StdEncoding.EncodeToString(png),
		"revised_prompt": req.Prompt,
		"seed":           k.Seed,
		"timings":        timingsJSON(tm),
	})
}

func decodeImageBase64(s string) (image.Image, error) {
	if idx := strings.Index(s, ","); idx != -1 && strings.HasPrefix(s, "data:") {
		s = s[idx+1:]
	}
	s = strings.TrimSpace(s)
	data, err := base64.StdEncoding.DecodeString(s)
	if err != nil {
		return nil, fmt.Errorf("invalid base64 image: %w", err)
	}
	cfg, _, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("decode image config: %w", err)
	}
	// A phone's photo, 4160 x 3120 and more, is what match_image takes;
	// everything is scaled down after.
	const maxDim = flux3.MaxSide
	if cfg.Width > maxDim || cfg.Height > maxDim {
		return nil, fmt.Errorf("image dimension %dx%d exceeds %dx%d limit", cfg.Width, cfg.Height, maxDim, maxDim)
	}
	img, err := flux3.DecodeImage(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("decode image: %w", err)
	}
	return img, nil
}

// pictureRequest reads the request, refusing what it cannot do.
func (req generationRequest) pictureRequest(im Imager) (PictureRequest, error) {
	var p PictureRequest
	if strings.TrimSpace(req.Prompt) == "" {
		return p, fmt.Errorf("prompt is required")
	}
	if req.N > 1 {
		return p, fmt.Errorf("n is %d; this server draws one picture a request", req.N)
	}
	if req.ResponseFormat != "" && req.ResponseFormat != "b64_json" {
		return p, fmt.Errorf("response_format %q: only b64_json, there is nowhere to host a url", req.ResponseFormat)
	}
	defSize, defSteps := defaultSize, defaultSteps
	if im != nil {
		defSize, defSteps = im.Defaults()
	}
	size := req.Size
	if size == "" {
		size = defSize
	}
	ws, hs, ok := strings.Cut(size, "x")
	width, err1 := strconv.Atoi(ws)
	height, err2 := strconv.Atoi(hs)
	if !ok || err1 != nil || err2 != nil {
		return p, fmt.Errorf("size %q is not WIDTHxHEIGHT", req.Size)
	}
	steps := req.Steps
	if steps == 0 {
		steps = defSteps
	}
	p = PictureRequest{
		Prompt:     req.Prompt,
		Negative:   req.NegativePrompt,
		Width:      width,
		Height:     height,
		Steps:      steps,
		CFG:        1,
		HidePrompt: req.HidePrompt,
		SizeAsked:  req.Size != "",
	}
	if req.CFG != nil {
		p.CFG = *req.CFG
	}
	if req.Lora != "" {
		if im != nil && !im.SupportsLoRA() {
			return p, fmt.Errorf("lora is not supported by this model")
		}
		if req.Lora != filepath.Base(req.Lora) || strings.HasPrefix(req.Lora, ".") {
			return p, fmt.Errorf("lora %q: a file name in the LoRA directory", req.Lora)
		}
		p.Lora, p.LoraStrength = req.Lora, 1
		if req.LoraStrength != nil {
			p.LoraStrength = *req.LoraStrength
		}
		if p.LoraStrength < 0 || p.LoraStrength > krea2.MaxLoRAStrength {
			return p, fmt.Errorf("lora_strength %g: from 0 to %d", p.LoraStrength, krea2.MaxLoRAStrength)
		}
	}
	if len(req.Loras) > 0 {
		if im != nil && !im.SupportsLoRA() {
			return p, fmt.Errorf("loras is not supported by this model")
		}
		if len(req.Loras) > krea2.MaxLoRAs {
			return p, fmt.Errorf("loras: at most %d LoRAs in all", krea2.MaxLoRAs)
		}
		for _, u := range req.Loras {
			if u.Name == "" || u.Name != filepath.Base(u.Name) || strings.HasPrefix(u.Name, ".") {
				return p, fmt.Errorf("lora %q: a file name in the LoRA directory", u.Name)
			}
			if u.Strength < 0 || u.Strength > krea2.MaxLoRAStrength {
				return p, fmt.Errorf("lora strength %g: from 0 to %d", u.Strength, krea2.MaxLoRAStrength)
			}
		}
		p.Loras = req.Loras
	}
	if len(req.Images) > 0 {
		if im != nil && !im.SupportsImages() {
			return p, fmt.Errorf("images is not supported by this model")
		}
		if len(req.Images) > 4 {
			return p, fmt.Errorf("images: at most 4 reference images, got %d", len(req.Images))
		}
		for i, raw := range req.Images {
			img, err := decodeImageBase64(raw)
			if err != nil {
				return p, fmt.Errorf("images[%d]: %w", i, err)
			}
			p.Images = append(p.Images, img)
		}
	}
	if req.MatchImage {
		if im != nil && !im.SupportsImages() {
			return p, fmt.Errorf("match_image is not supported by this model")
		}
		if len(p.Images) == 0 {
			return p, fmt.Errorf("match_image needs at least one image")
		}
		p.MatchImage = true
	}
	if req.Denoise != nil {
		if d, ok := im.(denoiser); !ok || !d.SupportsDenoise() {
			return p, fmt.Errorf("denoise is not supported by this model")
		}
		if *req.Denoise <= 0 || *req.Denoise > 1 {
			return p, fmt.Errorf("denoise %g: above 0, at most 1", *req.Denoise)
		}
		p.Denoise = *req.Denoise
	}
	if req.Precision != "" {
		if err := req.Precision.Validate(); err != nil {
			return p, err
		}
		if d, ok := im.(denoiser); !ok || !d.SupportsDenoise() {
			return p, fmt.Errorf("precision is only supported by Krea 2")
		}
		p.Precision = req.Precision
	}
	switch req.Speed {
	case "", "normal":
	case krea2.SpeedRamp:
		if d, ok := im.(denoiser); !ok || !d.SupportsDenoise() {
			return p, fmt.Errorf("speed is not supported by this model")
		}
		p.Speed = req.Speed
	default:
		return p, fmt.Errorf("speed %q: normal or ramp", req.Speed)
	}
	if req.Seed != nil && *req.Seed >= 0 {
		p.Seed = uint64(*req.Seed)
	} else {
		// ComfyUI's seeds are under 2^50 from the front; so are these, so
		// that a client storing one as a JavaScript number keeps it whole.
		p.Seed = rand.Uint64N(1 << 50)
	}
	return p, nil
}
