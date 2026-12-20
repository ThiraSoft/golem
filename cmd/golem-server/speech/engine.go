// Package speech binds golem's two speech engines, Pocket TTS and Qwen3-TTS,
// to what golem-server's /v1/audio/speech needs: voices, clips, frames as
// they are made. Ported from gladyss's synthese, without its playback,
// pitch, effects and autotune.
package speech

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
)

// SampleRate is both engines' rate.
const SampleRate = 24000

// ErrBadRequest is wrapped by every error that is the request's fault.
var ErrBadRequest = errors.New("bad request")

type badRequest struct{ msg string }

func (e *badRequest) Error() string        { return e.msg }
func (e *badRequest) Is(target error) bool { return target == ErrBadRequest }

func refuse(format string, args ...any) error {
	return &badRequest{fmt.Sprintf(format, args...)}
}

// Info is what a client needs to know to ask for speech.
type Info struct {
	Voices         []string `json:"voices"`
	Default        string   `json:"default"`
	Clone          bool     `json:"clone"`
	ClipSeconds    [2]int   `json:"clip_seconds"`
	NeedsVoiceText bool     `json:"needs_voice_text"`
	Languages      []string `json:"languages"`
}

// Request is one utterance.
type Request struct {
	Text     string
	Voice    string    // a name; ignored when Clip is set
	Clip     []float32 // mono at SampleRate
	ClipText string    // what the clip says
	Language string    // Qwen3-TTS only; "" means the engine's default
}

// Engine speaks.
type Engine interface {
	Info() Info
	// Speak hands frames of samples in [-1, 1] at SampleRate to frame as
	// they are made. usedVoice is the voice's name, or "clip"; capped says
	// Qwen3-TTS's frame cap, not the model, ended the utterance.
	Speak(ctx context.Context, r Request, frame func([]float32) error) (usedVoice string, capped bool, err error)
	Close() error
}

// Options are the server's flags.
type Options struct {
	Language string // pocket-tts: which of the checkpoint's languages; Qwen3-TTS: the default language
	Voice    string // pocket-tts: the default voice
	Vulkan   bool   // Qwen3-TTS: run on the card
}

func exists(p string) bool {
	_, err := os.Stat(p)
	return err == nil
}

// Detect tells the checkpoint in dir by its files: "qwen" or "pocket".
func Detect(dir string) (string, error) {
	if exists(filepath.Join(dir, "config.json")) && exists(filepath.Join(dir, "model.safetensors")) &&
		exists(filepath.Join(dir, "speech_tokenizer", "model.safetensors")) {
		return "qwen", nil
	}
	found, _ := filepath.Glob(filepath.Join(dir, "languages", "*", "model.safetensors"))
	if len(found) > 0 {
		return "pocket", nil
	}
	return "", fmt.Errorf("%s holds no speech checkpoint: neither Qwen3-TTS (config.json, model.safetensors, speech_tokenizer/model.safetensors) nor Pocket TTS (languages/<language>/model.safetensors)", dir)
}

// Open loads the checkpoint in dir.
func Open(dir string, o Options) (Engine, error) {
	kind, err := Detect(dir)
	if err != nil {
		return nil, err
	}
	if kind == "qwen" {
		return openQwen(dir, o)
	}
	return openPocket(dir, o)
}
