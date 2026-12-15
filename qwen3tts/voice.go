package qwen3tts

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
)

// Voice is a clone prompt: the reference's transcript, its codes, and the
// speaker vector the talker reads among its tags.
type Voice struct {
	Text    string          `json:"text"`
	Codes   [][Groups]int32 `json:"codes"`
	Speaker []float32       `json:"speaker"`
}

func negInf() float64 { return math.Inf(-1) }

// NewVoice makes a clone prompt from a reference recording at 24 kHz and what
// it says. It costs a few seconds on the processor; SaveVoice keeps the
// result.
func (m *Model) NewVoice(samples []float32, text string) (*Voice, error) {
	if len(samples) < SampleRate {
		return nil, fmt.Errorf("qwen3tts: a reference of %.2f s is too short to clone", float64(len(samples))/SampleRate)
	}
	if text == "" {
		return nil, fmt.Errorf("qwen3tts: the reference's transcript is required")
	}
	codes, err := m.codec.Encoder.Encode(samples)
	if err != nil {
		return nil, err
	}
	if len(codes) > promptFrames {
		return nil, fmt.Errorf("qwen3tts: a reference of %d frames, at most %d (%.0f s)", len(codes), promptFrames, promptFrames/FrameRate)
	}
	return &Voice{Text: text, Codes: codes, Speaker: m.speaker.Embed(Mel(samples))}, nil
}

// SaveVoice writes a clone prompt as JSON.
func SaveVoice(path string, v *Voice) error {
	data, err := json.Marshal(v)
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0o644)
}

// LoadVoice reads what SaveVoice wrote.
func LoadVoice(path string) (*Voice, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var v Voice
	if err := json.Unmarshal(data, &v); err != nil {
		return nil, fmt.Errorf("qwen3tts: %s: %w", path, err)
	}
	if len(v.Codes) == 0 || len(v.Speaker) == 0 || v.Text == "" {
		return nil, fmt.Errorf("qwen3tts: %s is not a whole voice", path)
	}
	return &v, nil
}
