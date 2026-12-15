// Package qwen3tts runs Qwen3-TTS 12 Hz (the 1.7B Base checkpoint) in Go:
// voice cloning from a recording and its transcript, text to 24 kHz speech,
// played as it is drawn.
//
// Four parts, each checked against the PyTorch reference (ref/qwen3tts):
//
//   - the talker, a 28-block Qwen3 stack that draws the first of sixteen
//     codes a frame, twelve and a half frames a second;
//   - the code predictor, a 5-block Qwen3 stack that draws the fifteen others
//     of the frame, one after the other;
//   - the codec decoder, codes to samples, causal from end to end, so that a
//     frame is heard as soon as it is drawn;
//   - the clone prompt: the reference's codes (a Mimi encoder) and its
//     speaker vector (an ECAPA-TDNN on a mel spectrogram).
//
// The two stacks are qwen's: a talker block is a Qwen3 block, with an input
// that is a sum of embeddings rather than a token.
package qwen3tts

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
)

// SampleRate is the rate of the audio in and out.
const SampleRate = 24000

// FrameRate is how many frames of codes a second of audio holds.
const FrameRate = 12.5

// SamplesPerFrame is the decoder's upsampling, 24000 / 12.5.
const SamplesPerFrame = 1920

// Groups is how many codes a frame carries.
const Groups = 16

type stackConfig struct {
	Hidden     int     `json:"hidden_size"`
	Layers     int     `json:"num_hidden_layers"`
	Heads      int     `json:"num_attention_heads"`
	KVHeads    int     `json:"num_key_value_heads"`
	HeadDim    int     `json:"head_dim"`
	FFN        int     `json:"intermediate_size"`
	Vocab      int     `json:"vocab_size"`
	Eps        float64 `json:"rms_norm_eps"`
	RopeTheta  float64 `json:"rope_theta"`
	CodeGroups int     `json:"num_code_groups"`
}

// Config is what config.json says, the part this package reads.
type Config struct {
	Talker struct {
		stackConfig
		TextVocab     int            `json:"text_vocab_size"`
		TextHidden    int            `json:"text_hidden_size"`
		CodecBOS      int32          `json:"codec_bos_id"`
		CodecEOS      int32          `json:"codec_eos_token_id"`
		CodecPad      int32          `json:"codec_pad_id"`
		CodecThink    int32          `json:"codec_think_id"`
		CodecNoThink  int32          `json:"codec_nothink_id"`
		CodecThinkBOS int32          `json:"codec_think_bos_id"`
		CodecThinkEOS int32          `json:"codec_think_eos_id"`
		Languages     map[string]int `json:"codec_language_id"`
		Predictor     stackConfig    `json:"code_predictor_config"`
	} `json:"talker_config"`
	TTSBOS    int32  `json:"tts_bos_token_id"`
	TTSEOS    int32  `json:"tts_eos_token_id"`
	TTSPad    int32  `json:"tts_pad_token_id"`
	ModelType string `json:"tts_model_type"`
	Tokenizer string `json:"tokenizer_type"`
}

// LoadConfig reads dir/config.json and refuses a checkpoint this package was
// not written for.
func LoadConfig(dir string) (*Config, error) {
	data, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	var c Config
	if err := json.Unmarshal(data, &c); err != nil {
		return nil, fmt.Errorf("qwen3tts: config.json: %w", err)
	}
	if c.Tokenizer != "qwen3_tts_tokenizer_12hz" {
		return nil, fmt.Errorf("qwen3tts: tokenizer %q, only the 12 Hz one is read here", c.Tokenizer)
	}
	if c.ModelType != "base" {
		return nil, fmt.Errorf("qwen3tts: a %q checkpoint; voice cloning needs the Base one", c.ModelType)
	}
	t := &c.Talker
	if t.CodeGroups != Groups || t.Predictor.CodeGroups != Groups {
		return nil, fmt.Errorf("qwen3tts: %d code groups, this package reads %d", t.CodeGroups, Groups)
	}
	if t.HeadDim == 0 {
		t.HeadDim = t.Hidden / t.Heads
	}
	if t.Predictor.HeadDim == 0 {
		t.Predictor.HeadDim = t.Predictor.Hidden / t.Predictor.Heads
	}
	return &c, nil
}

// Language is the codec's language tag for a language name ("french"), as the
// reference spells it.
func (c *Config) Language(name string) (int32, error) {
	id, ok := c.Talker.Languages[name]
	if !ok {
		return 0, fmt.Errorf("qwen3tts: language %q unknown", name)
	}
	return int32(id), nil
}
