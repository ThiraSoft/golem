package qwen3tts

import "github.com/ThiraSoft/golem/tensors"

// Codec is the speech tokenizer: the decoder from codes to samples, and the
// encoder a clone prompt is made with.
type Codec struct {
	file    *tensors.Model
	Decoder *Decoder
	Encoder *Encoder
}

// OpenCodec maps speech_tokenizer/model.safetensors.
func OpenCodec(path string) (*Codec, error) {
	f, err := tensors.Open(path)
	if err != nil {
		return nil, err
	}
	d, err := LoadDecoder(f)
	if err != nil {
		f.Close()
		return nil, err
	}
	e, err := LoadEncoder(f)
	if err != nil {
		f.Close()
		return nil, err
	}
	return &Codec{file: f, Decoder: d, Encoder: e}, nil
}

func (c *Codec) Close() error {
	c.Decoder.Close()
	return c.file.Close()
}
