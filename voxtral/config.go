// Package voxtral runs Voxtral Mini 4B Realtime, which transcribes speech
// while it is being spoken, from a GGUF file and without cgo.
//
// The model is two transformers and a clock. A causal encoder reads the sound
// eighty milliseconds at a time, a projector makes one vector of each of
// those steps, and a decoder takes one step for each vector: its input is that
// vector added to the embedding of the token it wrote before. Most steps write
// a pad, which means that nothing more can be said yet, and the words come out
// a fixed delay after they were heard. Nothing is ever taken back.
//
// Both transformers are plain pre-norm stacks, which is what package qwen
// runs, so this package holds what is around them: the file, the spectrogram,
// the two convolutions, the projector and the clock.
package voxtral

import (
	"fmt"

	"github.com/ThiraSoft/golem/qwen"
	"github.com/ThiraSoft/golem/tensors"
)

const (
	// SampleRate is the rate the model hears at.
	SampleRate = 16000
	// StepSamples is the sound of one decoder step, eighty milliseconds.
	StepSamples = 1280

	hop        = 160
	window     = 400
	melsPerRow = 8 // spectrogram frames to a decoder step
	encPerRow  = 4 // encoder frames to a decoder step

	// leftPadSteps is the silence that comes before the sound, and
	// rightPadSteps what follows it past the delay, for the words that are
	// still inside the model when the sound ends.
	leftPadSteps  = 32
	rightPadSteps = 11

	// DefaultDelay is the delay the model is published with, in steps: 480 ms.
	DefaultDelay = 6

	bosToken = 1
	eosToken = 2
)

const (
	// maxSteps is the most decoder steps one pass of the encoder prepares.
	// The card takes sixteen in hardly longer than four; the processor takes
	// as long for each, and is better given back to the decoder sooner.
	maxSteps      = 16
	maxStepsOnCPU = 8
	// encoderRing holds the encoder's window of 750 frames and a pass.
	encoderRing = 1024
	// decoderRing is what the decoder remembers: five minutes and a half, where
	// the model was trained to look back over eleven. It is half the memory,
	// and what was said five minutes ago has no say in the next word.
	decoderRing = 4096
	// passRoom is what a ring keeps free of its window for the pass being
	// written, whose keys are all stored before any is read.
	passRoom = 128
)

type config struct {
	encoder, decoder *qwen.Config
	mels             int
	pad              int32
	timeDim          int
}

func loadConfig(g *tensors.GGUF) (*config, error) {
	arch, err := g.String("general.architecture")
	if err != nil {
		return nil, err
	}
	if arch != "voxtral_realtime" {
		return nil, fmt.Errorf("voxtral: architecture %q is not voxtral_realtime", arch)
	}
	const root = "stt.voxtral_realtime."
	read := func(name string) int {
		v, e := g.Uint32(root + name)
		if e != nil && err == nil {
			err = e
		}
		return int(v)
	}
	readFloat := func(name string) float32 {
		v, e := g.Float32(root + name)
		if e != nil && err == nil {
			err = e
		}
		return v
	}
	stack := func(part, dim, ffn string, ring int) *qwen.Config {
		c := &qwen.Config{
			Arch: arch, Dim: read(part + dim), Eps: readFloat(part + "rms_norm_eps"),
			MaxContext: ring, Blocks: make([]qwen.BlockConfig, read(part+"n_layers")),
		}
		for i := range c.Blocks {
			c.Blocks[i] = qwen.BlockConfig{
				Index: i, Heads: read(part + "n_heads"), KVHeads: read(part + "n_kv_heads"),
				HeadDim: read(part + "head_dim"), RoPEDims: read(part + "head_dim"),
				RoPEBase: float64(readFloat(part + "rope_theta")), FFN: read(part + ffn),
				Window: min(read(part+"sliding_window"), ring-passRoom),
			}
		}
		return c
	}
	c := &config{
		encoder: stack("encoder.", "d_model", "ffn_dim", encoderRing),
		decoder: stack("decoder.", "hidden_size", "intermediate_size", decoderRing),
		mels:    read("encoder.num_mel_bins"),
		pad:     int32(read("streaming_pad_token_id")),
		timeDim: read("time.embed_dim"),
	}
	c.decoder.Vocab = read("decoder.vocab_size")
	if factor := read("projector.downsample_factor"); err == nil && factor != encPerRow {
		err = fmt.Errorf("voxtral: the projector joins %d frames, and this engine is written for %d", factor, encPerRow)
	}
	if err != nil {
		return nil, err
	}
	for _, s := range []*qwen.Config{c.encoder, c.decoder} {
		for _, b := range s.Blocks {
			if b.KVHeads == 0 || b.Heads%b.KVHeads != 0 || b.HeadDim%2 != 0 {
				return nil, fmt.Errorf("voxtral: %d query heads, %d key heads, %d wide", b.Heads, b.KVHeads, b.HeadDim)
			}
		}
	}
	return c, nil
}
