package qwen3tts

// The codec's encoder, for the clone prompt: the reference recording to its
// codes, sixteen a frame.
//
// It is Kyutai's Mimi, the geometry the STT checkpoint ships, saved under
// Hugging Face's names. So it is read by internal/kyutai/mimi's loader through
// a renaming, not written a second time. Two things are more than a name:
// Hugging Face's attention stores q, k and v apart where Kyutai's stores them
// in one matrix, and it turns them by rotate_half where Kyutai turns adjacent
// pairs, so its conversion permuted the rows of q and k within each head; they
// are put back here.

import (
	"encoding/binary"
	"fmt"
	"math"
	"strings"

	"github.com/ThiraSoft/golem/internal/kyutai/mimi"
	"github.com/ThiraSoft/golem/tensors"
)

// Encoder is the reference's way into codes.
type Encoder struct {
	enc   *mimi.STTEncoder
	quant *mimi.Quantizer
}

const (
	encDModel = 512
	encHeads  = 8
)

func f32Bytes(v []float32) []byte {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(x))
	}
	return b
}

// unpermute puts back the rows of one of Hugging Face's q or k projections,
// [heads·64][in], in Kyutai's order: row h·64+2i is its row h·64+i, and row
// h·64+2i+1 its row h·64+32+i.
func unpermute(w []float32, in int) []float32 {
	out := make([]float32, len(w))
	head := encDModel / encHeads
	for h := 0; h < encHeads; h++ {
		for i := 0; i < head/2; i++ {
			copy(out[(h*head+2*i)*in:(h*head+2*i+1)*in], w[(h*head+i)*in:(h*head+i+1)*in])
			copy(out[(h*head+2*i+1)*in:(h*head+2*i+2)*in], w[(h*head+head/2+i)*in:(h*head+head/2+i+1)*in])
		}
	}
	return out
}

// LoadEncoder reads the encoder out of the speech tokenizer's file.
func LoadEncoder(f *tensors.Model) (*Encoder, error) {
	ts := map[string]tensors.Tensor{}
	put := func(name string, t tensors.Tensor) { ts[name] = t }
	for _, name := range f.Names() {
		t, _ := f.Get(name)
		rest, ok := strings.CutPrefix(name, "encoder.")
		if !ok {
			continue
		}
		switch {
		case strings.HasPrefix(rest, "encoder.layers."):
			// encoder.layers.N.conv.weight, encoder.layers.N.block.K.conv.weight
			rest = strings.TrimPrefix(rest, "encoder.layers.")
			put("encoder.model."+strings.Replace(rest, "conv.", "conv.conv.", 1), t)
		case strings.HasPrefix(rest, "downsample."):
			put("downsample.conv.conv.conv.weight", t)
		case strings.HasPrefix(rest, "quantizer."):
			rest = strings.TrimPrefix(rest, "quantizer.")
			rest = strings.Replace(rest, "semantic_residual_vector_quantizer", "rvq_first", 1)
			rest = strings.Replace(rest, "acoustic_residual_vector_quantizer", "rvq_rest", 1)
			rest = strings.Replace(rest, ".layers.", ".vq.layers.", 1)
			rest = strings.Replace(rest, ".codebook.embed_sum", "._codebook.embedding_sum", 1)
			rest = strings.Replace(rest, ".codebook.", "._codebook.", 1)
			put("quantizer."+rest, t)
		}
	}
	for i := 0; i < mimi.STTConfig.Geometry.NumLayers; i++ {
		hf := fmt.Sprintf("encoder.encoder_transformer.layers.%d.", i)
		ky := fmt.Sprintf("encoder_transformer.transformer.layers.%d.", i)
		for from, to := range map[string]string{
			"input_layernorm.weight": "norm1.weight", "input_layernorm.bias": "norm1.bias",
			"post_attention_layernorm.weight": "norm2.weight", "post_attention_layernorm.bias": "norm2.bias",
			"self_attn.o_proj.weight": "self_attn.out_proj.weight",
			"mlp.fc1.weight":          "linear1.weight", "mlp.fc2.weight": "linear2.weight",
			"self_attn_layer_scale.scale": "layer_scale_1.scale", "mlp_layer_scale.scale": "layer_scale_2.scale",
		} {
			t, err := f.Get(hf + from)
			if err != nil {
				return nil, err
			}
			put(ky+to, t)
		}
		var qkv []float32
		for _, p := range []string{"q", "k", "v"} {
			t, err := f.Get(hf + "self_attn." + p + "_proj.weight")
			if err != nil {
				return nil, err
			}
			w, err := t.F32()
			if err != nil {
				return nil, err
			}
			if p != "v" {
				w = unpermute(w, encDModel)
			}
			qkv = append(qkv, w...)
		}
		put(ky+"self_attn.in_proj.weight", tensors.Tensor{DType: "F32", Shape: []int{3 * encDModel, encDModel}, Raw: f32Bytes(qkv)})
	}
	m := tensors.FromTensors(ts)
	// The configuration says a window of 250 steps, and the reference does
	// not use it: Hugging Face's Mimi built with this checkpoint attends over
	// the whole recording, eager or sdpa alike. With the window, every code
	// after ten seconds came out different; without it, all but the last
	// frame's four are the reference's.
	cfg := mimi.STTConfig
	cfg.Geometry.Context = 0
	enc, err := mimi.LoadSTTEncoder(m, cfg)
	if err != nil {
		return nil, fmt.Errorf("qwen3tts: the codec's encoder: %w", err)
	}
	q, err := mimi.LoadQuantizer(m, mimi.STTConfig)
	if err != nil {
		return nil, fmt.Errorf("qwen3tts: the codec's quantizer: %w", err)
	}
	return &Encoder{enc: enc, quant: q}, nil
}

// Encode turns 24 kHz samples into codes, a frame per 1920 samples. A last
// partial frame is padded with silence, as the reference's convolutions pad.
func (e *Encoder) Encode(samples []float32) ([][Groups]int32, error) {
	n := (len(samples) + SamplesPerFrame - 1) / SamplesPerFrame
	padded := make([]float32, n*SamplesPerFrame)
	copy(padded, samples)
	latent, frames, err := e.enc.Latents(padded)
	if err != nil {
		return nil, err
	}
	out := make([][Groups]int32, frames)
	all := make([]int, e.quant.Codebooks)
	col := make([]float32, encDModel)
	for t := 0; t < frames; t++ {
		for c := range col {
			col[c] = latent[c*frames+t]
		}
		e.quant.Encode(col, all)
		for g := 0; g < Groups; g++ {
			out[t][g] = int32(all[g])
		}
	}
	return out, nil
}
