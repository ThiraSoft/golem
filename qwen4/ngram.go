// Package qwen4 implements operations specific to Qwen4 MoE checkpoints.
package qwen4

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/ThiraSoft/golem/nn"
	"github.com/ThiraSoft/golem/tensors"
)

// NGramEmbedding looks up the per-layer token embedding in the mapped table.
// All state is immutable; history belongs to the calling sequence.
type NGramEmbedding struct {
	table          nn.Matrix
	scale          float32
	eos            int32
	perOrder       int
	multipliers    []uint64
	offsets, sizes []uint32
}

func LoadNGramEmbedding(g *tensors.GGUF) (*NGramEmbedding, error) {
	const prefix = "qwen4exp.ple."
	order, err := g.Uint32(prefix + "ngram_size")
	if err != nil {
		return nil, err
	}
	heads, err := g.Uint32(prefix + "heads_per_ngram")
	if err != nil {
		return nil, err
	}
	eos, err := g.Uint32(prefix + "eos_token_id")
	if err != nil {
		return nil, err
	}
	offsets, err := g.Uint32Slice(prefix + "head_offsets")
	if err != nil {
		return nil, err
	}
	sizes, err := g.Uint32Slice(prefix + "head_vocab_sizes")
	if err != nil {
		return nil, err
	}
	if order < 2 || heads == 0 || uint64(order-1)*uint64(heads) != uint64(len(offsets)) || len(sizes) != len(offsets) || eos > math.MaxInt32 {
		return nil, fmt.Errorf("qwen4: inconsistent n-gram head geometry")
	}
	raw, ok := g.Meta[prefix+"layer_multipliers"].([]any)
	if !ok || len(raw) != int(order) {
		return nil, fmt.Errorf("qwen4: expected %d n-gram multipliers", order)
	}
	mult := make([]uint64, len(raw))
	for i, x := range raw {
		switch n := x.(type) {
		case uint64:
			mult[i] = n
		case int64:
			mult[i] = uint64(n)
		default:
			return nil, fmt.Errorf("qwen4: invalid multiplier type %T", x)
		}
	}
	t, err := g.Get("per_layer_token_embd.weight")
	if err != nil {
		return nil, err
	}
	q, ok := nn.QuantOf(t.DType)
	if !ok || len(t.Shape) != 2 {
		return nil, fmt.Errorf("qwen4: invalid n-gram embedding tensor")
	}
	for i, size := range sizes {
		if size == 0 || uint64(offsets[i])+uint64(size) > uint64(t.Shape[1]) {
			return nil, fmt.Errorf("qwen4: n-gram head %d exceeds table", i)
		}
	}
	scale := float32(1)
	if s, ok := g.Tensors["per_layer_token_embd.scale"]; ok {
		if s.DType != "F32" || len(s.Raw) != 4 {
			return nil, fmt.Errorf("qwen4: invalid n-gram embedding scale")
		}
		scale = math.Float32frombits(binary.LittleEndian.Uint32(s.Raw))
	}
	return &NGramEmbedding{table: nn.Matrix{Rows: t.Shape[1], Cols: t.Shape[0], Data: t.Raw, Quant: q}, scale: scale, eos: int32(eos), perOrder: int(heads), multipliers: mult, offsets: offsets, sizes: sizes}, nil
}

func (e *NGramEmbedding) Width() int { return len(e.sizes) * e.table.Cols }

// Lookup concatenates the head embeddings into dst. Predecessors are in
// chronological order. Missing positions and those before EOS hash as EOS.
func (e *NGramEmbedding) Lookup(token int32, history []int32, dst []float32) {
	mixed := uint64(token) * e.multipliers[0]
	cut := false
	for back := 1; back < len(e.multipliers); back++ {
		id := e.eos
		if !cut && back <= len(history) {
			prev := history[len(history)-back]
			if prev >= 0 {
				id = prev
			}
		}
		cut = id == e.eos
		mixed ^= uint64(id) * e.multipliers[back]
		for h := (back - 1) * e.perOrder; h < back*e.perOrder; h++ {
			row := int(mixed%uint64(e.sizes[h])) + int(e.offsets[h])
			out := dst[h*e.table.Cols : (h+1)*e.table.Cols]
			e.table.Row(row, out)
			if e.scale != 1 {
				for j := range out {
					out[j] *= e.scale
				}
			}
		}
	}
}
