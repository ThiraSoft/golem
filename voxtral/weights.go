package voxtral

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/ThiraSoft/golem/nn"
	"github.com/ThiraSoft/golem/qwen"
	"github.com/ThiraSoft/golem/tensors"
)

type weights struct {
	filters []float32 // mels x bins
	window  []float32

	conv0, conv1     nn.Conv1d
	encoder          *qwen.Weights
	linear1, linear2 nn.Matrix
	decoder          *qwen.Weights
}

// file reads tensors and keeps the first error, so that a list of them reads
// as a list.
type file struct {
	g   *tensors.GGUF
	err error
}

func (f *file) get(name string, shape ...int) tensors.Tensor {
	t, ok := f.g.Tensors[name]
	switch {
	case f.err != nil:
	case !ok:
		f.err = fmt.Errorf("voxtral: tensor %q is absent", name)
	case fmt.Sprint(t.Shape) != fmt.Sprint(shape):
		f.err = fmt.Errorf("voxtral: tensor %q is %v, not %v", name, t.Shape, shape)
	}
	return t
}

func (f *file) floats(name string, shape ...int) []float32 {
	t := f.get(name, shape...)
	if f.err == nil && t.DType != "F32" {
		f.err = fmt.Errorf("voxtral: tensor %q is %s, not F32", name, t.DType)
	}
	if f.err != nil {
		return nil
	}
	out := make([]float32, len(t.Raw)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(t.Raw[4*i:]))
	}
	return out
}

func (f *file) matrix(name string, rows, cols int) nn.Matrix {
	t := f.get(name, cols, rows) // GGUF writes the row length first
	q, ok := nn.QuantOf(t.DType)
	if f.err == nil && !ok {
		f.err = fmt.Errorf("voxtral: tensor %q is %s, which is not a weight format", name, t.DType)
	}
	return nn.Matrix{Data: t.Raw, Quant: q, Rows: rows, Cols: cols}
}

// biased is a matrix and the bias beside it.
func (f *file) biased(name string, rows, cols int) nn.Matrix {
	m := f.matrix(name+".weight", rows, cols)
	m.Bias = f.floats(name+".bias", rows)
	return m
}

func loadWeights(g *tensors.GGUF, c *config, delay int) (*weights, error) {
	f := &file{g: g}
	w := &weights{
		filters: f.floats("frontend.mel_filterbank", window/2+1, c.mels),
		window:  f.floats("frontend.window", window),
	}

	dim := c.encoder.Dim
	w.conv0 = nn.Conv1d{
		Weights: f.floats("enc.conv.0.weight", 3, c.mels, dim), Bias: f.floats("enc.conv.0.bias", dim),
		Inputs: c.mels, Outputs: dim, Kernel: 3, Stride: 1, Dilation: 1,
	}
	w.conv1 = nn.Conv1d{
		Weights: f.floats("enc.conv.1.weight", 3, dim, dim), Bias: f.floats("enc.conv.1.bias", dim),
		Inputs: dim, Outputs: dim, Kernel: 3, Stride: 2, Dilation: 1,
	}
	w.encoder = &qwen.Weights{OutputNorm: f.floats("enc.final_norm.weight", dim)}
	for i, b := range c.encoder.Blocks {
		p := fmt.Sprintf("enc.blocks.%d.", i)
		heads, kv := b.Heads*b.HeadDim, b.KVHeads*b.HeadDim
		w.encoder.Blocks = append(w.encoder.Blocks, qwen.BlockWeights{
			AttnNorm: f.floats(p+"norm_attn.weight", dim),
			FFNNorm:  f.floats(p+"norm_ffn.weight", dim),
			Q:        f.biased(p+"attn.q", heads, dim),
			K:        f.matrix(p+"attn.k.weight", kv, dim),
			V:        f.biased(p+"attn.v", kv, dim),
			O:        f.biased(p+"attn.out", dim, heads),
			Gate:     f.matrix(p+"ffn.gate.weight", b.FFN, dim),
			Up:       f.matrix(p+"ffn.up.weight", b.FFN, dim),
			Down:     f.biased(p+"ffn.down", dim, b.FFN),
		})
	}

	out := c.decoder.Dim
	w.linear1 = f.matrix("proj.linear_1.weight", out, encPerRow*dim)
	w.linear2 = f.matrix("proj.linear_2.weight", out, out)

	w.decoder = &qwen.Weights{
		TokenEmbd:  f.matrix("dec.token_embd.weight", c.decoder.Vocab, out),
		OutputNorm: f.floats("dec.output_norm.weight", out),
	}
	when := timeEmbedding(f.floats("dec.time_embed.inv_freq", c.timeDim/2), delay)
	for i, b := range c.decoder.Blocks {
		p := fmt.Sprintf("dec.blocks.%d.", i)
		heads, kv := b.Heads*b.HeadDim, b.KVHeads*b.HeadDim
		down := f.get(p+"ada.linear_1.weight", out, adaRank(g, p))
		block := qwen.BlockWeights{
			AttnNorm: f.floats(p+"norm_attn.weight", out),
			FFNNorm:  f.floats(p+"norm_ffn.weight", out),
			Q:        f.matrix(p+"attn.q.weight", heads, out),
			K:        f.matrix(p+"attn.k.weight", kv, out),
			V:        f.matrix(p+"attn.v.weight", kv, out),
			O:        f.matrix(p+"attn.o.weight", out, heads),
			Gate:     f.matrix(p+"ffn.gate.weight", b.FFN, out),
			Up:       f.matrix(p+"ffn.up.weight", b.FFN, out),
			Down:     f.matrix(p+"ffn.down.weight", out, b.FFN),
		}
		if f.err != nil {
			return nil, f.err
		}
		rank := down.Shape[1]
		f.condition(block.FFNNorm, when, p, rank)
		w.decoder.Blocks = append(w.decoder.Blocks, block)
	}
	return w, f.err
}

func adaRank(g *tensors.GGUF, prefix string) int {
	if t, ok := g.Tensors[prefix+"ada.linear_1.weight"]; ok && len(t.Shape) == 2 {
		return t.Shape[1]
	}
	return 0
}

// timeEmbedding is the delay as the decoder is told it: the cosines of its
// multiples, then their sines.
func timeEmbedding(freq []float32, delay int) []float32 {
	out := make([]float32, 2*len(freq))
	for i, f := range freq {
		angle := float64(float32(delay) * f)
		out[i] = float32(math.Cos(angle))
		out[len(freq)+i] = float32(math.Sin(angle))
	}
	return out
}

// condition folds the delay into a block's feed-forward norm. Every block
// scales the normed stream by one plus a small function of the delay, and the
// delay does not change while a model is open, so the scale belongs in the
// gain the norm already multiplies by.
func (f *file) condition(gain, when []float32, prefix string, rank int) {
	hidden := make([]float32, rank)
	f.product(f.matrix(prefix+"ada.linear_1.weight", rank, len(when)), when, hidden)
	nn.GELUErf(hidden)
	scale := make([]float32, len(gain))
	f.product(f.matrix(prefix+"ada.linear_2.weight", len(gain), rank), hidden, scale)
	for i := range gain {
		gain[i] *= 1 + scale[i]
	}
}

// product is y = m*x in floats, for the matrices read once at the opening.
func (f *file) product(m nn.Matrix, x, y []float32) {
	if f.err != nil {
		return
	}
	row := make([]float32, m.Cols)
	for r := range y {
		m.Row(r, row)
		y[r] = nn.DotF32(row, x)
	}
}
