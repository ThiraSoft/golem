package qwen

import (
	"math"
	"math/rand"
	"testing"

	"github.com/ThiraSoft/golem/nn"
)

// plainModel is two blocks with biases and no head norms, of random weights,
// which is the shape of a Voxtral encoder and small enough to make on the
// spot.
func plainModel(window, ring int) *Model {
	const dim, heads, headDim, ffn = 256, 4, 64, 512
	r := rand.New(rand.NewSource(5))
	matrix := func(rows, cols int, biased bool) nn.Matrix {
		raw := make([]byte, 0, rows*cols*2)
		for i := 0; i < rows*cols; i++ {
			v := math.Float32bits(float32(r.NormFloat64())/16) >> 16
			raw = append(raw, byte(v), byte(v>>8))
		}
		m := nn.Matrix{Data: nn.QuantizeQ8_0BF16(raw, rows, cols), Quant: nn.Q8_0, Rows: rows, Cols: cols}
		if biased {
			m.Bias = make([]float32, rows)
			for i := range m.Bias {
				m.Bias[i] = float32(r.NormFloat64()) / 4
			}
		}
		return m
	}
	ones := make([]float32, dim)
	for i := range ones {
		ones[i] = 1
	}
	cfg := &Config{Dim: dim, Eps: 1e-5, MaxContext: ring}
	w := &Weights{OutputNorm: ones}
	for i := 0; i < 2; i++ {
		cfg.Blocks = append(cfg.Blocks, BlockConfig{
			Index: i, Heads: heads, KVHeads: heads, HeadDim: headDim,
			RoPEBase: 1e6, RoPEDims: headDim, FFN: ffn, Window: window,
		})
		w.Blocks = append(w.Blocks, BlockWeights{
			AttnNorm: ones, FFNNorm: ones,
			Q: matrix(heads*headDim, dim, true), K: matrix(heads*headDim, dim, false),
			V: matrix(heads*headDim, dim, true), O: matrix(dim, heads*headDim, true),
			Gate: matrix(ffn, dim, false), Up: matrix(ffn, dim, false), Down: matrix(dim, ffn, true),
		})
	}
	return NewDense(cfg, w)
}

// runWidths feeds the same sixty rows in passes of a width and returns every
// hidden state.
func runWidths(m *Model, width int) []float32 {
	const n = 60
	r := rand.New(rand.NewSource(6))
	var out []float32
	var rows [][]float32
	var at []Place
	for p := 0; p < n; p++ {
		row := make([]float32, m.Cfg.Dim)
		for i := range row {
			row[i] = float32(r.NormFloat64())
		}
		rows, at = append(rows, row), append(at, Place{Cache: m.Cache(), Pos: p})
		if len(rows) == width || p == n-1 {
			for _, h := range m.ForwardEmbeddings(rows, at) {
				out = append(out, h...)
			}
			rows, at = nil, nil
		}
	}
	return out
}

func apart(a, b []float32) float64 {
	var d, s float64
	for i := range a {
		e := float64(a[i] - b[i])
		d += e * e
		s += float64(b[i]) * float64(b[i])
	}
	return math.Sqrt(d / s)
}

func TestWindow(t *testing.T) {
	// A window nothing falls out of is no window.
	whole := runWidths(plainModel(0, 128), 1)
	if d := apart(runWidths(plainModel(64, 128), 1), whole); d > 3e-2 {
		t.Errorf("a window over everything is %.1e away from none", d)
	}
	// Neither the width of the passes nor where the ring wraps is in the answer.
	want := runWidths(plainModel(20, 128), 1)
	if d := apart(want, whole); d < 1e-1 {
		t.Errorf("a window of 20 changes nothing: %.1e", d)
	}
	for _, c := range []struct{ ring, width int }{{128, 4}, {128, 7}, {27, 1}, {27, 7}, {32, 8}} {
		if d := apart(runWidths(plainModel(20, c.ring), c.width), want); d > 1e-6 {
			t.Errorf("a ring of %d read %d at a time is %.1e away", c.ring, c.width, d)
		}
	}
}

// The card on the same blocks: biases, no head norms, a window and a wrapped
// ring, with the ordinary attention and with the split one.
func TestPlainBlocksOnVulkan(t *testing.T) {
	want := runWidths(plainModel(20, 64), 1)
	for _, split := range []bool{false, true} {
		for _, width := range []int{1, 4, 16} {
			m := plainModel(20, 64)
			if err := m.UseVulkanStack(); err != nil {
				t.Skip(err)
			}
			if split {
				if err := m.UseSplitDecode(); err != nil {
					t.Fatal(err)
				}
			}
			if d := apart(runWidths(m, width), want); d > 3e-2 {
				t.Errorf("split %v, %d at a time: %.1e away from the processor", split, width, d)
			} else {
				t.Logf("split %v, %d at a time: %.1e", split, width, d)
			}
			m.Close()
		}
	}
}
