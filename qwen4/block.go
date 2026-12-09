package qwen4

import (
	"github.com/ThiraSoft/golem/nn"
	"math"
	"sort"
)

func project(w nn.Matrix, x []float32) []float32 {
	b := nn.NewBatch(w.Cols, 1)
	b.F[0] = x
	b.Quantize()
	out := make([]float32, w.Rows)
	w.MatVec(b, out)
	return out
}
func sigmoid(v float32) float32 { return float32(1 / (1 + math.Exp(-float64(v)))) }
func normalizeStreams(x, gain []float32, eps float32) []float32 {
	out := append([]float32(nil), x...)
	for off := 0; off < len(x); off += 2048 {
		nn.RMSNormPlain(out[off:off+2048], gain[off:off+2048], eps)
	}
	return out
}
func (m mixer) mix(x []float32, eps float32) ([]float32, []float32) {
	norm := normalizeStreams(x, m.norm, eps)
	lo := project(m.down, norm)
	for i := range lo {
		lo[i] *= 0.25
	}
	nn.SiLU(lo[:256])
	gate := project(m.up, lo[:256])
	out := make([]float32, 2048)
	for i, v := range norm {
		out[i%2048] += v * sigmoid(gate[i])
	}
	for i := range out {
		out[i] *= 0.25
	}
	return out, lo[256:]
}
func combine(x, y, inject []float32) {
	for s, v := range inject {
		nn.AxpyFull(x[s*2048:(s+1)*2048], y, 2*sigmoid(v))
	}
}
func (e expert) forward(x []float32) []float32 {
	gate := project(e.gate, x)
	up := project(e.up, x)
	nn.SwiGLURange(gate, up, 0, len(up))
	return project(e.down, gate)
}
func (m *Model) ffn(layer int, x []float32) []float32 {
	b := &m.blocks[layer]
	logits := project(b.router, x)
	var ids [8]int32
	var weights [8]float32
	nn.SelectExperts(logits, ids[:], weights[:])
	sum := make([]float32, 2048)
	for k, id := range ids {
		e := b.experts[id]
		var y []float32
		if m.gpuExperts != nil {
			y = make([]float32, len(x))
			if err := m.gpuExperts.Forward(layer*len(b.experts)+int(id), e.gate, e.up, e.down, x, y); err != nil {
				panic(err)
			}
		} else {
			y = e.forward(x)
		}
		nn.AxpyFull(sum, y, weights[k])
	}
	nn.AxpyFull(sum, b.shared.forward(x), sigmoid(project(b.sharedGate, x)[0]))
	return sum
}
func (w pleWeights) apply(x, emb []float32, hist [][]float32, pos int, eps float32) {
	key := normalizeStreams(project(w.key, emb), w.keyNorm, eps)
	query := normalizeStreams(x, w.queryNorm, eps)
	value := project(w.value, emb)
	gated := make([]float32, len(x))
	for s := 0; s < 4; s++ {
		off := s * 2048
		score := nn.DotF32(key[off:off+2048], query[off:off+2048]) / float32(math.Sqrt(2048))
		a := float32(0)
		if score != 0 {
			a = float32(math.Copysign(math.Sqrt(max(1e-6, math.Abs(float64(score)))), float64(score)))
		}
		nn.AxpyFull(gated[off:off+2048], value, sigmoid(a))
	}
	hist[pos%len(hist)] = normalizeStreams(gated, w.convNorm, eps)
	conv := make([]float32, len(x))
	for k := 0; k < 4; k++ {
		prev := pos - (3-k)*3
		if prev >= 0 {
			for i, v := range hist[prev%len(hist)] {
				conv[i] += v * w.conv[i*4+k]
			}
		}
	}
	nn.SiLU(conv)
	for i := range x {
		x[i] += gated[i] + conv[i]
	}
}

type indexCache struct {
	sum    [128]float32
	pooled [][]float32
}

func (b *block) selectPositions(c *indexCache, x []float32, pos int, eps float32, rope *nn.RoPETable, base float64) []int {
	k := project(b.indexK, x)
	for i, v := range k {
		c.sum[i] += nn.RoundHalf(v)
	}
	if pos%4 == 3 {
		p := make([]float32, 128)
		for i, v := range c.sum {
			p[i] = v * 0.25
		}
		clear(c.sum[:])
		nn.RMSNormPlain(p, b.indexKNorm, eps)
		rope.Prepare(64, pos-3, base, nil)
		rope.Apply(p[:64])
		nn.RoundHalfRange(p)
		c.pooled = append(c.pooled, p)
	}
	if len(c.pooled) <= 512 {
		return nil
	}
	q := project(b.indexQ, x)
	rope.Prepare(64, pos, base, nil)
	for h := 0; h < 4; h++ {
		v := q[h*128 : (h+1)*128]
		nn.RMSNormPlain(v, b.indexQNorm, eps)
		rope.Apply(v[:64])
	}
	scores := make([]float32, len(c.pooled))
	order := make([]int, len(scores))
	for i, p := range c.pooled {
		order[i] = i
		for h := 0; h < 4; h++ {
			scores[i] += max(0, nn.DotF32(q[h*128:(h+1)*128], p))
		}
	}
	sort.SliceStable(order, func(i, j int) bool { return scores[order[i]] > scores[order[j]] })
	order = order[:512]
	sort.Ints(order)
	selected := make([]int, 0, 2051)
	for _, i := range order {
		selected = append(selected, 4*i, 4*i+1, 4*i+2, 4*i+3)
	}
	for i := 4 * len(c.pooled); i <= pos; i++ {
		selected = append(selected, i)
	}
	return selected
}
