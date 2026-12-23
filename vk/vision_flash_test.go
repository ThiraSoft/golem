package vk

import (
	"math"
	"math/rand"
	"testing"
)

// The tiled attention against softmax(q·k)·v done here, over picture sizes that
// fill the last tile and that leave it one patch.
func TestVisionFlashIsTheAttention(t *testing.T) {
	d, err := Open()
	if err != nil {
		t.Skip(err)
	}
	defer d.Close()
	const heads, hd = 2, visionFlashHead
	const dim = heads * hd
	p, err := NewVisionPipeline(d, VisionShape{Dim: dim, Heads: heads, HeadDim: hd, FFN: 8, Merge: 2, ProjDim: 8, Eps: 1e-6, RoPEBase: 10000})
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	// The sets of the other kernels name these too, and nothing runs them.
	if p.weights, err = d.Local(1024, bufferUsageStorage); err != nil {
		t.Fatal(err)
	}
	if p.parBuf, err = d.Local(1024, bufferUsageStorage); err != nil {
		t.Fatal(err)
	}
	if p.geluBuf, err = d.Local(1024, bufferUsageStorage); err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewSource(1))
	for _, n := range []int{4, 32, 64, 68, 132} {
		if err := p.scratchFor(n); err != nil {
			t.Fatal(err)
		}
		fill := func(n int) []float32 {
			v := make([]float32, n)
			for i := range v {
				v[i] = float32(rng.NormFloat64())
			}
			return v
		}
		q, k, qkv := fill(n*dim), fill(n*dim), fill(n*3*dim)
		for _, c := range []struct {
			b *Buffer
			v []float32
		}{{p.sc.q, q}, {p.sc.k, k}, {p.sc.qkv, qkv}} {
			if err := d.CopyInto(c.b, 0, asBytes(c.v)); err != nil {
				t.Fatal(err)
			}
		}
		back, err := d.Readback(n*dim*4, bufferUsageTransferDst)
		if err != nil {
			t.Fatal(err)
		}
		scale := float32(1 / math.Sqrt(hd))
		if err := d.Submit(func(r *Recorder) {
			p.attention(r, visionAttnPush{patches: uint32(n), dim: dim, head: hd, scale: scale})
			r.Barrier()
			r.Copy(back, 0, p.sc.mixed, n*dim*4)
		}); err != nil {
			t.Fatal(err)
		}
		got, worst := back.Floats(), 0.0
		for a := 0; a < n; a++ {
			for h := 0; h < heads; h++ {
				w, sum := make([]float64, n), 0.0
				for b := range w {
					s := 0.0
					for i := 0; i < hd; i++ {
						s += float64(q[a*dim+h*hd+i]) * float64(k[b*dim+h*hd+i])
					}
					w[b] = math.Exp(s * float64(scale))
					sum += w[b]
				}
				for i := 0; i < hd; i++ {
					want := 0.0
					for b := range w {
						want += w[b] / sum * float64(qkv[b*3*dim+2*dim+h*hd+i])
					}
					worst = max(worst, math.Abs(want-float64(got[a*dim+h*hd+i])))
				}
			}
		}
		back.Close()
		if worst > 1e-5 {
			t.Errorf("%d patches: off by %.2g", n, worst)
		}
	}
}
