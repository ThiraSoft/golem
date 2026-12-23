package vk

import (
	"math"
	"math/rand"
	"sort"
	"testing"
	"unsafe"

	"github.com/ThiraSoft/golem/nn"
)

// The indexer's three kernels against qwen4/block.go selectPositions' rules,
// then the sparse attention against a softmax over the positions they keep.
// A conversation of 2600 positions in passes of 64, so the last passes are
// past the 512 pools an attention reads whole.
func TestIndexAndSparseAttention(t *testing.T) {
	d := open(t)
	t.Cleanup(d.Close)
	const (
		maxContext = 4096
		maxPools   = maxContext / 4
		maskWords  = maxPools / 32
		ring       = 128
		width      = 64
		total      = 2600
		eps        = 1e-6
		base       = 1e7
	)
	rng := rand.New(rand.NewSource(3))
	pipe := func(spirv []byte, binds int, push uintptr) *Pipeline {
		p, err := d.NewPipeline(spirv, binds, uint32(push))
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(p.Close)
		return p
	}
	prep := pipe(qwen4IndexPrepSPIRV, 9, unsafe.Sizeof(indexPrepPush{}))
	score := pipe(qwen4IndexScoreSPIRV, 5, unsafe.Sizeof(indexScorePush{}))
	sel := pipe(qwen4IndexSelectSPIRV, 3, unsafe.Sizeof(indexSelectPush{}))
	buf := func(bytes int) *Buffer {
		b, err := d.Host(bytes, bufferUsageStorage)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(b.Close)
		return b
	}
	floats := func(n int, scale float32) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = (rng.Float32()*2 - 1) * scale
		}
		return v
	}
	proj := buf(width * indexRows * 4)
	raw := buf(ring * 128 * 4)
	pooled := buf(maxPools * 128 * 2)
	scores := buf(indexGroup * maxPools * 4)
	mask := buf(width * maskWords * 4)
	kNormV, qNormV := floats(128, 1), floats(128, 1)
	for i := range kNormV {
		kNormV[i] += 1.5
		qNormV[i] += 1.5
	}
	kNorm, qNorm := buf(128*4), buf(128*4)
	copy(kNorm.Floats(), kNormV)
	copy(qNorm.Floats(), qNormV)
	posB, slotB := buf(width*4), buf(width*4)
	mposB, poolB := buf(width*16), buf(width*16)
	// A picture of 20 by 15 from position 502 on, which starts and ends
	// inside a pool; the text after it goes on from its longest side.
	sections := nn.Sections{11, 11, 10, 0}
	axes := func(p int) [4]int {
		const start, wide, high = 502, 20, 15
		switch {
		case p < start:
			return [4]int{p, p, p, 0}
		case p < start+wide*high:
			r := p - start
			return [4]int{start, start + r/wide, start + r%wide, 0}
		}
		q := p - wide*high + wide
		return [4]int{q, q, q, 0}
	}

	set := func(p *Pipeline, bs ...*Buffer) *Set {
		s, err := p.NewSet(bs)
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	setPrep := set(prep, proj, raw, pooled, kNorm, qNorm, posB, slotB, mposB, poolB)
	setScore := set(score, proj, pooled, scores, posB, slotB)
	setSel := set(sel, scores, mask, posB)

	// The reference: the pools as qwen4/block.go builds them.
	var sum [128]float32
	var refPools [][]float32
	var rope nn.RoPETable
	var lastQ [][]float32
	var lastPos []int
	for from := 0; from < total; from += width {
		cols := min(width, total-from)
		pf := proj.Floats()
		pos := make([]uint32, width)
		lastQ, lastPos = nil, nil
		for c := 0; c < cols; c++ {
			pos[c] = uint32(from + c)
			row := floats(indexRows, 2)
			copy(pf[c*indexRows:], row)
			p := from + c
			for i := 0; i < 128; i++ {
				sum[i] += nn.RoundHalf(row[i])
			}
			if p%4 == 3 {
				k := make([]float32, 128)
				for i, v := range sum {
					k[i] = v * 0.25
				}
				sum = [128]float32{}
				nn.RMSNormPlain(k, kNormV, eps)
				rope.PrepareMulti(64, axes(p-3), base, sections, nil)
				rope.Apply(k[:64])
				nn.RoundHalfRange(k)
				refPools = append(refPools, k)
			}
			q := append([]float32(nil), row[128:]...)
			rope.PrepareMulti(64, axes(p), base, sections, nil)
			for h := 0; h < 4; h++ {
				v := q[h*128 : (h+1)*128]
				nn.RMSNormPlain(v, qNormV, eps)
				rope.Apply(v[:64])
			}
			lastQ = append(lastQ, q)
			lastPos = append(lastPos, p)
		}
		copy(posB.Bytes(), asBytesU32(pos))
		mpos, pool := asU32(mposB.Bytes()), asU32(poolB.Bytes())
		for c := 0; c < cols; c++ {
			for i, v := range axes(from + c) {
				mpos[4*c+i] = uint32(v)
			}
			for i, v := range axes((from + c) / 4 * 4) {
				pool[4*c+i] = uint32(v)
			}
		}
		clear(slotB.Bytes())
		prog, err := d.Compile(func(r *Recorder) {
			pp := indexPrepPush{Mode: 0, Ring: ring, MaxPools: maxPools, Eps: eps, RoPEBase: base, Sections: [4]uint32{11, 11, 10, 0}}
			r.Dispatch(setPrep, uint32(cols), unsafe.Pointer(&pp))
			r.Barrier()
			pp.Mode = 1
			r.Dispatch(setPrep, uint32(cols), unsafe.Pointer(&pp))
			r.Barrier()
			sp := indexScorePush{MaxPools: maxPools, First: 0, Columns: uint32(cols), TopK: indexTopK}
			r.DispatchColumns(setScore, maxPools/256, uint32((cols+7)/8), unsafe.Pointer(&sp))
			r.Barrier()
			lp := indexSelectPush{MaxPools: maxPools, First: 0, Columns: uint32(cols), TopK: indexTopK, MaskWords: maskWords}
			r.Dispatch(setSel, uint32(cols), unsafe.Pointer(&lp))
		})
		if err != nil {
			t.Fatal(err)
		}
		if err := prog.Run(); err != nil {
			t.Fatal(err)
		}
		prog.Close()
	}

	// The pooled keys: within a few halves' rounding of the reference: the
	// card turns them with a float cosine, the reference with a double one.
	words := asU32(pooled.Bytes())
	cardPool := func(i int) []float32 {
		k := make([]float32, 128)
		for j := 0; j < 64; j++ {
			w := words[i*64+j]
			k[2*j] = nn.HalfToFloat(uint16(w))
			k[2*j+1] = nn.HalfToFloat(uint16(w >> 16))
		}
		return k
	}
	worst := 0.0
	for i, want := range refPools {
		for j, v := range cardPool(i) {
			e := math.Abs(float64(v-want[j])) / (math.Abs(float64(want[j])) + 0.1)
			worst = max(worst, e)
		}
	}
	t.Logf("%d pools, worst relative difference %.2g", len(refPools), worst)
	if worst > 5e-3 {
		t.Fatalf("pooled keys off by %.3g", worst)
	}

	// The queries, prepared in place.
	pf := proj.Floats()
	for c, q := range lastQ {
		for i, v := range q {
			if g := pf[c*indexRows+128+i]; math.Abs(float64(g-v)) > 5e-3*(0.1+math.Abs(float64(v))) {
				t.Fatalf("column %d query %d: %g, want %g", c, i, g, v)
			}
		}
	}

	// The masks: the reference's choice from the card's own pools, except
	// where a pool's score is within rounding of the threshold.
	maskW := asU32(mask.Bytes())
	sparse := 0
	for c, p := range lastPos {
		n := (p + 1) / 4
		if n <= indexTopK {
			continue
		}
		sparse++
		sc := make([]float64, n)
		order := make([]int, n)
		for i := 0; i < n; i++ {
			order[i] = i
			k := cardPool(i)
			for h := 0; h < 4; h++ {
				sc[i] += max(0, float64(nn.DotF32(lastQ[c][h*128:(h+1)*128], k)))
			}
		}
		sort.SliceStable(order, func(a, b int) bool { return sc[order[a]] > sc[order[b]] })
		thr := sc[order[indexTopK-1]]
		want := make([]bool, n)
		for _, i := range order[:indexTopK] {
			want[i] = true
		}
		got, off := 0, 0
		for i := 0; i < n; i++ {
			bit := maskW[c*maskWords+i/32]>>(i%32)&1 == 1
			if bit {
				got++
			}
			if bit != want[i] {
				if math.Abs(sc[i]-thr) > 1e-4*thr {
					t.Fatalf("column %d (position %d) pool %d: card %v, score %.6g against threshold %.6g", c, p, i, bit, sc[i], thr)
				}
				off++
			}
		}
		if got != indexTopK {
			t.Fatalf("column %d: %d pools chosen", c, got)
		}
		if off > 4 {
			t.Errorf("column %d: %d pools at the threshold differ", c, off)
		}
	}
	if sparse == 0 {
		t.Fatal("no column was sparse")
	}
	t.Logf("%d sparse columns agree", sparse)

	// The attention over those masks, whole and split, against a softmax over
	// the kept positions.
	const heads, kvHeads, dim = 16, 2, 256
	cols := len(lastPos)
	qOut := buf(cols * heads * dim * 4)
	copy(qOut.Floats(), floats(cols*heads*dim, 0.2))
	qIn := buf(cols * heads * 512 * 4)
	copy(qIn.Floats(), floats(cols*heads*512, 1))
	kc, vc := buf(kvHeads*maxContext*dim*2), buf(kvHeads*maxContext*dim*2)
	kh, vh := make([]float32, kvHeads*maxContext*dim), make([]float32, kvHeads*maxContext*dim)
	for i := range kh {
		kh[i] = nn.RoundHalf((rng.Float32()*2 - 1))
		vh[i] = nn.RoundHalf((rng.Float32()*2 - 1))
	}
	packHalves(kc.Bytes(), kh)
	packHalves(vc.Bytes(), vh)
	copy(posB.Bytes(), asBytesU32(func() []uint32 {
		v := make([]uint32, width)
		for c, p := range lastPos {
			v[c] = uint32(p)
		}
		return v
	}()))
	out := buf(cols * heads * dim * 4)
	part := buf(cols * heads * qAttnSplits * dim * 4)
	stats := buf(cols * heads * qAttnSplits * 2 * 4)
	sparseP := pipe(qwenAttnSparseSPIRV, 8, unsafe.Sizeof(attnSparsePush{}))
	splitP := pipe(qwenAttnSparseSplitSPIRV, 9, unsafe.Sizeof(attnSparsePush{}))
	mergeP := pipe(qwenAttnMergeSPIRV, 4, unsafe.Sizeof(attnMergePush{}))
	setA := set(sparseP, qOut, kc, vc, qIn, out, posB, slotB, mask)
	setS := set(splitP, qOut, kc, vc, qIn, part, posB, slotB, stats, mask)
	setM := set(mergeP, part, stats, qIn, out)

	want := make([]float32, cols*heads*dim)
	for c, p := range lastPos {
		n := (p + 1) / 4
		seen := func(i int) bool {
			pool := i / 4
			return n <= indexTopK || pool >= n || maskW[c*maskWords+pool/32]>>(pool%32)&1 == 1
		}
		for h := 0; h < heads; h++ {
			kv := h / (heads / kvHeads)
			q := qOut.Floats()[(c*heads+h)*dim : (c*heads+h+1)*dim]
			var w []float64
			var at []int
			peak := math.Inf(-1)
			for i := 0; i <= p; i++ {
				if !seen(i) {
					continue
				}
				k := kh[(kv*maxContext+i)*dim : (kv*maxContext+i+1)*dim]
				s := float64(nn.DotF32(q, k)) / 16
				w = append(w, s)
				at = append(at, i)
				peak = max(peak, s)
			}
			var z float64
			for j := range w {
				w[j] = math.Exp(w[j] - peak)
				z += w[j]
			}
			for e := 0; e < dim; e++ {
				var acc float64
				for j, i := range at {
					acc += w[j] * float64(vh[(kv*maxContext+i)*dim+e])
				}
				g := float64(qIn.Floats()[c*heads*512+h*512+dim+e])
				want[(c*heads+h)*dim+e] = float32(acc / z / (1 + math.Exp(-g)))
			}
		}
	}
	gqa := attnGQAPush{MaxContext: maxContext, HeadsPerKV: heads / kvHeads, Heads: heads,
		Scale: 1.0 / 16, Columns: uint32(cols), First: 0, Splits: qAttnSplits}
	push := attnSparsePush{gqa, maskWords}
	for _, split := range []bool{false, true} {
		clear(out.Bytes())
		prog, err := d.Compile(func(r *Recorder) {
			if !split {
				r.DispatchColumns(setA, heads, uint32((cols+qAttnTile-1)/qAttnTile), unsafe.Pointer(&push))
				return
			}
			tiles := (cols + qAttnSplitTile - 1) / qAttnSplitTile
			r.DispatchColumns(setS, heads, uint32(tiles*qAttnSplits), unsafe.Pointer(&push))
			r.Barrier()
			m := attnMergePush{Heads: heads, Splits: qAttnSplits}
			r.DispatchColumns(setM, heads, uint32(cols), unsafe.Pointer(&m))
		})
		if err != nil {
			t.Fatal(err)
		}
		if err := prog.Run(); err != nil {
			t.Fatal(err)
		}
		prog.Close()
		bad := 0.0
		for i, v := range out.Floats()[:len(want)] {
			bad = max(bad, math.Abs(float64(v-want[i])))
		}
		t.Logf("split %v: worst difference %.2g", split, bad)
		if bad > 1e-6 {
			t.Fatalf("split %v: attention off by %.3g", split, bad)
		}
	}
}

func asBytesU32(v []uint32) []byte {
	return unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(v))), len(v)*4)
}

func asU32(b []byte) []uint32 {
	return unsafe.Slice((*uint32)(unsafe.Pointer(unsafe.SliceData(b))), len(b)/4)
}

func packHalves(dst []byte, v []float32) {
	h := unsafe.Slice((*uint16)(unsafe.Pointer(unsafe.SliceData(dst))), len(dst)/2)
	for i, x := range v {
		h[i] = nn.Narrow(x)
	}
}
