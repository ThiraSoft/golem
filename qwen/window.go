package qwen

// The attention of a block that sees a window, on the processor.
//
// It is the same arithmetic as the second half of Attention in another order.
// There a head of a position walks the cache one position at a time, through
// entries that are a row of heads apart, which is what a text's short context
// asks for. A speech encoder is the other case: four positions or thirty-two
// at a time, always over seven hundred and fifty, thirty-two heads of them. So
// here a head's keys lie end to end, and four positions read them in one walk.
//
// The entries stay float32. Rounding them through fp16 is how llama.cpp
// stores a cache, and the models that have a window here were not recorded
// against llama.cpp.

import (
	"math"

	"github.com/ThiraSoft/golem/nn"
)

func newWindowCache(kvHeads, headDim, capacity int) *LayerCache {
	n := capacity * kvHeads * headDim
	return &LayerCache{
		KVHeads: kvHeads, HeadDim: headDim, Capacity: capacity,
		windowK: make([]float32, n), windowV: make([]float32, n),
	}
}

func (c *LayerCache) storeWindow(pos, head int, k, v []float32) {
	o := (head*c.Capacity + pos%c.Capacity) * c.HeadDim
	copy(c.windowK[o:o+c.HeadDim], k)
	copy(c.windowV[o:o+c.HeadDim], v)
}

// attendWindow fills set with the heads' mixes, given the queries. The places
// of a pass are cut into runs of one conversation's consecutive positions,
// four at the most.
func attendWindow(bc BlockConfig, at []Place, s *Scratch, q [][]float32, set *nn.Batch) {
	type run struct{ from, n int }
	var runs []run
	for t := range at {
		if k := len(runs) - 1; k >= 0 && runs[k].n < 4 &&
			at[t].Cache == at[t-1].Cache && at[t].Pos == at[t-1].Pos+1 {
			runs[k].n++
			continue
		}
		runs = append(runs, run{t, 1})
	}

	hd, perKV := bc.HeadDim, bc.Heads/bc.KVHeads
	scale := float32(1 / math.Sqrt(float64(hd)))
	// A head's room: four queries, four mixes, and a row of scores for each.
	stride := bc.Window + 4
	room := 4 * (2*hd + stride)
	for len(s.window) < bc.Heads {
		s.window = append(s.window, nil)
	}
	nn.InParallel(bc.Heads, 2*len(at)*bc.Heads*min(deepest(at)+1, bc.Window)*hd, func(start, end int) {
		for h := start; h < end; h++ {
			if len(s.window[h]) < room {
				s.window[h] = make([]float32, room)
			}
			buf := s.window[h]
			queries, mixes, scores := buf[:4*hd], buf[4*hd:8*hd], buf[8*hd:room]
			for _, r := range runs {
				lc := at[r.from].Cache.Layers[bc.Index]
				for i := 0; i < r.n; i++ {
					copy(queries[i*hd:(i+1)*hd], q[r.from+i][h*hd:(h+1)*hd])
				}
				// What the run sees between them, and where the ring cuts it.
				lo, _ := at[r.from].Cache.Visible(bc, at[r.from].Pos)
				hi := at[r.from+r.n-1].Pos
				n := hi - lo + 1
				base := h / perKV * lc.Capacity * hd
				first := lo % lc.Capacity
				cut := min(n, lc.Capacity-first)
				spans := [2]struct{ slot, at, n int }{{first, 0, cut}, {0, cut, n - cut}}

				for _, span := range spans {
					if span.n == 0 {
						continue
					}
					k := lc.windowK[base+span.slot*hd:]
					if r.n == 4 && nn.Scores4(queries, k, hd, span.n, scores[span.at:], stride) {
						continue
					}
					for i := 0; i < r.n; i++ {
						nn.Scores(queries[i*hd:(i+1)*hd], k, hd, span.n, scores[i*stride+span.at:])
					}
				}
				for i := 0; i < r.n; i++ {
					// A position does not see those after it in the run, nor
					// those that have just left its window.
					from, to := at[r.from+i].Cache.Visible(bc, at[r.from+i].Pos)
					row := scores[i*stride : i*stride+n]
					seen := row[from-lo : to-lo+1]
					for j := range seen {
						seen[j] *= scale
					}
					nn.SoftmaxGGML(seen)
					clear(row[:from-lo])
					clear(row[to-lo+1:])
				}
				clear(mixes)
				for _, span := range spans {
					if span.n == 0 {
						continue
					}
					v := lc.windowV[base+span.slot*hd:]
					if r.n == 4 && nn.Mix4(mixes, hd, v, scores[span.at:], stride, hd, span.n) {
						continue
					}
					for i := 0; i < r.n; i++ {
						nn.Mix(mixes[i*hd:(i+1)*hd], v, scores[i*stride+span.at:], hd, span.n)
					}
				}
				for i := 0; i < r.n; i++ {
					copy(set.F[r.from+i][h*hd:(h+1)*hd], mixes[i*hd:(i+1)*hd])
					set.QuantizeColumnRange(r.from+i, h*hd, (h+1)*hd)
				}
			}
		}
	})
}
