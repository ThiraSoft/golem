package nn

import "math"

// SelectExperts takes the largest few logits and turns them into weights that
// sum to one.
//
// By selection rather than by sorting: eight of a hundred and twenty-eight,
// once per block per token, and a sort would allocate. A tie goes to the lower
// index, so that two runs of the same model choose the same experts and a
// comparison against a recording means something.
func SelectExperts(logits []float32, ids []int32, weights []float32) {
	for k := 0; k < len(ids); k++ {
		best := int32(-1)
		for e := 0; e < len(logits); e++ {
			if taken(ids[:k], int32(e)) {
				continue
			}
			if best < 0 || logits[e] > logits[best] {
				best = int32(e)
			}
		}
		ids[k] = best
	}

	// The softmax is over the chosen few alone, renormalized. The largest is
	// subtracted first, as everywhere else, so that a large logit does not
	// become an infinity on its way through the exponential.
	top := logits[ids[0]]
	total := float32(0)
	for k, id := range ids {
		weights[k] = float32(math.Exp(float64(logits[id] - top)))
		total += weights[k]
	}
	for k := range weights {
		weights[k] /= total
	}
}

func taken(ids []int32, e int32) bool {
	for _, id := range ids {
		if id == e {
			return true
		}
	}
	return false
}
