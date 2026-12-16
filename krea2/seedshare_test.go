package krea2

import (
	"math"
	"testing"

	"github.com/ThiraSoft/golem/internal/heavy"
)

// How much the DiT's first estimate of the clean latent (step 0, from pure
// noise) and the estimate after a few steps differ between seeds for one
// prompt: if the first is nearly the same for every seed, it could be kept
// from one picture to the next.
func TestFirstStepAcrossSeeds(t *testing.T) {
	heavy.Skip(t, "draws with the twelve-gigabyte DiT")
	needFile(t, DiTPath())
	p, err := Open(Options{Keep: true})
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	prompts := []string{
		"A red sailboat on a calm alpine lake at sunrise, pine forests and snowy peaks reflected in the water",
		"Close-up portrait of a middle-aged woman with freckles and grey-streaked hair, soft window light, detailed skin",
	}
	const h, w, steps = 128, 128, 8
	p.dit, err = OpenDiT(p.d, p.o.DiT)
	if err != nil {
		t.Fatal(err)
	}
	for _, prompt := range prompts {
		pos, n, err := p.enc.Encode(Tokenize(p.vocab, prompt))
		if err != nil {
			t.Fatal(err)
		}
		if err := p.dit.SetText(0, pos, n); err != nil {
			t.Fatal(err)
		}
		// per seed, the denoised estimate at each step
		var est [][][]float32
		for seed := uint64(2024); seed < 2028; seed++ {
			var mine [][]float32
			d := func(step int, x []float32, sigma float32) ([]float32, error) {
				v, err := p.dit.Step(0, x, h, w, sigma)
				if err != nil {
					return nil, err
				}
				for i := range v {
					v[i] = x[i] - sigma*v[i]
				}
				mine = append(mine, append([]float32(nil), v...))
				return v, nil
			}
			if _, err := SampleERSDE(d, TorchCPURandn(seed, 16*h*w), Sigmas(steps), NewCUDARandn(seed), nil); err != nil {
				t.Fatal(err)
			}
			est = append(est, mine)
		}
		for step := 0; step < steps; step++ {
			// relative distance between seeds, mean over pairs, and the
			// share of each estimate's energy outside the seeds' mean
			var rel float64
			pairs := 0
			for a := 0; a < len(est); a++ {
				for b := a + 1; b < len(est); b++ {
					rel += relDist(est[a][step], est[b][step])
					pairs++
				}
			}
			t.Logf("%.20s… step %d: distance between seeds %.3f (0 = identical, ~1.41 = unrelated)", prompt, step, rel/float64(pairs))
		}
	}
}

// relDist is |a-b| / sqrt((|a|²+|b|²)/2), each centred per channel... kept
// simple: on the whole vectors after removing their means.
func relDist(a, b []float32) float64 {
	var ma, mb float64
	for i := range a {
		ma += float64(a[i])
		mb += float64(b[i])
	}
	ma /= float64(len(a))
	mb /= float64(len(b))
	var d, na, nb float64
	for i := range a {
		x, y := float64(a[i])-ma, float64(b[i])-mb
		d += (x - y) * (x - y)
		na += x * x
		nb += y * y
	}
	return math.Sqrt(d) / math.Sqrt((na+nb)/2)
}
