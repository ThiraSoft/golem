package krea2

// Lab: steps left out in the middle of the schedule. The first two steps are
// drawn, the clean latent at the step after the gap is guessed from their
// two estimates, noised to that step's sigma as a start from a picture is,
// and the last steps are drawn from there. Not the reference path: only a
// request with Skip set takes it.

import "fmt"

// Skip guesses for Request.Skip.
const (
	SkipNone   = ""
	SkipHold   = "hold"   // the second estimate as it is
	SkipExtrap = "extrap" // the two estimates extended in a straight line in sigma
)

// sampleSkip draws steps 0 and 1, guesses the estimate of step from-1, and
// draws from step from to the end: from-2 calls of the DiT fewer.
func (p *Pipeline) sampleSkip(pos []float32, posLen int, r Request, h, w, from int, progress Progress) ([]float32, error) {
	if from < 3 || from >= r.Steps {
		return nil, fmt.Errorf("krea2: skip to step %d of %d", from, r.Steps)
	}
	if err := p.dit.SetText(0, pos, posLen); err != nil {
		return nil, err
	}
	var est [][]float32
	d := func(step int, x []float32, sigma float32) ([]float32, error) {
		v, err := p.dit.Step(0, x, h, w, sigma)
		if err != nil {
			return nil, err
		}
		for i := range v {
			v[i] = x[i] - sigma*v[i]
		}
		est = append(est, v)
		return v, nil
	}
	sigmas := Sigmas(r.Steps)
	if _, err := SampleERSDE(d, TorchCPURandn(r.Seed, 16*h*w), sigmas[:3], NewCUDARandn(r.Seed), nil); err != nil {
		return nil, err
	}
	s0, s1 := sigmas[0], sigmas[1]
	if s0 >= 1 {
		s0 = firstSigma()
	}
	guess := est[1]
	if r.Skip == SkipExtrap {
		// The estimate at sigma from-1, on the line through the two.
		k := (s1 - sigmas[from-1]) / (s0 - s1)
		guess = make([]float32, len(est[1]))
		for i := range guess {
			guess[i] = est[1][i] + (est[1][i]-est[0][i])*k
		}
	}
	x := TorchCPURandn(r.Seed+1, 16*h*w)
	NoiseScaling(x, guess, sigmas[from])
	return SampleERSDE(d, x, sigmas[from:], NewCUDARandn(r.Seed+1), progress)
}
