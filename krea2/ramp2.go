package krea2

// Lab: the ramp without restarts. One er_sde over the whole schedule; when
// the size grows before a step, the latent, the last estimate and the last
// difference are scaled up, and the latent is given back the noise that
// scaling took away, so that it is at its sigma again. RampKeep carries both;
// RampHist only the solver's history, the latent being noised again from the
// last estimate as sampleRamp does.
//
// The ramp keeps its history: in a blind test on ten pictures (5 prompts, 2
// seeds), the ramp with it was found to have the better small details eight
// times out of ten, for 70 ms more a picture.

import (
	"fmt"
	"math"
)

// Ramp ways, for Request.RampWay.
const (
	RampDefault = ""        // RampHist for SpeedRamp, RampRestart for a Ramp set by hand
	RampRestart = "restart" // sampleRamp: a new er_sde at each size
	RampHist    = "hist"    // the solver's history kept, the latent noised again
	RampKeep    = "keep"    // the history and the latent kept
	RampHist1   = "hist1"   // RampHist, its third order left out where the last two steps changed size
)

// upscaleVariance is, for each position of a bilinear resize from (h, w) to
// (nh, nw), the variance left of unit white noise: the sum of the squared
// weights.
func upscaleVariance(h, w, nh, nw int) []float32 {
	axis := func(n, nn int) []float64 {
		out := make([]float64, nn)
		s := float64(n) / float64(nn)
		for i := range out {
			f := max(0, (float64(i)+0.5)*s-0.5)
			i0 := min(int(f), n-1)
			i1 := min(i0+1, n-1)
			a := f - float64(i0)
			if i0 == i1 {
				out[i] = 1
			} else {
				out[i] = (1-a)*(1-a) + a*a
			}
		}
		return out
	}
	vy, vx := axis(h, nh), axis(w, nw)
	out := make([]float32, nh*nw)
	for y := range vy {
		for x := range vx {
			out[y*nw+x] = float32(vy[y] * vx[x])
		}
	}
	return out
}

// sampleERSDEResize is SampleERSDE with a latent size per step.
func sampleERSDEResize(d func(step int, x []float32, sigma float32, h, w int) ([]float32, error), x []float32, sigmas []float32, sizes [][2]int, way string, seed uint64, progress Progress) ([]float32, error) {
	sigmas = append([]float32(nil), sigmas...)
	if sigmas[0] >= 1 {
		sigmas[0] = firstSigma()
	}
	lambdas := make([]float32, len(sigmas))
	for i, s := range sigmas {
		lambdas[i] = float32(math.Exp(-float64(logitNeg(s))))
	}
	noise := NewCUDARandn(seed)
	extra := NewCUDARandn(seed + 1)
	fresh := uint64(0)
	const points = 200
	x = append([]float32(nil), x...)
	var oldDenoised, oldD []float32
	steps := len(sigmas) - 1
	ch, cw := sizes[0][0], sizes[0][1]
	for i := 0; i < steps; i++ {
		if nh, nw := sizes[i][0], sizes[i][1]; nh != ch || nw != cw {
			s := sigmas[i]
			switch way {
			case RampKeep:
				v := upscaleVariance(ch, cw, nh, nw)
				x = Upscale(x, ch, cw, nh, nw)
				n := extra.Next(len(x))
				plane := nh * nw
				for k := range x {
					x[k] += s * float32(math.Sqrt(float64(1-v[k%plane]))) * n[k]
				}
			case RampHist, RampHist1:
				fresh++
				nx := TorchCPURandn(seed+fresh*7919, 16*nh*nw)
				NoiseScaling(nx, Upscale(oldDenoised, ch, cw, nh, nw), s)
				x = nx
			default:
				return nil, fmt.Errorf("krea2: ramp way %q", way)
			}
			if oldDenoised != nil {
				oldDenoised = Upscale(oldDenoised, ch, cw, nh, nw)
			}
			if oldD != nil {
				oldD = Upscale(oldD, ch, cw, nh, nw)
			}
			ch, cw = nh, nw
		}
		denoised, err := d(i, x, sigmas[i], ch, cw)
		if err != nil {
			return nil, err
		}
		stage := min(3, i+1)
		if way == RampHist1 && i >= 1 && (sizes[i] != sizes[i-1] || i >= 2 && sizes[i-1] != sizes[i-2]) {
			// The third order extends the change between two estimates of
			// which one at least was scaled up: one step back only.
			stage = min(stage, 2)
		}
		if sigmas[i+1] == 0 {
			x = denoised
		} else {
			ls, lt := lambdas[i], lambdas[i+1]
			alphaS := sigmas[i] / ls
			alphaT := sigmas[i+1] / lt
			rAlpha := alphaT / alphaS
			r := noiseScaler(lt) / noiseScaler(ls)
			for k := range x {
				x[k] = rAlpha*r*x[k] + alphaT*(1-r)*denoised[k]
			}
			var dnow []float32
			if stage >= 2 {
				dt := lt - ls
				step := -dt / points
				var s, su float32
				for p := 0; p < points; p++ {
					pos := lt + float32(p)*step
					scaled := noiseScaler(pos)
					s += 1 / scaled
					su += (pos - ls) / scaled
				}
				s *= step
				su *= step
				dnow = make([]float32, len(x))
				div := ls - lambdas[i-1]
				c2 := alphaT * (dt + s*noiseScaler(lt))
				for k := range x {
					dnow[k] = (denoised[k] - oldDenoised[k]) / div
					x[k] += c2 * dnow[k]
				}
				if stage >= 3 {
					div3 := (ls - lambdas[i-2]) / 2
					c3 := alphaT * (dt*dt/2 + su*noiseScaler(lt))
					for k := range x {
						x[k] += c3 * (dnow[k] - oldD[k]) / div3
					}
				}
				oldD = dnow
			}
			amp := lt*lt - ls*ls*r*r
			scale := float32(0)
			if amp > 0 {
				scale = alphaT * float32(math.Sqrt(float64(amp)))
			}
			n := noise.Next(len(x))
			for k := range x {
				x[k] += n[k] * scale
			}
		}
		oldDenoised = denoised
		if progress != nil {
			progress(i+1, steps)
		}
	}
	return x, nil
}
