package krea2

// The first steps at a smaller size. A step's time follows its tokens
// (326 ms at 512², 1.2 s at 1024²), and the first steps only place the large
// shapes, so they are drawn small; at each change of size the last estimate
// of the clean latent is scaled up and noised again to the step's sigma, as a
// start from a picture is. sampleRamp starts the solver's history over at
// each size; ramp2.go keeps it, which SpeedRamp does.
//
// Not the reference path: a request at the normal speed and without Ramp is
// drawn as before.

import (
	"fmt"
	"math"
)

// Speeds a request may ask for: the reference, or a ramp from half size to
// full.
const (
	SpeedNormal = ""
	SpeedRamp   = "ramp"
)

// RampFor is the scale of each of steps for a speed, nil for the normal one.
// The ramp keeps the last three eighths of the steps at full size and grows
// to it from half size, its first two steps at half: at 8 steps 0.5, 0.5,
// 0.625, 0.75, 0.875, 1, 1, 1. One step at least is at full size.
func RampFor(speed string, steps int) ([]float64, error) {
	switch speed {
	case SpeedNormal:
		return nil, nil
	case SpeedRamp:
	default:
		return nil, fmt.Errorf("krea2: speed %q: normal or ramp", speed)
	}
	m := steps - max(1, int(math.Round(float64(steps)*3/8)))
	out := make([]float64, steps)
	for i := range out {
		switch {
		case i >= m:
			out[i] = 1
		case m < 2:
			out[i] = 0.5
		default:
			out[i] = 0.5 + 0.5*float64(max(0, i-1))/float64(m-1)
		}
	}
	return out, nil
}

// rampSizes is the latent size of each step: Ramp[i] times the full size,
// rounded to an even number, at least 2.
func rampSizes(ramp []float64, h, w int) ([][2]int, error) {
	out := make([][2]int, len(ramp))
	for i, s := range ramp {
		if !(s > 0 && s <= 1) {
			return nil, fmt.Errorf("krea2: a ramp scale of %g, from 0 to 1", s)
		}
		rh := max(2, int(math.Round(float64(h)*s/2))*2)
		rw := max(2, int(math.Round(float64(w)*s/2))*2)
		out[i] = [2]int{rh, rw}
	}
	return out, nil
}

// Upscale is a bilinear resize (down as well: at half size it is the mean of
// each two by two) of a 16-channel latent, as torch's
// interpolate with align_corners=False.
func Upscale(x []float32, h, w, nh, nw int) []float32 {
	if h == nh && w == nw {
		return append([]float32(nil), x...)
	}
	c := len(x) / (h * w)
	out := make([]float32, c*nh*nw)
	sy, sx := float64(h)/float64(nh), float64(w)/float64(nw)
	for y := 0; y < nh; y++ {
		fy := max(0, (float64(y)+0.5)*sy-0.5)
		y0 := min(int(fy), h-1)
		y1 := min(y0+1, h-1)
		ay := float32(fy - float64(y0))
		for xx := 0; xx < nw; xx++ {
			fx := max(0, (float64(xx)+0.5)*sx-0.5)
			x0 := min(int(fx), w-1)
			x1 := min(x0+1, w-1)
			ax := float32(fx - float64(x0))
			for k := 0; k < c; k++ {
				p := x[k*h*w:]
				top := p[y0*w+x0]*(1-ax) + p[y0*w+x1]*ax
				bot := p[y1*w+x0]*(1-ax) + p[y1*w+x1]*ax
				out[k*nh*nw+y*nw+xx] = top*(1-ay) + bot*ay
			}
		}
	}
	return out
}

// sampleRamp is sample with a size per step. Each run of steps at one size
// is an er_sde of its own over its part of the schedule; between two runs
// the last denoised latent is resized and noised to the next sigma with
// noise of its own.
func (p *Pipeline) sampleRamp(pos []float32, posLen int, neg []float32, negLen int, cfg bool, r Request, h, w int, progress Progress) ([]float32, error) {
	if len(r.Ramp) != r.Steps {
		return nil, fmt.Errorf("krea2: a ramp of %d scales for %d steps", len(r.Ramp), r.Steps)
	}
	sizes, err := rampSizes(r.Ramp, h, w)
	if err != nil {
		return nil, err
	}
	if sizes[len(sizes)-1] != [2]int{h, w} {
		return nil, fmt.Errorf("krea2: a ramp that does not end at full size")
	}
	if err := p.dit.SetText(0, pos, posLen); err != nil {
		return nil, err
	}
	if cfg {
		if err := p.dit.SetText(1, neg, negLen); err != nil {
			return nil, err
		}
	}
	var ch, cw int
	var last []float32
	denoise := func(slot int, x []float32, sigma float32) ([]float32, error) {
		v, err := p.dit.Step(slot, x, ch, cw, sigma)
		if err != nil {
			return nil, err
		}
		for i := range v {
			v[i] = x[i] - sigma*v[i]
		}
		return v, nil
	}
	d := func(step int, x []float32, sigma float32) ([]float32, error) {
		c, err := denoise(0, x, sigma)
		if err == nil && cfg {
			var u []float32
			if u, err = denoise(1, x, sigma); err == nil {
				for i := range c {
					c[i] = u[i] + (c[i]-u[i])*r.CFG
				}
			}
		}
		last = c
		return c, err
	}
	sigmas := Sigmas(r.Steps)
	way := r.RampWay
	if way == RampDefault {
		way = RampRestart
		if r.Speed == SpeedRamp {
			way = RampHist
		}
	}
	if way != RampRestart {
		sized := func(step int, x []float32, sigma float32, nh, nw int) ([]float32, error) {
			ch, cw = nh, nw
			return d(step, x, sigma)
		}
		return sampleERSDEResize(sized, TorchCPURandn(r.Seed, 16*sizes[0][0]*sizes[0][1]), sigmas, sizes, way, r.Seed, progress)
	}
	var x []float32
	done := 0
	for a, run := 0, 0; a < r.Steps; run++ {
		b := a
		for b < r.Steps && sizes[b] == sizes[a] {
			b++
		}
		nh, nw := sizes[a][0], sizes[a][1]
		seed := r.Seed + uint64(run)
		if x == nil {
			x = TorchCPURandn(seed, 16*nh*nw)
		} else {
			x = TorchCPURandn(seed, 16*nh*nw)
			NoiseScaling(x, Upscale(last, ch, cw, nh, nw), sigmas[a])
		}
		ch, cw = nh, nw
		part := func(step, steps int) {
			if progress != nil {
				progress(done+step, r.Steps)
			}
		}
		if x, err = SampleERSDE(d, x, sigmas[a:b+1], NewCUDARandn(seed), part); err != nil {
			return nil, err
		}
		done += b - a
		a = b
	}
	return x, nil
}
