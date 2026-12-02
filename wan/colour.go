package wan

// Holding a video's colour to its first frame. Wan drifts: over a clip the
// brightness, the contrast and the cast wander a little, and a clip that goes
// on from another starts from where the last one wandered to and wanders
// further. A frame's levels are measured in YCbCr (the luminance and the two
// colour differences), as a mean and a spread each, and pulled a part of the
// way towards those of a reference frame: Reinhard's colour transfer, in part,
// a frame at a time. All the way would lock the light, and a lamp going out
// would not; part of the way keeps what the video does and takes most of the
// drift away. Taken over a whole frame the measures barely move from one frame
// to the next, so the pull does not flicker.

import "math"

// levels are a frame's mean and spread of Y, Cb and Cr.
type levels struct{ mean, dev [3]float64 }

func toYCC(r, g, b float32) (float32, float32, float32) {
	y := 0.299*r + 0.587*g + 0.114*b
	return y, 0.564 * (b - y), 0.713 * (r - y)
}

func fromYCC(y, cb, cr float32) (float32, float32, float32) {
	r := y + cr/0.713
	b := y + cb/0.564
	g := (y - 0.299*r - 0.114*b) / 0.587
	return r, g, b
}

// measure is a frame's levels, RGB three floats a pixel.
func measure(rgb []float32) levels {
	var s, q [3]float64
	n := len(rgb) / 3
	for i := 0; i < n; i++ {
		y, cb, cr := toYCC(rgb[3*i], rgb[3*i+1], rgb[3*i+2])
		for c, v := range [3]float32{y, cb, cr} {
			s[c] += float64(v)
			q[c] += float64(v) * float64(v)
		}
	}
	var l levels
	for c := range s {
		l.mean[c] = s[c] / float64(n)
		l.dev[c] = math.Sqrt(math.Max(q[c]/float64(n)-l.mean[c]*l.mean[c], 1e-10))
	}
	return l
}

// holdColour pulls a frame's levels towards ref's by strength, from 0 (as it
// is) to 1 (ref's), in place.
func holdColour(rgb []float32, ref levels, strength float32) {
	if strength <= 0 {
		return
	}
	a := math.Min(float64(strength), 1)
	got := measure(rgb)
	var k, m0, m1 [3]float32
	for c := range k {
		// The spread moves geometrically, the mean linearly; a spread is
		// not made more than half again or less than two thirds.
		ratio := math.Max(math.Min(ref.dev[c]/got.dev[c], 1.5), 0.67)
		k[c] = float32(math.Pow(ratio, a))
		m0[c] = float32(got.mean[c])
		m1[c] = float32(got.mean[c] + a*(ref.mean[c]-got.mean[c]))
	}
	n := len(rgb) / 3
	for i := 0; i < n; i++ {
		y, cb, cr := toYCC(rgb[3*i], rgb[3*i+1], rgb[3*i+2])
		y = (y-m0[0])*k[0] + m1[0]
		cb = (cb-m0[1])*k[1] + m1[1]
		cr = (cr-m0[2])*k[2] + m1[2]
		r, g, b := fromYCC(y, cb, cr)
		rgb[3*i] = min(max(r, 0), 1)
		rgb[3*i+1] = min(max(g, 0), 1)
		rgb[3*i+2] = min(max(b, 0), 1)
	}
}

// curves are a tone curve a channel, histBins points from 0 to 1: what
// histogram matching makes of one set of frames to look like another.
type curves [3][]float32

const histBins = 1024

// matchCurves is the tone curve a channel that gives got's histogram the
// shape of want's: each level goes where its rank among got's levels sits
// among want's. Brightness, contrast, the shadows and the highlights, and
// with three channels the saturation, all come with it.
func matchCurves(got, want [][]float32) curves {
	hist := func(fs [][]float32) [3][]float64 {
		var h [3][]float64
		for c := range h {
			h[c] = make([]float64, histBins)
		}
		for _, f := range fs {
			for j, v := range f {
				b := int(v * (histBins - 1))
				b = min(max(b, 0), histBins-1)
				h[j%3][b]++
			}
		}
		for c := range h { // to a cumulative distribution, 0 to 1
			total := 0.0
			for _, n := range h[c] {
				total += n
			}
			acc := 0.0
			for b := range h[c] {
				acc += h[c][b]
				h[c][b] = acc / total
			}
		}
		return h
	}
	hg, hw := hist(got), hist(want)
	var cv curves
	for c := 0; c < 3; c++ {
		cv[c] = make([]float32, histBins)
		k := 0
		for b := 0; b < histBins; b++ {
			for k < histBins-1 && hw[c][k] < hg[c][b] {
				k++
			}
			cv[c][b] = float32(k) / (histBins - 1)
		}
		// A curve from counts steps; three bins either side smooth it.
		sm := make([]float32, histBins)
		for b := range sm {
			var s float32
			n := 0
			for d := -3; d <= 3; d++ {
				if j := b + d; j >= 0 && j < histBins {
					s += cv[c][j]
					n++
				}
			}
			sm[b] = s / float32(n)
		}
		cv[c] = sm
	}
	return cv
}

// apply puts the curves on a frame in place, by weight from 0 (not at all)
// to 1, interpolating between the curve's points.
func (cv curves) apply(rgb []float32, weight float32) {
	if weight <= 0 || cv[0] == nil {
		return
	}
	for j, v := range rgb {
		x := min(max(v, 0), 1) * (histBins - 1)
		i := min(int(x), histBins-2)
		f := x - float32(i)
		c := cv[j%3]
		m := c[i]*(1-f) + c[i+1]*f
		rgb[j] = v + weight*(m-v)
	}
}
