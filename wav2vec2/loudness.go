package wav2vec2

import "math"

// biquad is one second-order section, coefficients already divided by a0.
type biquad struct{ b0, b1, b2, a1, a2 float64 }

// apply filters x in direct form II transposed, the way scipy's lfilter does.
func (q biquad) apply(x []float64) []float64 {
	out := make([]float64, len(x))
	var z1, z2 float64
	for i, v := range x {
		y := q.b0*v + z1
		z1 = q.b1*v - q.a1*y + z2
		z2 = q.b2*v - q.a2*y
		out[i] = y
	}
	return out
}

// kWeighting returns the two stages of the K-weighting filter as pyloudnorm
// designs them (RBJ cookbook): a high shelf of 4 dB at 1500 Hz, then a high
// pass at 38 Hz.
func kWeighting(rate float64) [2]biquad {
	// High shelf: G = 4 dB, Q = 1/sqrt(2), fc = 1500 Hz.
	A := math.Pow(10, 4.0/40)
	w0 := 2 * math.Pi * (1500 / rate)
	alpha := math.Sin(w0) / (2 / math.Sqrt2)
	cos := math.Cos(w0)
	sq := 2 * math.Sqrt(A) * alpha
	a0 := (A + 1) - (A-1)*cos + sq
	shelf := biquad{
		b0: A * ((A + 1) + (A-1)*cos + sq) / a0,
		b1: -2 * A * ((A - 1) + (A+1)*cos) / a0,
		b2: A * ((A + 1) + (A-1)*cos - sq) / a0,
		a1: 2 * ((A - 1) - (A+1)*cos) / a0,
		a2: ((A + 1) - (A-1)*cos - sq) / a0,
	}

	// High pass: Q = 0.5, fc = 38 Hz.
	w0 = 2 * math.Pi * (38 / rate)
	alpha = math.Sin(w0) / (2 * 0.5)
	cos = math.Cos(w0)
	a0 = 1 + alpha
	pass := biquad{
		b0: (1 + cos) / 2 / a0,
		b1: -(1 + cos) / a0,
		b2: (1 + cos) / 2 / a0,
		a1: -2 * cos / a0,
		a2: (1 - alpha) / a0,
	}
	return [2]biquad{shelf, pass}
}

// integratedLoudness measures a mono signal the way pyloudnorm's
// Meter.integrated_loudness does (ITU-R BS.1770-4: K-weighting, 400 ms
// blocks with 75 % overlap, absolute gate at -70 LUFS, relative gate 10 LU
// below). It returns NaN when the signal is shorter than one block.
func integratedLoudness(pcm []float32, rate int) float64 {
	const (
		blockSize = 0.400
		overlap   = 0.75
	)
	if float64(len(pcm)) < blockSize*float64(rate) {
		return math.NaN()
	}
	x := make([]float64, len(pcm))
	for i, v := range pcm {
		x[i] = float64(v)
	}
	for _, q := range kWeighting(float64(rate)) {
		x = q.apply(x)
	}

	step := 1 - overlap
	T := float64(len(pcm)) / float64(rate)
	numBlocks := int(math.RoundToEven((T-blockSize)/(blockSize*step))) + 1
	loud := make([]float64, numBlocks)
	z := make([]float64, numBlocks)
	for j := 0; j < numBlocks; j++ {
		lo := int(blockSize * (float64(j) * step) * float64(rate))
		hi := int(blockSize * (float64(j)*step + 1) * float64(rate))
		var s float64
		for _, v := range x[lo:min(hi, len(x))] {
			s += v * v
		}
		z[j] = s / (blockSize * float64(rate))
		loud[j] = -0.691 + 10*math.Log10(z[j])
	}

	gated := func(keep func(l float64) bool) float64 {
		var sum float64
		var n int
		for j, l := range loud {
			if keep(l) {
				sum += z[j]
				n++
			}
		}
		return sum / float64(n) // NaN when no block passes
	}
	const absolute = -70.0
	avg := gated(func(l float64) bool { return l >= absolute })
	relative := -0.691 + 10*math.Log10(avg) - 10
	avg = gated(func(l float64) bool { return l > relative && l > absolute })
	if math.IsNaN(avg) {
		avg = 0
	}
	return -0.691 + 10*math.Log10(avg)
}

// NormalizeLoudness scales pcm to the given integrated loudness in LUFS, as
// pyloudnorm's Meter(rate).integrated_loudness followed by normalize.loudness
// do. A signal too short or too quiet to measure comes back unchanged, the
// way the wrapper leaves it.
func NormalizeLoudness(pcm []float32, rate int, lufs float64) []float32 {
	loudness := integratedLoudness(pcm, rate)
	if math.IsNaN(loudness) || math.Abs(loudness) > 100 {
		return pcm
	}
	gain := math.Pow(10, (lufs-loudness)/20)
	out := make([]float32, len(pcm))
	for i, v := range pcm {
		out[i] = float32(gain * float64(v))
	}
	return out
}
