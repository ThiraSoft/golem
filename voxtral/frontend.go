package voxtral

// From samples to the encoder's input: a log-mel spectrogram and two causal
// convolutions, each keeping what the next stretch of sound will need of this
// one. The cut a caller's chunks make in the sound is nowhere in the result.

import (
	"math"

	"github.com/ThiraSoft/golem/nn"
)

// A spectrogram is one stream's. Its frames are centred every ten
// milliseconds, so the first half of the first one is before the sound: the
// model's own left padding is silence, and silence is what is there.
type spectrogram struct {
	w       *weights
	mels    int
	pending []float32 // the samples the next frame begins with
	cos     [][]float32
	sin     [][]float32
	frame   []float32
	power   []float32
	bins    [][2]int // the bins each filter is not zero over
}

func newSpectrogram(w *weights, mels int) *spectrogram {
	const bins = window/2 + 1
	s := &spectrogram{
		w: w, mels: mels,
		pending: make([]float32, window/2),
		frame:   make([]float32, window),
		power:   make([]float32, bins),
	}
	// Four hundred points is not a power of two, and a hundred frames a second
	// of the transform written out is under one per cent of a core.
	for k := 0; k < bins; k++ {
		c, d := make([]float32, window), make([]float32, window)
		for n := range c {
			angle := 2 * math.Pi * float64(k*n%window) / window
			c[n] = float32(math.Cos(angle))
			d[n] = float32(math.Sin(angle))
		}
		s.cos, s.sin = append(s.cos, c), append(s.sin, d)
	}
	for m := 0; m < mels; m++ {
		row := w.filters[m*bins : (m+1)*bins]
		from, to := 0, 0
		for k, v := range row {
			if v != 0 {
				if to == 0 {
					from = k
				}
				to = k + 1
			}
		}
		s.bins = append(s.bins, [2]int{from, to})
	}
	return s
}

func (s *spectrogram) push(samples []float32) { s.pending = append(s.pending, samples...) }

// ready is how many frames the samples received are enough for.
func (s *spectrogram) ready() int {
	if len(s.pending) < window {
		return 0
	}
	return (len(s.pending)-window)/hop + 1
}

// take computes n frames, one mel after another as the convolutions read
// them, and forgets the samples no later frame needs.
func (s *spectrogram) take(n int) []float32 {
	const bins = window/2 + 1
	out := make([]float32, s.mels*n)
	for t := 0; t < n; t++ {
		for i, v := range s.pending[t*hop : t*hop+window] {
			s.frame[i] = v * s.w.window[i]
		}
		for k := range s.power {
			re, im := nn.DotF32(s.frame, s.cos[k]), nn.DotF32(s.frame, s.sin[k])
			s.power[k] = re*re + im*im
		}
		for m, b := range s.bins {
			e := nn.DotF32(s.power[b[0]:b[1]], s.w.filters[m*bins+b[0]:m*bins+b[1]])
			// The model was trained with a fixed ceiling of 1.5 in place of the
			// loudest value of the clip, which a stream does not know.
			level := math.Max(math.Log10(math.Max(float64(e), 1e-10)), 1.5-8)
			out[m*n+t] = float32((level + 4) / 4)
		}
	}
	s.pending = append(s.pending[:0], s.pending[n*hop:]...)
	return out
}

// A stem is one stream's convolutions.
type stem struct {
	w      *weights
	s0, s1 *nn.ConvState
}

func newStem(w *weights) *stem {
	return &stem{w: w, s0: w.conv0.NewState(), s1: w.conv1.NewState()}
}

// apply turns an even number of frames into half as many rows.
func (s *stem) apply(mel []float32, frames int) [][]float32 {
	x, n := s.w.conv0.Apply(mel, frames, s.s0)
	gelu(x)
	y, n := s.w.conv1.Apply(x, n, s.s1)
	gelu(y)
	dim := s.w.conv1.Outputs
	rows := make([][]float32, n)
	for t := range rows {
		rows[t] = make([]float32, dim)
		for c := range rows[t] {
			rows[t][c] = y[c*n+t]
		}
	}
	return rows
}

func gelu(x []float32) {
	const block = 256
	nn.InParallel((len(x)+block-1)/block, len(x)*16, func(from, to int) {
		nn.GELUErf(x[from*block : min(to*block, len(x))])
	})
}
