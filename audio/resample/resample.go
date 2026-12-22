// Package resample makes a signal mono and puts it at the rate a model wants.
//
// The kernel is a windowed sinc — a Blackman window over sixteen zero
// crossings a side — which is what every reference implementation of this
// resampling uses and is not expensive at these lengths: a second of audio is
// sixteen thousand outputs of sixty-four taps, microseconds on one core.
package resample

import "math"

const taps = 16 // zero crossings each side of an output's centre

// Mono averages the channels of an interleaved signal.
func Mono(interleaved []float32, channels int) []float32 {
	if channels <= 1 {
		out := make([]float32, len(interleaved))
		copy(out, interleaved)
		return out
	}
	out := make([]float32, len(interleaved)/channels)
	for i := range out {
		var sum float32
		for c := 0; c < channels; c++ {
			sum += interleaved[i*channels+c]
		}
		out[i] = sum / float32(channels)
	}
	return out
}

// To resamples, and copies when the rates are equal.
//
// Going down in rate stretches the sinc — and the window with it — by the
// ratio of the rates. That stretch is the low-pass filter: without it every
// frequency above the new Nyquist folds back into the signal as a tone that
// was never played, and nothing about the result looks wrong until someone
// listens to it.
func To(samples []float32, from, to int) []float32 {
	out := make([]float32, 0)
	if from <= 0 || to <= 0 {
		return out
	}
	if from == to {
		out = make([]float32, len(samples))
		copy(out, samples)
		return out
	}
	if len(samples) == 0 {
		return out
	}

	return NewStream(from, to).push(samples, true)
}

// A Stream resamples a signal that arrives in pieces, and gives exactly what
// To would give for the whole of it: each output waits for the samples its
// kernel reaches past it, a millisecond of them or so, and End gives the last
// ones. Resampling each piece on its own would put a click at every join.
type Stream struct {
	ratio, cutoff, half float64
	same                bool

	samples []float32
	first   int // where samples[0] is in the signal
	next    int // the next output
}

// NewStream prepares a conversion between two rates, which must be positive.
func NewStream(from, to int) *Stream {
	ratio := float64(to) / float64(from)
	cutoff := math.Min(1, ratio) // in cycles per input sample
	return &Stream{ratio: ratio, cutoff: cutoff, half: float64(taps) / cutoff, same: from == to}
}

// Push takes the next samples and returns the outputs they complete.
func (s *Stream) Push(samples []float32) []float32 { return s.push(samples, false) }

// End returns the outputs that were waiting for more.
func (s *Stream) End() []float32 { return s.push(nil, true) }

func (s *Stream) push(samples []float32, last bool) []float32 {
	if s.same {
		return append([]float32(nil), samples...)
	}
	s.samples = append(s.samples, samples...)
	total := s.first + len(s.samples)
	var out []float32
	if last {
		out = make([]float32, 0, max(int(math.Round(float64(total)*s.ratio))-s.next, 0))
	}
	for ; ; s.next++ {
		centre := float64(s.next) / s.ratio
		hi := int(math.Floor(centre + s.half))
		if last {
			if s.next >= int(math.Round(float64(total)*s.ratio)) {
				return out
			}
			hi = min(hi, total-1)
		} else if hi >= total {
			break
		}
		lo := max(int(math.Ceil(centre-s.half)), 0)
		var sum, weight float64
		for j := lo; j <= hi; j++ {
			d := centre - float64(j)
			w := sinc(s.cutoff*d) * blackman(d/s.half)
			sum += float64(s.samples[j-s.first]) * w
			weight += w
		}
		v := float32(0)
		if weight != 0 {
			v = float32(sum / weight)
		}
		out = append(out, v)
	}
	// What no later output reaches back to.
	if keep := int(math.Ceil(float64(s.next)/s.ratio-s.half)) - s.first; keep > 0 {
		s.samples = append(s.samples[:0], s.samples[keep:]...)
		s.first += keep
	}
	return out
}

// sinc is the normalized cardinal sine, sin(pi x)/(pi x), which is 1 at zero.
func sinc(x float64) float64 {
	if x == 0 {
		return 1
	}
	px := math.Pi * x
	return math.Sin(px) / px
}

// blackman is the window over [-1, 1] that keeps the truncated sinc from
// ringing; outside that interval it is zero, which is what ends the sum.
func blackman(x float64) float64 {
	if x <= -1 || x >= 1 {
		return 0
	}
	t := math.Pi * (x + 1)
	return 0.42 - 0.5*math.Cos(t) + 0.08*math.Cos(2*t)
}
