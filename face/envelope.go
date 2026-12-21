package face

import (
	"math"
	"sort"
	"sync"
	"time"
)

// Envelope is how loud a sound is, one value per step, scaled to [0, 1].
type Envelope struct {
	Step   time.Duration
	Values []float32
}

// envelopeFloor is the share of the loud level under which the mouth stays
// shut: breath and the tail of a consonant should not open it.
const envelopeFloor = 0.08

// NewEnvelope measures the RMS of samples at rate over windows of step, then
// scales it so that the loud end of the sound (its 95th percentile) reaches
// one. Speech is then mouth-sized whatever the voice's gain.
func NewEnvelope(samples []float32, rate int, step time.Duration) Envelope {
	n := max(int(float64(rate)*step.Seconds()), 1)
	var values []float32
	for i := 0; i < len(samples); i += n {
		end := min(i+n, len(samples))
		var s float64
		for _, v := range samples[i:end] {
			s += float64(v) * float64(v)
		}
		values = append(values, float32(math.Sqrt(s/float64(end-i))))
	}
	e := Envelope{Step: step, Values: values}
	if len(values) == 0 {
		return e
	}
	sorted := append([]float32(nil), values...)
	sort.Slice(sorted, func(a, b int) bool { return sorted[a] < sorted[b] })
	loud := sorted[int(0.95*float64(len(sorted)-1))]
	for i, v := range values {
		if loud < 1e-4 {
			values[i] = 0
			continue
		}
		x := (v/loud - envelopeFloor) / (1 - envelopeFloor)
		values[i] = min(max(x, 0), 1)
	}
	return e
}

// At is the envelope at t from the start of the sound, zero outside it.
func (e Envelope) At(t time.Duration) float32 {
	if t < 0 || e.Step <= 0 {
		return 0
	}
	i := int(t / e.Step)
	if i >= len(e.Values) {
		return 0
	}
	return e.Values[i]
}

// Duration is how long the envelope covers.
func (e Envelope) Duration() time.Duration { return time.Duration(len(e.Values)) * e.Step }

// Over reports whether t is past the end of the sound.
func (e Envelope) Over(t time.Duration) bool { return t >= e.Duration() }

// initialLoud is where a Stream's loudness reference starts: the level of
// Pocket TTS speech at its louder end, so the first syllables of a sentence
// open the mouth about as much as the rest will.
const initialLoud = 0.25

// Stream is a sound still arriving, in pieces; the mouth follows its
// loudness, measured as it arrives against the loudest level so far.
type Stream struct {
	mu      sync.Mutex
	rate    int
	window  int // samples per loudness step
	step    time.Duration
	samples int
	tail    []float32 // the samples of the step not yet measured
	levels  []float32
	loud    float32
	done    bool
}

// NewStream starts an empty stream of samples at rate, measured every step.
func NewStream(rate int, step time.Duration) *Stream {
	return &Stream{
		rate: rate, step: step, window: max(int(float64(rate)*step.Seconds()), 1),
		loud: initialLoud,
	}
}

// Append adds samples.
func (s *Stream) Append(samples []float32) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.samples += len(samples)
	s.tail = append(s.tail, samples...)
	for len(s.tail) >= s.window {
		s.measure(s.tail[:s.window])
		s.tail = s.tail[s.window:]
	}
}

// Close marks the stream complete, measuring the last partial step.
func (s *Stream) Close() {
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.tail) > 0 {
		s.measure(s.tail)
		s.tail = nil
	}
	s.done = true
}

func (s *Stream) measure(w []float32) {
	var sum float64
	for _, v := range w {
		sum += float64(v) * float64(v)
	}
	level := float32(math.Sqrt(sum / float64(len(w))))
	s.levels = append(s.levels, level)
	s.loud = max(s.loud, level)
}

// Received is how much sound has arrived.
func (s *Stream) Received() time.Duration {
	s.mu.Lock()
	defer s.mu.Unlock()
	return time.Duration(s.samples) * time.Second / time.Duration(s.rate)
}

// Done reports whether the stream is complete.
func (s *Stream) Done() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.done
}

// At is the loudness at t from the start of the sound, in [0, 1].
func (s *Stream) At(t time.Duration) float32 {
	s.mu.Lock()
	defer s.mu.Unlock()
	if t < 0 {
		return 0
	}
	i := int(t / s.step)
	if i >= len(s.levels) {
		return 0
	}
	x := (s.levels[i]/s.loud - envelopeFloor) / (1 - envelopeFloor)
	return min(max(x, 0), 1)
}

// Over reports whether t is past the end of a stream that is complete. A
// stream still arriving is never over.
func (s *Stream) Over(t time.Duration) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.done && t >= time.Duration(len(s.levels))*s.step
}
