package face

import (
	"math"
	"testing"
	"time"
)

// silenceThenTone is half a second of silence then half a second of a loud
// tone, at rate.
func silenceThenTone(rate int) []float32 {
	s := make([]float32, rate)
	for i := rate / 2; i < rate; i++ {
		s[i] = float32(0.8 * math.Sin(2*math.Pi*220*float64(i)/float64(rate)))
	}
	return s
}

func TestEnvelope(t *testing.T) {
	e := NewEnvelope(silenceThenTone(24000), 24000, 20*time.Millisecond)
	if got := e.At(250 * time.Millisecond); got != 0 {
		t.Fatalf("envelope in the silence is %v, want 0", got)
	}
	if got := e.At(750 * time.Millisecond); got < 0.9 {
		t.Fatalf("envelope in the tone is %v, want near 1", got)
	}
	if got := e.At(2 * time.Second); got != 0 {
		t.Fatalf("envelope past the end is %v, want 0", got)
	}
	if d := e.Duration(); d != time.Second {
		t.Fatalf("envelope covers %v, want 1s", d)
	}
	quiet := NewEnvelope(make([]float32, 2400), 24000, 20*time.Millisecond)
	for _, v := range quiet.Values {
		if v != 0 {
			t.Fatal("silence opened the mouth")
		}
	}
}

func TestStream(t *testing.T) {
	s := NewStream(24000, 20*time.Millisecond)
	tone := silenceThenTone(24000)
	if s.Over(0) {
		t.Fatal("an empty stream still being made is over")
	}
	s.Append(tone[:6000])
	if d := s.Received(); d != 250*time.Millisecond {
		t.Fatalf("received %v, want 250ms", d)
	}
	s.Append(tone[6000:])
	if v := s.At(250 * time.Millisecond); v != 0 {
		t.Fatalf("level in the silence %v", v)
	}
	if v := s.At(750 * time.Millisecond); v < 0.9 {
		t.Fatalf("level in the tone %v, want near 1", v)
	}
	if s.Over(2 * time.Second) {
		t.Fatal("over before Close")
	}
	s.Close()
	if !s.Over(time.Second) || s.Over(900*time.Millisecond) {
		t.Fatal("Over wrong after Close")
	}
}
