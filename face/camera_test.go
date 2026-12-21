package face

import (
	"testing"
	"time"
)

// walk asks for a frame every 10 ms from from to to and returns the last one,
// failing if any shows past the edge of the picture.
func walkCamera(t *testing.T, c *Camera, from, to time.Time, speaking bool) View {
	t.Helper()
	var f View
	for at := from; !at.After(to); at = at.Add(10 * time.Millisecond) {
		f = c.At(at, speaking)
		if x0, y0, x1, y1 := f.Rect(1, 1); x0 < -1e-9 || y0 < -1e-9 || x1 > 1+1e-9 || y1 > 1+1e-9 {
			t.Fatalf("frame %+v shows %v,%v to %v,%v, past the picture", f, x0, y0, x1, y1)
		}
	}
	return f
}

func TestDriftsCloseToRest(t *testing.T) {
	t0 := time.Unix(1000, 0)
	c := NewCamera(t0)
	lo, hi := 2.0, 0.0
	for at := t0; at.Before(t0.Add(time.Minute)); at = at.Add(100 * time.Millisecond) {
		s := c.At(at, false).Scale
		lo, hi = min(lo, s), max(hi, s)
	}
	if lo < 1 || hi > 1.05 || hi-lo < 0.01 {
		t.Fatalf("scale from %v to %v at rest, want a small drift above 1", lo, hi)
	}
	if c.Moving(t0.Add(time.Minute)) {
		t.Fatal("moving at rest")
	}
}

func TestSnapsAndComesBack(t *testing.T) {
	t0 := time.Unix(1000, 0)
	c := NewCamera(t0)
	walkCamera(t, c, t0, t0.Add(time.Second), false)
	before := c.At(t0.Add(time.Second), false).Scale
	cue := Cue{Push: 0.06, Hz: 4, Zeta: 0.7, Hold: 1500 * time.Millisecond}
	at := t0.Add(time.Second)
	c.React(cue, at)
	if !c.Moving(at) {
		t.Fatal("not moving after a cue")
	}
	if f := walkCamera(t, c, at, at.Add(300*time.Millisecond), false); f.Scale-before < 0.045 {
		t.Fatalf("scale %v 300 ms after a snap from %v, want 0.06 closer", f.Scale, before)
	}
	end := at.Add(cue.Hold + 12*time.Second)
	if f := walkCamera(t, c, at.Add(300*time.Millisecond), end, false); f.Scale > 1.05 {
		t.Fatalf("scale %v long after the hold, want back to rest", f.Scale)
	}
	if c.Moving(end) {
		t.Fatal("still moving long after the hold")
	}
}

func TestSameCueOnlyHolds(t *testing.T) {
	t0 := time.Unix(1000, 0)
	c := NewCamera(t0)
	cue := Cue{Push: 0.05, Hz: 3, Zeta: 0.8, Hold: 3 * time.Second, Shake: 0.01}
	c.React(cue, t0)
	walkCamera(t, c, t0, t0.Add(2*time.Second), false)
	c.React(cue, t0.Add(2*time.Second))
	if c.Moving(t0.Add(2 * time.Second)) {
		t.Fatal("the same cue again jolts the camera")
	}
	if f := walkCamera(t, c, t0.Add(2*time.Second), t0.Add(4500*time.Millisecond), false); f.Scale < 1.06 {
		t.Fatalf("scale %v after the first hold, want it held by the second cue", f.Scale)
	}
}

func TestPushesWhileSpeaking(t *testing.T) {
	t0 := time.Unix(1000, 0)
	quiet, talking := NewCamera(t0), NewCamera(t0)
	end := t0.Add(5 * time.Second)
	q := walkCamera(t, quiet, t0, end, false)
	s := walkCamera(t, talking, t0, end, true)
	if s.Scale-q.Scale < 0.01 {
		t.Fatalf("scale %v speaking and %v quiet, want closer while speaking", s.Scale, q.Scale)
	}
}

func TestPullsBackWithinThePicture(t *testing.T) {
	t0 := time.Unix(1000, 0)
	c := NewCamera(t0)
	c.React(Cue{Push: -0.05, Hz: 1, Zeta: 1, Hold: 5 * time.Second}, t0)
	if f := walkCamera(t, c, t0, t0.Add(4*time.Second), false); f.Scale != 1 || f.X != 0.5 || f.Y != 0.5 {
		t.Fatalf("frame %+v pulled back past rest, want the whole picture", f)
	}
}
