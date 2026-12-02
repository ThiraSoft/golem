package wan

import (
	"math"
	"testing"
)

func TestHoldColour(t *testing.T) {
	r, g, b := float32(0.3), float32(0.6), float32(0.2)
	y, cb, cr := toYCC(r, g, b)
	r2, g2, b2 := fromYCC(y, cb, cr)
	if math.Abs(float64(r-r2))+math.Abs(float64(g-g2))+math.Abs(float64(b-b2)) > 1e-5 {
		t.Fatalf("round trip %v %v %v", r2, g2, b2)
	}
	frame := func(gain, off float32) []float32 {
		f := make([]float32, 3*1000)
		for i := range f {
			f[i] = min(max(float32((i*37)%1000)/1000*gain+off, 0), 1)
		}
		return f
	}
	want := measure(frame(0.6, 0.2))
	got := frame(0.9, 0.0)
	holdColour(got, want, 1)
	m := measure(got)
	for c := 0; c < 3; c++ {
		if math.Abs(m.mean[c]-want.mean[c]) > 0.01 || math.Abs(m.dev[c]-want.dev[c]) > 0.01 {
			t.Errorf("channel %d: %.3f ± %.3f, want %.3f ± %.3f", c, m.mean[c], m.dev[c], want.mean[c], want.dev[c])
		}
	}
	none := frame(0.9, 0)
	holdColour(none, want, 0)
	for i, v := range frame(0.9, 0) {
		if none[i] != v {
			t.Fatal("strength 0 changed the frame")
		}
	}
}

// Matching curves give a frame another's distribution: here a darker, more
// contrasted one, a curve that is not a gain and an offset.
func TestMatchCurves(t *testing.T) {
	n := 30000
	got := make([]float32, 3*n)
	want := make([]float32, 3*n)
	for i := range got {
		x := float32((i*7919)%n) / float32(n)
		got[i] = x
		want[i] = x * x // the shadows pushed down
	}
	cv := matchCurves([][]float32{got}, [][]float32{want})
	cv.apply(got, 1)
	a, b := measure(got), measure(want)
	for c := 0; c < 3; c++ {
		if math.Abs(a.mean[c]-b.mean[c]) > 0.005 || math.Abs(a.dev[c]-b.dev[c]) > 0.005 {
			t.Errorf("channel %d: %.3f ± %.3f, want %.3f ± %.3f", c, a.mean[c], a.dev[c], b.mean[c], b.dev[c])
		}
	}
}
