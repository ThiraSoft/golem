package qwen4

import "testing"

// Text after a picture goes on from its longest side, however the picture was
// cut into passes, and a second picture starts from there.
func TestPlacesAroundPictures(t *testing.T) {
	var a axes
	grid := func(start, r, cols int) [3]int { return [3]int{start, start + r/cols, start + r%cols} }
	for pos := 0; pos < 5; pos++ {
		if p := a.text(pos); p.T != pos || p.H != pos || p.W != pos {
			t.Fatalf("text at %d stands at %+v", pos, p)
		}
	}
	// Four wide, three high, from 5 to 16.
	for r := 0; r < 12; r++ {
		p := a.picture(5+r, grid(5, r, 4))
		if p.Pos != 5+r || p.T != 5 || p.H != 5+r/4 || p.W != 5+r%4 {
			t.Fatalf("row %d stands at %+v", r, p)
		}
	}
	if p := a.text(17); p.Pos != 17 || p.T != 9 {
		t.Fatalf("the text after stands at %+v, want 9", p)
	}
	if p := a.text(18); p.T != 10 {
		t.Fatalf("and the next at %+v, want 10", p)
	}
	// Two wide, six high.
	for r := 0; r < 12; r++ {
		p := a.picture(19+r, grid(19, r, 2))
		if p.T != 11 || p.H != 11+r/2 || p.W != 11+r%2 {
			t.Fatalf("second picture, row %d stands at %+v", r, p)
		}
	}
	if p := a.text(31); p.T != 17 {
		t.Fatalf("after the second the text stands at %+v, want 17", p)
	}
}
