package qwen35

import "testing"

// Text after a picture goes on from its longest side, however the picture was
// cut into passes, and a second picture starts from there.
func TestPlacesAroundPictures(t *testing.T) {
	var a Axes
	grid := func(start, r, cols int) [3]int { return [3]int{start, start + r/cols, start + r%cols} }
	for pos := 0; pos < 5; pos++ {
		if p := a.Text(0, pos); p.T != pos || p.H != pos || p.W != pos {
			t.Fatalf("text at %d stands at %+v", pos, p)
		}
	}
	// Four wide, three high, from 5 to 16.
	for r := 0; r < 12; r++ {
		p := a.Picture(0, 5+r, grid(5, r, 4))
		if p.Pos != 5+r || p.T != 5 || p.H != 5+r/4 || p.W != 5+r%4 {
			t.Fatalf("row %d stands at %+v", r, p)
		}
	}
	if p := a.Text(0, 17); p.Pos != 17 || p.T != 9 {
		t.Fatalf("the text after stands at %+v, want 9", p)
	}
	if p := a.Text(0, 18); p.T != 10 {
		t.Fatalf("and the next at %+v, want 10", p)
	}
	// Two wide, six high.
	for r := 0; r < 12; r++ {
		p := a.Picture(0, 19+r, grid(19, r, 2))
		if p.T != 11 || p.H != 11+r/2 || p.W != 11+r%2 {
			t.Fatalf("second picture, row %d stands at %+v", r, p)
		}
	}
	if p := a.Text(0, 31); p.T != 17 {
		t.Fatalf("after the second the text stands at %+v, want 17", p)
	}
}

// Taking a conversation back needs nothing kept: a picture it no longer reaches
// is forgotten, and one it stops inside counts for the rows it still has.
func TestPlacesAfterGoingBack(t *testing.T) {
	var a Axes
	picture := func(from, to int) {
		for pos := from; pos < to; pos++ {
			r := pos - 5
			a.Picture(0, pos, [3]int{5, 5 + r/4, 5 + r%4})
		}
	}
	picture(5, 17) // four wide, three high
	for _, c := range []struct{ pos, want int }{
		{20, 12}, // a draft further on, refused,
		{17, 9},  // and the token after the picture again
		{13, 9},  // two rows of four: from 5, the longest side is four
		{7, 7},   // two of the first row
		{5, 5},   // before the picture
		{17, 17}, // which is then gone
	} {
		if got := a.Text(0, c.pos); got.T != c.want {
			t.Errorf("text at %d stands at %d, want %d", c.pos, got.T, c.want)
		}
	}
	// Taken back into the picture and read again from there.
	picture(5, 17)
	picture(11, 17)
	if got := a.Text(0, 17); got.T != 9 {
		t.Errorf("read again, the text after stands at %d, want 9", got.T)
	}
}
