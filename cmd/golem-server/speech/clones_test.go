package speech

import (
	"errors"
	"testing"
)

// A clip is cloned once, however many sentences it says; the last few
// clips are kept, the oldest going first.
func TestClipClonedOnce(t *testing.T) {
	c := newClones[int](2)
	clones := 0
	clone := func() (int, error) { clones++; return clones, nil }
	a, b, d := []float32{1, 2, 3}, []float32{3, 2, 1}, []float32{0}
	for range 3 {
		if v, _ := c.get(a, clone); v != 1 {
			t.Fatalf("clip a gave voice %d", v)
		}
	}
	if clones != 1 {
		t.Fatalf("%d clones of one clip", clones)
	}
	c.get(b, clone)
	c.get(a, clone) // a is the newest again
	c.get(d, clone) // b goes
	if clones != 3 {
		t.Fatalf("%d clones of three clips", clones)
	}
	c.get(a, clone)
	if clones != 3 {
		t.Fatal("the clip used last was dropped")
	}
	c.get(b, clone)
	if clones != 4 {
		t.Fatal("the oldest clip was kept past the cap")
	}
	if _, err := c.get([]float32{9}, func() (int, error) { return 0, errors.New("no") }); err == nil {
		t.Fatal("a failed clone is no error")
	}
	if _, err := c.get([]float32{9}, clone); err != nil || clones != 5 {
		t.Fatal("a failed clone was kept")
	}
}
