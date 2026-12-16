package wan

import (
	"slices"
	"testing"
)

func TestConditionFramesPutsTheEndLast(t *testing.T) {
	start, end := []float32{1, 1, 1}, []float32{0, 0, 0}
	got := conditionFrames([][]float32{start}, end, 9)
	if len(got) != 9 || !slices.Equal(got[0], start) || !slices.Equal(got[8], end) {
		t.Fatalf("first %v, last %v of %d", got[0], got[len(got)-1], len(got))
	}
	for i := 1; i < 8; i++ {
		if !slices.Equal(got[i], []float32{0.5, 0.5, 0.5}) {
			t.Fatalf("frame %d is %v, want grey", i, got[i])
		}
	}
	if without := conditionFrames([][]float32{start}, nil, 9); !slices.Equal(without[8], []float32{0.5, 0.5, 0.5}) {
		t.Fatalf("without an end, the last frame is %v", without[8])
	}
}

// The mask WanFirstLastFrameToVideo hands the model, its 0s (known) made 1s:
// torch.ones((1, 1, 4T, h, w)), [:, :, :1 + 3] = 0, [:, :, -1:] = 0, viewed
// (1, T, 4, h, w) and transposed to (1, 4, T, h, w).
func TestMarkKnownMatchesComfyUI(t *testing.T) {
	const T, h, w = 3, 2, 2
	for _, end := range []bool{false, true} {
		cond := make([]float32, ditIn*T*h*w)
		markKnown(cond, 1, end, T, h, w)
		for c := 0; c < 4; c++ {
			for tt := 0; tt < T; tt++ {
				frame := 4*tt + c // the mask frame this is
				want := float32(0)
				if frame < 4 || (end && frame == 4*T-1) {
					want = 1
				}
				for i := 0; i < h*w; i++ {
					if got := cond[(16+c)*T*h*w+tt*h*w+i]; got != want {
						t.Fatalf("end %v, channel %d, latent frame %d: %g, want %g", end, c, tt, got, want)
					}
				}
			}
		}
	}
}
