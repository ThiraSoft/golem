package qwen4

import (
	"slices"
	"testing"
)

// A server batch goes to the card as one pass per slot stretch, not a
// column at a time.
func TestSlotRuns(t *testing.T) {
	for _, c := range []struct {
		slots, positions []int
		want             [][2]int
	}{
		{nil, nil, nil},
		{[]int{0, 0, 0}, []int{5, 6, 7}, [][2]int{{0, 3}}},
		{[]int{0, 0, 1, 1}, []int{5, 6, 0, 1}, [][2]int{{0, 2}, {2, 4}}},
		{[]int{0, 0}, []int{5, 7}, [][2]int{{0, 1}, {1, 2}}},
		{[]int{0, 1, 0}, []int{5, 0, 6}, [][2]int{{0, 1}, {1, 2}, {2, 3}}},
	} {
		if got := slotRuns(c.slots, c.positions); !slices.Equal(got, c.want) {
			t.Errorf("slotRuns(%v, %v) = %v, want %v", c.slots, c.positions, got, c.want)
		}
	}
}
