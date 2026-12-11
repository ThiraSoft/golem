package sample

import (
	"os"
	"strconv"
)

// DraftPMin is how sure a draft must be, the softmax at its peak, for another
// to follow it in the same speculative step, as llama.cpp's --draft-p-min:
// GOLEM_DRAFT_P_MIN when set, def otherwise. Zero drafts every step to its
// depth. The first draft of a step is always made.
func DraftPMin(def float32) float32 {
	v, err := strconv.ParseFloat(os.Getenv("GOLEM_DRAFT_P_MIN"), 32)
	if err != nil {
		return def
	}
	return float32(v)
}
