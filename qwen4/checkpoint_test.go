package qwen4_test

import (
	"math"
	"os"
	"testing"

	"github.com/ThiraSoft/golem/engine"
	"github.com/ThiraSoft/golem/qwen4"
)

// A slot put back to a checkpoint reads what follows as if it had read the
// shared tokens and nothing else: the logits match a slot that read the whole
// prompt from nothing. sharedLen past 2051 puts the indexer to work, and the
// tokens fed between the save and the restore overwrite its ring.
func TestCheckpointRestoresTheSlot(t *testing.T) {
	path := os.Getenv("GOLEM_MODEL_QWEN4")
	if path == "" {
		t.Skip("set GOLEM_MODEL_QWEN4")
	}
	for _, sharedLen := range []int{1024, 3072} {
		m, err := engine.Open(path, 8192)
		if err != nil {
			t.Fatal(err)
		}
		inner := m.Forward.(*qwen4.Model)
		if os.Getenv("GOLEM_QWEN4_SPEC") == "" {
			inner.SkipDraftBlock()
		}
		m.SetCheckpoints(2)
		if err := m.UseVulkan(); err != nil {
			t.Fatal(err)
		}
		if inner.Checkpoints() != 2 {
			t.Fatalf("%d checkpoints, want 2", inner.Checkpoints())
		}
		tok := func(n, seed int) []int32 {
			out := make([]int32, n)
			for i := range out {
				out[i] = int32(1000 + (i*7919+seed*104729)%50000)
			}
			return out
		}
		shared, first, second := tok(sharedLen, 1), tok(1500, 2), tok(64, 3)
		last := func(hs [][]float32) []float32 {
			out := make([]float32, m.Vocabulary)
			m.Forward.Logits(hs[len(hs)-1], out)
			return out
		}

		inner.Reset()
		want := last(inner.ForwardBatch(append(append([]int32(nil), shared...), second...), 0))

		inner.Reset()
		inner.ForwardBatch(shared, 0)
		if err := inner.SaveCheckpoint(1); err != nil {
			t.Fatal(err)
		}
		hs := inner.ForwardBatch(first, len(shared))
		if inner.Speculate() {
			// Generate after the save, as a server answers before the next
			// prompt parts from it: speculative passes and their undoing.
			sp, err := inner.NewSpeculator()
			if err != nil {
				t.Fatal(err)
			}
			logits := last(hs)
			argmax := func(v []float32) int32 {
				b := 0
				for i := range v {
					if v[i] > v[b] {
						b = i
					}
				}
				return int32(b)
			}
			tok, pos := argmax(logits), len(shared)+len(first)
			for pos < len(shared)+len(first)+64 {
				got, _, err := sp.Step(tok, nil, pos, argmax)
				if err != nil {
					t.Fatal(err)
				}
				pos += len(got)
				tok = got[len(got)-1]
			}
			a, d := sp.Rate()
			t.Logf("generated to %d, %d of %d drafts kept", pos, a, d)
		}
		if err := inner.RestoreCheckpoint(1); err != nil {
			t.Fatal(err)
		}
		got := last(inner.ForwardBatch(second, len(shared)))

		var worst float64
		am, bm := 0, 0
		for i := range want {
			worst = max(worst, math.Abs(float64(want[i]-got[i])))
			if want[i] > want[am] {
				am = i
			}
			if got[i] > got[bm] {
				bm = i
			}
		}
		t.Logf("shared %d: worst logit gap %.4f, argmax %d vs %d", sharedLen, worst, am, bm)
		// The passes are cut where the reference's are (the shared tokens
		// end on a pass), and the card then gives the same numbers: a
		// restored slot reads exactly as a fresh one. A pass cut elsewhere
		// is not bit for bit the same, restored or not.
		if am != bm || worst > 1e-3 {
			t.Errorf("shared %d: the restored slot does not read like a fresh one", sharedLen)
		}
		m.Close()
	}
}
