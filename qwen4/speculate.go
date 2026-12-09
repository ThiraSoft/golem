package qwen4

// Speculative decoding with the checkpoint's own prediction block (blk.40).
//
// A step drafts one token with the block, then runs the token it was given
// and the draft through the trunk together. A pass of two columns costs
// little more than a pass of one (measured 37.7 against 31.8 ms on the card,
// 2026-12-09), so a draft the trunk agrees with is a token for a sixth of a
// pass. Every token returned is the trunk's own pick: the draft only decides
// how many come back.
//
// How many drafts a step makes is SetDraftDepth's, before the upload: the
// card keeps a copy of the delta nets' state for each. A second draft reads
// the block's own residual from the first, as llama.cpp's MTP does.

import (
	"fmt"

	"github.com/ThiraSoft/golem/vk"
)

// Speculate says whether the model can draft: the prediction block is on the
// card.
func (m *Model) Speculate() bool { return m.pipe != nil && m.pipe.HasQwen4MTP() }

// Speculator holds what one speculative step needs.
type Speculator struct {
	m      *Model
	depth  int
	x      []float32
	draft  []float32
	verify [][]float32

	// Accepted and Drafted count the run's drafts and the ones kept.
	Accepted, Drafted int
}

// NewSpeculator prepares the model to draft.
func (m *Model) NewSpeculator() (*Speculator, error) {
	if !m.Speculate() {
		return nil, fmt.Errorf("qwen4: this model cannot draft: the prediction block is not on the card")
	}
	s := &Speculator{m: m, depth: m.draftDepth(), x: make([]float32, m.cfg.Dim), draft: make([]float32, m.cfg.Vocab)}
	s.verify = make([][]float32, s.depth+1)
	for i := range s.verify {
		s.verify[i] = make([]float32, m.cfg.Vocab)
	}
	return s, nil
}

// Rate is what the run has drafted and what it kept.
func (s *Speculator) Rate() (accepted, drafted int) { return s.Accepted, s.Drafted }

// Span is the most positions a step writes.
func (s *Speculator) Span() int { return s.depth + 1 }

// SetDraftDepth says how many tokens a step guesses, before the upload.
func (m *Model) SetDraftDepth(n int) { m.depth = n }

func (m *Model) draftDepth() int { return max(m.depth, 1) }

// ResetMTP forgets nothing: the block's cache is indexed by position and
// written again by the next conversation, and the residual it reads is
// cleared with the trunk's state.
func (m *Model) ResetMTP() {}

// Step advances the conversation by one token or two. token sits at pos and
// has been decided but not yet run; hidden is ignored, because the block reads
// the trunk's residual the card kept. It answers the tokens decided after
// token and the output-normed state of the last position run.
func (s *Speculator) Step(token int32, _ []float32, pos int, pick func([]float32) int32) ([]int32, []float32, error) {
	m := s.m
	// The card's slot follows the model's at the next pass; the draft runs
	// before it, and must read and write this conversation's rows.
	if err := m.pipe.UseSlot(m.active); err != nil {
		return nil, nil, err
	}
	ids := make([]int32, 1, s.depth+1)
	ids[0] = token
	for k := 0; k < s.depth; k++ {
		m.embedding.Row(int(ids[k]), s.x)
		out, err := m.pipe.DraftQwen4(s.x, vk.QwenPlace{Pos: pos + k, T: pos + k, H: pos + k, W: pos + k}, k > 0)
		if err != nil {
			return nil, nil, err
		}
		m.Logits(out, s.draft)
		ids = append(ids, argmax(s.draft))
	}

	hs := m.forwardPass(ids, m.active, pos, true)
	decided := make([]int32, 0, s.depth+1)
	kept := 0
	m.LogitsBatch(hs, s.verify)
	for k := 0; ; k++ {
		truth := pick(s.verify[k])
		decided = append(decided, truth)
		if k == s.depth || truth != ids[k+1] {
			break
		}
		kept++
	}
	s.Drafted += s.depth
	s.Accepted += kept
	if kept < s.depth {
		// The columns past the last kept draft never happened: the delta
		// nets go back to the copy taken before the first of them, the
		// block reads the last kept column's residual, and the n-gram
		// history forgets the rest. Keys written past it are overwritten by
		// the tokens that do occupy those positions.
		if err := m.pipe.RestoreStateAt(kept); err != nil {
			return nil, nil, err
		}
		if err := m.pipe.KeepQwen4Column(kept); err != nil {
			return nil, nil, err
		}
		sq := &m.slots[m.active]
		sq.tokens = sq.tokens[:pos+kept+1]
	}
	return decided, hs[kept], nil
}

func argmax(v []float32) int32 {
	best, at := v[0], 0
	for i, x := range v {
		if x > best {
			best, at = x, i
		}
	}
	return int32(at)
}
