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
// How many drafts a step makes at most is SetDraftDepth's, before the upload:
// the card keeps a copy of the delta nets' state for each. A second draft
// reads the block's own residual from the first, as llama.cpp's MTP does, and
// is made only when the one before it was sure enough (draftPMin): the head's
// peak and its softmax are found on the card, behind the block.

import (
	"fmt"
	"os"
	"strconv"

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

	// peak says the caller's pick is the row's peak and nothing else, so the
	// verifying columns' tokens are found on the card and no logits come back.
	peak bool
	// pMin is how sure a draft must be for another to follow it in the same
	// step; the first is always made. Zero drafts depth every step.
	pMin float32

	// Accepted and Drafted count the run's drafts and the ones kept.
	Accepted, Drafted int
}

// SetPeak says whether the caller's pick is a plain argmax: no temperature,
// no penalty, no grammar.
func (s *Speculator) SetPeak(on bool) { s.peak = on }

// NewSpeculator prepares the model to draft.
func (m *Model) NewSpeculator() (*Speculator, error) {
	if !m.Speculate() {
		return nil, fmt.Errorf("qwen4: this model cannot draft: the prediction block is not on the card")
	}
	s := &Speculator{m: m, depth: m.draftDepth(), pMin: draftPMin(), x: make([]float32, m.cfg.Dim), draft: make([]float32, m.cfg.Vocab)}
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

// defaultDepth is the most drafts a step makes when the caller names none.
// With drafting stopped below defaultPMin it beat a fixed one or two on song,
// code and JSON alike (2026-12-11, UD Q4_K_M, RX 9070 XT): 61.6 / 58.5 / 59.0
// tokens a second against 59.8 / 55.7 / 58.3 at one.
const defaultDepth = 3

func (m *Model) draftDepth() int {
	if m.depth <= 0 {
		return defaultDepth
	}
	return m.depth
}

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
		at := vk.QwenPlace{Pos: pos + k, T: pos + k, H: pos + k, W: pos + k}
		if m.pipe.HasDraftHead() {
			tok, p, err := m.pipe.DraftQwen4Token(s.x, at, k > 0)
			if err != nil {
				return nil, nil, err
			}
			ids = append(ids, tok)
			if p < s.pMin {
				break
			}
			continue
		}
		out, err := m.pipe.DraftQwen4(s.x, at, k > 0)
		if err != nil {
			return nil, nil, err
		}
		m.Logits(out, s.draft)
		ids = append(ids, argmax(s.draft))
	}

	hs := m.forwardPass(ids, m.active, pos, true)
	decided := make([]int32, 0, s.depth+1)
	kept := 0
	var peaks []int32
	if s.peak && m.pipe.HasDraftHead() {
		var err error
		if peaks, err = m.pipe.PeaksOf(len(hs)); err != nil {
			return nil, nil, err
		}
	} else {
		m.LogitsBatch(hs, s.verify[:len(hs)])
	}
	for k := 0; ; k++ {
		var truth int32
		if peaks != nil {
			truth = peaks[k]
		} else {
			truth = pick(s.verify[k])
		}
		decided = append(decided, truth)
		if k == len(ids)-1 || truth != ids[k+1] {
			break
		}
		kept++
	}
	drafted := len(ids) - 1
	s.Drafted += drafted
	s.Accepted += kept
	if kept < drafted {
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

// defaultPMin is how sure a draft must be for another to follow it. Of 0.5,
// 0.75 and 0.9, 0.9 drew the most tokens a second on song and JSON and was
// level on code.
const defaultPMin = 0.9

// draftPMin is the confidence below which a step stops drafting, as
// llama.cpp's --draft-p-min: GOLEM_DRAFT_P_MIN when set, 0 drafting every
// step to its depth.
func draftPMin() float32 {
	v, err := strconv.ParseFloat(os.Getenv("GOLEM_DRAFT_P_MIN"), 32)
	if err != nil {
		return defaultPMin
	}
	return float32(v)
}
