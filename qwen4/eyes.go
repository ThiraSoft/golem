package qwen4

// Pictures. The tower, the markers and the prompt are Qwen3.8's, which this
// model embeds as qwen35.Eyes; what is here is where a picture stands and how
// its rows go through the trunk.
//
// The reference is llama.cpp: a picture's rows share the time it began at and
// spread over its grid, and the text after it goes on from its longest side
// (mtmd_image_tokens_get_n_pos), not from its count of rows. The cache index
// rises by one a row all the same, and the indexer pools by it.

import (
	"fmt"

	"github.com/ThiraSoft/golem/qwen35"
)

// axes is how far a conversation's rotation is from its cache index, and the
// picture it is in the middle of, which may be read over several passes.
type axes struct {
	shift  int // what text adds to its cache index; never positive
	inside bool
	start  int // the picture's first cache index
	base   int // and where that stands on the time axis
	side   int // the longest side seen so far
}

// text is the place of a token at cache index pos.
func (a *axes) text(pos int) qwen35.Place {
	if a.inside {
		a.leave(pos)
	}
	q := pos + a.shift
	return qwen35.Place{Pos: pos, T: q, H: q, W: q}
}

// picture is the place of a picture's row at cache index pos. grid is what
// qwen35.Prompt.Places gave it: the picture's first cache index, and that plus
// the row and plus the column.
func (a *axes) picture(pos int, grid [3]int) qwen35.Place {
	if a.inside && a.start != grid[0] {
		a.leave(pos)
	}
	if !a.inside {
		*a = axes{shift: a.shift, inside: true, start: grid[0], base: grid[0] + a.shift}
	}
	h, w := grid[1]-grid[0], grid[2]-grid[0]
	a.side = max(a.side, h+1, w+1)
	return qwen35.Place{Pos: pos, T: a.base, H: a.base + h, W: a.base + w}
}

func (a *axes) leave(pos int) {
	a.shift = a.base + a.side - pos
	a.inside = false
}

// OpenProjector opens the file the model sees through. It may come before or
// after the card is set up; UseVisionVulkan is what puts the tower there.
func (m *Model) OpenProjector(path string) error { return m.OpenEyes(path, m.cfg.Dim) }

// UseVisionVulkan puts the tower on the model's card. It is a no-op without a
// projector or without a card.
func (m *Model) UseVisionVulkan() error {
	if m.device == nil {
		return nil
	}
	return m.EyesOnVulkan(m.device)
}

// ForwardEmbedded is ForwardSlots for a pass some of whose positions are given
// a row, a picture's. grid is each position's axes as qwen35.Prompt.Places
// gives them, and is read only where there is a row.
func (m *Model) ForwardEmbedded(ids []int32, rows [][]float32, grid [][3]int, slots, positions []int) [][]float32 {
	if rows == nil {
		return m.ForwardSlots(ids, slots, positions)
	}
	if len(rows) != len(ids) || len(grid) != len(ids) {
		panic(fmt.Sprintf("qwen4: %d tokens, %d rows and %d places", len(ids), len(rows), len(grid)))
	}
	out := make([][]float32, len(ids))
	if m.pipe != nil {
		for _, r := range slotRuns(slots, positions) {
			copy(out[r[0]:r[1]], m.forwardPass(ids[r[0]:r[1]], rows[r[0]:r[1]], grid[r[0]:r[1]], slots[r[0]], positions[r[0]], false))
		}
		return out
	}
	for j, id := range ids {
		s := &m.slots[slots[j]]
		at := qwen35.Place{}
		if rows[j] != nil {
			at = s.axes.picture(positions[j], grid[j])
		} else {
			at = s.axes.text(positions[j])
		}
		out[j] = m.step(id, rows[j], at, s)
	}
	return out
}
