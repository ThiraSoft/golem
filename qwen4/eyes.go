package qwen4

// Pictures. The tower, the markers, the prompt and the places are Qwen3.8's,
// which this model embeds as qwen35.Eyes and qwen35.Axes; what is here is how a
// picture's rows go through the trunk.

import (
	"fmt"
)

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
		at := s.axes.Text(slots[j], positions[j])
		if rows[j] != nil {
			at = s.axes.Picture(slots[j], positions[j], grid[j])
		}
		out[j] = m.step(id, rows[j], at, s)
	}
	return out
}
