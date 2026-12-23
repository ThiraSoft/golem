package qwen35

// Axes says where a conversation's tokens stand on the rotation's axes, given
// where they stand in the cache. The two part at the first picture: its rows
// share the time it began at and spread over its grid, and the text after it
// goes on from its longest side, not from its count of rows. That is
// llama.cpp's mtmd_image_tokens_get_n_pos; the cache index rises by one a row
// all the same.
//
// It keeps the pictures and not a running offset, so that a conversation taken
// back, by a refused draft, a checkpoint or a shorter prompt, needs nothing
// restored: asking for a position forgets the pictures from there on.
type Axes struct{ seen []seenPicture }

type seenPicture struct {
	start, count int // cache indices
	cols         int // as far as its rows have shown
}

// side is the longest side of the rows read so far.
func (s seenPicture) side() int {
	return max(min(s.cols, s.count), (s.count+s.cols-1)/s.cols)
}

// before is what the pictures read before pos take off a cache index, once
// whatever was at pos and after it is forgotten.
func (a *Axes) before(pos int) int {
	for n := len(a.seen); n > 0 && a.seen[n-1].start >= pos; n-- {
		a.seen = a.seen[:n-1]
	}
	shift := 0
	for i := range a.seen {
		s := &a.seen[i]
		s.count = min(s.count, pos-s.start)
		shift += s.side() - s.count
	}
	return shift
}

// Text is the place of a token at cache index pos.
func (a *Axes) Text(slot, pos int) Place {
	q := pos + a.before(pos)
	return Place{Slot: slot, Pos: pos, T: q, H: q, W: q}
}

// Picture is the place of a picture's row at cache index pos. grid is what
// Prompt.Places gives it: the picture's first cache index, and that plus the
// row and plus the column.
func (a *Axes) Picture(slot, pos int, grid [3]int) Place {
	a.before(pos)
	h, w := grid[1]-grid[0], grid[2]-grid[0]
	if n := len(a.seen); n == 0 || a.seen[n-1].start != grid[0] {
		a.seen = append(a.seen, seenPicture{start: grid[0]})
	}
	s := &a.seen[len(a.seen)-1]
	s.count = pos + 1 - s.start
	s.cols = max(s.cols, w+1)
	base := grid[0]
	for _, p := range a.seen[:len(a.seen)-1] {
		base += p.side() - p.count
	}
	return Place{Slot: slot, Pos: pos, T: base, H: base + h, W: base + w}
}

// follow is where a place Prompt.Places gave stands in this conversation.
func (a *Axes) follow(p Place, picture bool) Place {
	if picture {
		return a.Picture(p.Slot, p.Pos, [3]int{p.T, p.H, p.W})
	}
	return a.Text(p.Slot, p.Pos)
}
