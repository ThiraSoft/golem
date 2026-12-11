package main

// What the KV cache holds, across requests that carry no state.
//
// /v1/chat/completions is stateless: every request sends the whole
// conversation. The cache is not — it is the whole reason a turn costs one turn
// rather than the conversation. So the server remembers which tokens are in the
// cache, and a request only pays for what its prompt does not share with them.
//
// One rule earns its own paragraph. A sliding-window block stores its keys in a
// ring of C slots, position p in slot p mod C, and C is the window and one pass
// more (gemma/cache.go says why). A conversation that wrote up to Q and is
// rewound to a shared prefix P has overwritten the slots of positions Q-C and
// below, and some of them can still be inside the window of P. Resuming at P
// would read the keys of the other conversation in their place. So the context
// remembers which position each slot last received, and a prefill starts at
// the first position whose window is intact, feeding again everything after
// it. Rewriting positions is idempotent for the global blocks. Appending,
// which is what a conversation growing by one exchange does, overwrites
// nothing still visible and costs nothing.
//
// This used to restart a window early, P-W+1, reasoning on a ring of exactly
// the window. Once the ring grew by a pass that stopped being enough: a
// village whose characters share a long lore and take turns on a slot read the
// keys of the previous character, and answered as someone else.

import (
	"context"
	"fmt"
	"slices"
	"sort"
	"time"

	"github.com/ThiraSoft/golem/engine"
)

// Vocabulary is the part of engine.Vocabulary the server uses — Gemma's
// tokenizer or Qwen's, whichever the engine loaded.
type Vocabulary interface {
	Encode(text string, addBOS, parseSpecial bool) []int32
	Piece(id int32, special bool) string
	IsEOG(id int32) bool
}

// promptBatch is how many positions go through the model together on the
// processor. Thirty-two is what cmd/golem-cli measured: the gain is flat by
// sixteen, and past sixty-four the activations stop fitting in the caches.
//
// A card has no such ceiling and a far higher floor: it is idle at thirty-two.
// devicePassWidth is what a model whose blocks are on one reads instead, and
// Runner.PassWidth is which of the two this server is using — main.go asks the
// model where its blocks are and says so once.
const promptBatch = 32

// devicePassWidth is the same for a model on a card. Measured on a Gemma 4 26B
// A4B and an RX 9070 XT, one conversation, positions a second by the width of
// the pass: 950 at 32, 2044 at 64, 3797 at 128, 4981 at 256, 5486 at 512.
//
// Five hundred and twelve, which is what vk's stack carries at most. It is the
// widest pass and also the longest — 93ms, against 51ms at 256 — so a
// conversation waiting on its next token waits that much longer for one that
// is reading a prompt. Forty milliseconds bought at the price of a tenth of
// the prompt rate is not a trade worth making: the wait is a fraction of a
// prompt, once, and the rate is every prompt.
const devicePassWidth = 512

type Context struct {
	runner *Runner
	slot   int // which of the model's caches this context is
	window int // the largest sliding window; 0 when every block is global
	ring   int // slots in that window's ring; the window itself when unset
	// recurrent says the model's cache is a state and not a list of keys;
	// see engine.Model.Recurrent and PrefillPromptState.
	recurrent bool

	// owner is, for each slot of the window ring, the position it last
	// received, or -1. A slot whose owner is not the position read from it
	// holds some other position's keys.
	owner      []int
	maxContext int
	now        func() time.Time
	ttl        time.Duration

	held []int32 // the tokens the cache holds, position by position
	// media is the rows the last prompt put in at its soft positions, nil
	// elsewhere. Every picture has the same placeholder tokens, so held alone
	// would take a new picture for the one already read.
	media [][]float32
	last  time.Time

	// checkpoints are the copies of a recurrent state this slot keeps, and
	// where each was taken. See PrefillPromptState.
	checkpoints []checkpoint
	uses        int // a clock for which checkpoint was used last
}

// A checkpoint is a copy of the slot's recurrent state after the tokens it was
// taken over. They are its proof: a prompt that starts with them can start
// from the copy.
type checkpoint struct {
	k      int // which of the engine's copies
	tokens []int32
	used   int
}

// checkpointFloor is the fewest positions a checkpoint is worth taking at.
// Below it the prompt is read again in less time than it takes to say so.
const checkpointFloor = 256

// checkpointEvery is how far apart the checkpoints a long prompt leaves behind
// are, beside the one at the point where it parted from what the slot held.
// A conversation that grows by a turn and changes what comes near its end —
// memories recalled for the last message, say — parts from its own history a
// little before the end, and this is how much of it may have to be read again.
const checkpointEvery = 1024

func NewContext(r *Runner, window, maxContext int, now func() time.Time, ttl time.Duration) *Context {
	return &Context{runner: r, window: window, maxContext: maxContext, now: now, ttl: ttl}
}

// NewSlotContext is the same, for one of several caches the model holds.
func NewSlotContext(r *Runner, slot, window, maxContext int, now func() time.Time, ttl time.Duration) *Context {
	c := NewContext(r, window, maxContext, now, ttl)
	c.slot = slot
	return c
}

// SetRecurrent says the model's cache cannot be rewound; main.go reads it
// from the model.
func (c *Context) SetRecurrent(on bool) { c.recurrent = on }

// SetRing gives the size of the window ring, which main.go reads from the
// model. Without it the ring is taken to be the window.
func (c *Context) SetRing(n int) { c.ring = n; c.owner = nil }

// wrote records that positions from … from+n-1 have been written to the ring.
func (c *Context) wrote(from, n int) {
	if c.window == 0 {
		return
	}
	ring := c.ringSize()
	if c.owner == nil {
		c.owner = make([]int, ring)
		for i := range c.owner {
			c.owner[i] = -1
		}
	}
	for p := from; p < from+n; p++ {
		c.owner[p%ring] = p
	}
}

func (c *Context) ringSize() int {
	if c.ring > 0 {
		return c.ring
	}
	return c.window
}

// intactFrom is the latest position at or before from where a prefill can
// resume: every position its window sees still sits in its own slot. A
// position found overwritten is fed again, so the search moves to it and
// checks its window in turn.
func (c *Context) intactFrom(from int) int {
	if c.window == 0 {
		return from
	}
	ring := c.ringSize()
	for from > 0 {
		bad := -1
		for p := max(0, from-c.window+1); p < from; p++ {
			if c.owner == nil || c.owner[p%ring] != p {
				bad = p
				break
			}
		}
		if bad < 0 {
			return from
		}
		from = bad
	}
	return 0
}

// Pos is the position the next token would be fed at.
func (c *Context) Pos() int { return len(c.held) }

// Prefill brings the cache up to ids, scores the last position into logits,
// and returns how many positions it had to feed.
func (c *Context) Prefill(ids []int32, logits []float32) (int, error) {
	return c.PrefillPrompt(engine.TextPrompt(ids), logits)
}

// PrefillPrompt is the same for a prompt that may hold pictures: the rows go
// in where the soft tokens are, and a batch is never cut inside one.
func (c *Context) PrefillPrompt(p engine.Prompt, logits []float32) (int, error) {
	return c.PrefillPromptState(context.Background(), p, logits, nil)
}

// PrefillPromptState is PrefillPrompt that also keeps the hidden state of the
// last position. A conversation that is about to draft needs it: the prediction
// block reads the state of the token before the one it drafts from.
//
// A client that hangs up stops the reading between two passes. A long prompt
// is minutes on a card, and the next request waits behind every one of them.
// What was read stays held: a client that asks again goes on from there.
func (c *Context) PrefillPromptState(ctx context.Context, p engine.Prompt, logits []float32, state *[]float32) (int, error) {
	return c.prefill(ctx, p, logits, state, nil, nil)
}

// PrefillScored is PrefillPrompt scoring the last len(outs) positions rather
// than the last alone, each into its own row. Those positions are fed whatever
// the cache holds, and in one pass.
func (c *Context) PrefillScored(ctx context.Context, p engine.Prompt, outs [][]float32) (int, error) {
	if len(outs) == 0 || len(outs) > p.Len() {
		return 0, fmt.Errorf("serve: %d positions to score in a prompt of %d", len(outs), p.Len())
	}
	return c.prefill(ctx, p, nil, nil, outs, nil)
}

// A segment is a run of tokens written after a prompt, continuing the prompt
// itself or a segment before it: a question's words continue the state, and
// each of its options continues its words. Every segment is written after the
// one before it in the cache and turned as if it followed what it continues,
// and it sees the prompt, what it continues and itself, and no other segment
// (engine.Chunk). The last scored of its positions are scored.
type segment struct {
	tokens []int32
	parent int // the segment it continues, or -1 for the prompt
	scored int
}

// laid is segments laid out after a prompt, a position at a time, and which
// of those positions are scored into which rows.
type laid struct {
	tokens            []int32
	positions, shifts []int
	holes             [][2][2]int
	scoredAt          []int
	outs              [][]float32
}

// lay places segments after a prompt of n positions. A segment sees the
// prompt and the segments it continues, which leaves holes between them; a
// column has room for two, which is a question's words and its options.
func lay(n int, segs []segment, outs [][]float32) (*laid, error) {
	l := &laid{}
	start := make([]int, len(segs))  // where each is written
	turned := make([]int, len(segs)) // where each would stand alone
	rows := 0
	for s, sg := range segs {
		if sg.parent >= s || sg.parent < -1 {
			return nil, fmt.Errorf("serve: segment %d continues %d, which is not before it", s, sg.parent)
		}
		if sg.scored > len(sg.tokens) {
			return nil, fmt.Errorf("serve: segment %d of %d positions scores %d", s, len(sg.tokens), sg.scored)
		}
		start[s] = n + len(l.tokens)
		turned[s] = n
		if sg.parent >= 0 {
			turned[s] = turned[sg.parent] + len(segs[sg.parent].tokens)
		}
		// What it sees past the prompt is its ancestors, each before the one
		// it continues; the gaps between them are its holes.
		var seen [][2]int
		for p := sg.parent; p >= 0; p = segs[p].parent {
			seen = append([][2]int{{start[p], start[p] + len(segs[p].tokens)}}, seen...)
		}
		seen = append(seen, [2]int{start[s], start[s]})
		var holes [2][2]int
		k, from := 0, n
		for _, r := range seen {
			if r[0] > from {
				if k == len(holes) {
					return nil, fmt.Errorf("serve: segment %d is too deep to lay out", s)
				}
				holes[k] = [2]int{from, r[0]}
				k++
			}
			from = r[1]
		}
		for i, id := range sg.tokens {
			if i >= len(sg.tokens)-sg.scored {
				if rows == len(outs) {
					return nil, fmt.Errorf("serve: more positions scored than the %d rows given", len(outs))
				}
				l.scoredAt = append(l.scoredAt, len(l.tokens))
				l.outs = append(l.outs, outs[rows])
				rows++
			}
			l.tokens = append(l.tokens, id)
			l.positions = append(l.positions, start[s]+i)
			l.shifts = append(l.shifts, start[s]-turned[s])
			l.holes = append(l.holes, holes)
		}
	}
	if rows != len(outs) {
		return nil, fmt.Errorf("serve: %d positions scored and %d rows given", rows, len(outs))
	}
	return l, nil
}

// add puts the laid positions lo … hi-1 at the end of a pass, and their rows
// among its scores. A pass carrying a picture gets them as text: their own
// identifier, no row, and their own position for how far each looks.
func (l *laid) add(pa *pass, lo, hi int) {
	base := len(pa.tokens)
	if pa.shifts == nil {
		pa.shifts = make([]int, base)
		pa.holes = make([][2][2]int, base)
	}
	pa.tokens = slices.Concat(pa.tokens, l.tokens[lo:hi])
	pa.positions = slices.Concat(pa.positions, l.positions[lo:hi])
	pa.shifts = append(pa.shifts, l.shifts[lo:hi]...)
	pa.holes = append(pa.holes, l.holes[lo:hi]...)
	if pa.embeds != nil {
		pa.embeds = slices.Concat(pa.embeds, make([][]float32, hi-lo))
		pa.ple = slices.Concat(pa.ple, l.tokens[lo:hi])
		pa.until = slices.Concat(pa.until, l.positions[lo:hi])
		if pa.axes != nil {
			for _, q := range l.positions[lo:hi] {
				pa.axes = append(pa.axes, [3]int{q, q, q})
			}
		}
	}
	for i, at := range l.scoredAt {
		if at >= lo && at < hi {
			pa.scores = append(pa.scores, l.outs[i])
			pa.scoreAt = append(pa.scoreAt, base+at-lo)
		}
	}
}

// PrefillSegments brings the cache up to a prompt and writes the segments
// after it, in as few passes as their positions fill: the room left in the
// prompt's last pass, and whole passes after it. outs takes each segment's
// scored positions, in order.
//
// The cache holds the prompt afterwards and nothing past it. The segments are
// in it, beyond its end, for the next prompt to write over; the ring knows
// what they took.
func (c *Context) PrefillSegments(ctx context.Context, p engine.Prompt, segs []segment, outs [][]float32) (int, error) {
	if !c.runner.Branching() {
		return 0, fmt.Errorf("serve: this model cannot write branches")
	}
	l, err := lay(p.Len(), segs, outs)
	if err != nil {
		return 0, err
	}
	if p.Len()+len(l.tokens) > c.maxContext {
		return 0, fmt.Errorf("serve: the conversation is %d positions and what is weighed after it %d, and the context is %d: start the server with a larger -context, or send less", p.Len(), len(l.tokens), c.maxContext)
	}
	return c.prefill(ctx, p, nil, nil, nil, l)
}

func (c *Context) prefill(ctx context.Context, p engine.Prompt, logits []float32, state *[]float32,
	scored [][]float32, segs *laid) (int, error) {
	ids := p.Tokens()
	if len(ids) == 0 {
		return 0, fmt.Errorf("serve: an empty prompt")
	}
	extra, rode := 0, 0 // the segments, and how many rode in the prompt's last pass
	if segs != nil {
		extra = len(segs.tokens)
	}
	if len(ids) > c.maxContext {
		return 0, fmt.Errorf("serve: the conversation is %d positions and the context is %d: start the server with a larger -context, or send less", len(ids), c.maxContext)
	}
	c.expire()

	embeds := p.Embeds()
	shared := common(c.held, c.media, ids, embeds)
	// The hidden state of a cached position was not kept, so the last position
	// of the prompt is fed whatever is shared.
	from := shared
	if c.recurrent {
		// A delta net's state has read every position held, and there is no
		// taking a position back out of it. So the cache is continued only
		// when the prompt is what is held and more; anything else, a prompt
		// that parts from it early or one that is all of it, goes back to the
		// latest checkpoint it shares, or starts the slot again. The second
		// is what the rule below would otherwise do to it: feed the last
		// position again, into a state that already has it, and the model
		// answered an identical request with nothing at all.
		if shared < len(c.held) || shared >= len(ids) {
			from = c.resume(ids, embeds, min(shared, len(ids)-1))
		}
	} else {
		if from >= len(ids) {
			from = len(ids) - 1
		}
		// The states of the positions scored were not kept either.
		from = min(from, len(ids)-len(scored))
		// A window block's ring may hold another conversation's keys where
		// this one's window still looks.
		from = c.intactFrom(from)
	}

	// Whatever is fed from here on writes over what the checkpoints past it
	// stood on: the attention's keys at those positions are this prompt's now.
	c.forgetFrom(from)
	saves := c.savesFor(ids, embeds, from, shared)

	for at := from; at < len(ids); {
		if err := ctx.Err(); err != nil {
			// Every pass so far was whole, and a pass never ends inside a
			// picture, so the cache holds exactly the positions before at.
			c.held = append(c.held[:0], ids[:at]...)
			c.media = embeds[:min(at, len(embeds))]
			c.last = c.now()
			return at - from, err
		}
		// A batch may not be cut inside a picture: every key of a span has to
		// be in the cache before any of its queries is scored, which holds
		// within one pass and not across two.
		to := p.Boundary(at, at+c.runner.PassWidth())
		// And it ends where a checkpoint is to be taken, which is a state
		// between two passes and not inside one.
		for len(saves) > 0 && saves[0] <= at {
			saves = saves[1:]
		}
		if len(saves) > 0 && saves[0] < to {
			to = saves[0]
		}
		// And the positions scored all go in the last pass, the only one
		// whose states are scored.
		if last := len(ids) - len(scored); to < len(ids) && to > last {
			to = last
		}
		// Only the chunk that ends the prompt is scored: the ones before it
		// are read for their keys and values alone.
		var out []float32
		var keep *[]float32
		var sc [][]float32
		if to == len(ids) {
			out, keep, sc = logits, state, scored
		}
		if p.Embeds() == nil {
			pa := &pass{slot: c.slot, tokens: ids[at:to], positions: span(at, to-at),
				logits: out, state: keep, scores: sc}
			if to == len(ids) && segs != nil {
				rode = min(extra, c.runner.PassWidth()-(to-at))
				segs.add(pa, 0, rode)
			}
			c.runner.submit(pa)
		} else {
			chunk := p.Slice(at, to)
			ple, until, axes := chunk.Extras(at)
			pa := &pass{slot: c.slot, tokens: chunk.Tokens(), positions: span(at, to-at),
				logits: out, scores: sc, embeds: chunk.Embeds(), ple: ple, until: until, axes: axes}
			if to == len(ids) && segs != nil {
				rode = min(extra, c.runner.PassWidth()-(to-at))
				segs.add(pa, 0, rode)
			}
			c.runner.submit(pa)
			if keep != nil {
				// A prompt carrying a picture goes through the vision path,
				// which does not keep states. Such a conversation draws a
				// token at a time until its next plain pass.
				*keep = (*keep)[:0]
			}
		}
		c.wrote(at, to-at)
		if len(saves) > 0 && saves[0] == to {
			c.save(ids[:to])
		}
		at = to
	}
	// What of the segments did not fit the prompt's last pass goes in passes
	// of its own: every key it reads is in the cache by then.
	for at := rode; at < extra; {
		if err := ctx.Err(); err != nil {
			break
		}
		to := min(at+c.runner.PassWidth(), extra)
		pa := &pass{slot: c.slot}
		segs.add(pa, at, to)
		c.runner.submit(pa)
		at = to
	}
	if segs != nil {
		c.wrote(len(ids), extra)
	}
	c.held = append(c.held[:0], ids...)
	c.media = embeds
	c.last = c.now()
	if err := ctx.Err(); err != nil {
		return len(ids) - from + rode, err
	}
	return len(ids) - from + extra, nil
}

// resume brings a recurrent slot back to the latest of its checkpoints that
// ids starts with and that is no further than limit, and says where the prompt
// is to be read from. With none, the slot starts again from nothing.
func (c *Context) resume(ids []int32, embeds [][]float32, limit int) int {
	var best *checkpoint
	if embeds == nil {
		for i := range c.checkpoints {
			ck := &c.checkpoints[i]
			if len(ck.tokens) > limit || (best != nil && len(ck.tokens) <= len(best.tokens)) {
				continue
			}
			if commonPrefix(ck.tokens, ids) == len(ck.tokens) {
				best = ck
			}
		}
	}
	if best != nil {
		if err := c.runner.RestoreCheckpoint(c.slot, best.k); err == nil {
			c.uses++
			best.used = c.uses
			c.held = append(c.held[:0], best.tokens...)
			c.media = nil
			return len(best.tokens)
		}
	}
	c.runner.Reset(c.slot)
	c.held, c.media, c.owner = nil, nil, nil
	return 0
}

// forgetFrom drops the checkpoints taken past a position about to be written
// again.
func (c *Context) forgetFrom(from int) {
	kept := c.checkpoints[:0]
	for _, ck := range c.checkpoints {
		if len(ck.tokens) <= from {
			kept = append(kept, ck)
		}
	}
	c.checkpoints = kept
}

// savesFor is where this prompt leaves checkpoints, rising: where it parted
// from what the slot held, which is where the next prompt like it will part
// too, and every checkpointEvery positions of a long one.
func (c *Context) savesFor(ids []int32, embeds [][]float32, from, parted int) []int {
	if !c.recurrent || embeds != nil || c.runner.Checkpoints() == 0 {
		return nil
	}
	var out []int
	// Where it parted, or the boundary before, on an engine whose copies
	// stand only on some positions.
	parted -= parted % c.runner.CheckpointAlign()
	for at := (from/checkpointEvery + 1) * checkpointEvery; at < len(ids); at += checkpointEvery {
		out = append(out, at)
	}
	if parted > from && parted >= checkpointFloor && parted < len(ids) {
		out = append(out, parted)
	}
	sort.Ints(out)
	return slices.Compact(out)
}

// save takes a checkpoint of the slot after tokens, in a copy nobody holds or
// the one used longest ago.
func (c *Context) save(tokens []int32) {
	if len(tokens) < checkpointFloor {
		return
	}
	c.uses++
	for i := range c.checkpoints {
		if len(c.checkpoints[i].tokens) == len(tokens) {
			// Taken again at the same place: forgetFrom has already dropped
			// any whose tokens could differ.
			c.checkpoints[i].used = c.uses
			return
		}
	}
	k := c.freeCopy()
	if k < 0 {
		oldest := 0
		for i := range c.checkpoints {
			if c.checkpoints[i].used < c.checkpoints[oldest].used {
				oldest = i
			}
		}
		k = c.checkpoints[oldest].k
		c.checkpoints = slices.Delete(c.checkpoints, oldest, oldest+1)
	}
	if err := c.runner.SaveCheckpoint(c.slot, k); err != nil {
		return
	}
	c.checkpoints = append(c.checkpoints, checkpoint{k: k, tokens: slices.Clone(tokens), used: c.uses})
}

// freeCopy is a copy of the engine's no checkpoint holds, or -1.
func (c *Context) freeCopy() int {
	for k := 0; k < c.runner.Checkpoints(); k++ {
		if !slices.ContainsFunc(c.checkpoints, func(ck checkpoint) bool { return ck.k == k }) {
			return k
		}
	}
	return -1
}

// Advance feeds one drawn token and scores what it produced.
func (c *Context) Advance(id int32, logits []float32) {
	c.AdvanceState(id, logits, nil)
}

// AdvanceState is Advance that also keeps the hidden state the token produced.
func (c *Context) AdvanceState(id int32, logits []float32, state *[]float32) {
	c.runner.ForwardState(c.slot, []int32{id}, span(len(c.held), 1), logits, state)
	c.wrote(len(c.held), 1)
	c.held = append(c.held, id)
	c.last = c.now()
}

// CanDraft reports whether this conversation should draft its next token: the
// model has to carry a prediction block, the runner has to be otherwise idle,
// and there has to be a state to draft from — a prompt that ended in a picture
// leaves none.
func (c *Context) CanDraft(state []float32) bool {
	return len(state) > 0 && c.runner.CanDraft()
}

// DraftSpan is the most positions a drafting step writes: the room to leave.
func (c *Context) DraftSpan() int { return c.runner.DraftSpan() }

// Draft feeds the token just drawn and draws whatever the prediction block got
// right after it, in one reading of the weights.
//
// It returns the tokens decided after id. The last of them has been drawn but
// not fed — it is the caller's next id — and everything before it is in the
// cache. state is replaced by the hidden state of the last of them.
func (c *Context) Draft(id int32, state *[]float32, pick func([]float32) int32) ([]int32, error) {
	next, h, err := c.runner.Draft(c.slot, id, *state, len(c.held), pick)
	// The refused guesses were written too, at positions past what is held.
	c.wrote(len(c.held), c.runner.DraftSpan())
	if err != nil {
		return nil, err
	}
	c.held = append(c.held, id)
	c.held = append(c.held, next[:len(next)-1]...)
	*state = append((*state)[:0], h...)
	c.last = c.now()
	return next, nil
}

// span is the positions a run of n tokens starting at from occupies.
func span(from, n int) []int {
	out := make([]int, n)
	for i := range out {
		out[i] = from + i
	}
	return out
}

// Full reports whether the context has no room left for another token.
func (c *Context) Full() bool { return !c.Room(1) }

// Room reports whether n more positions fit, which a speculative step asks
// before it writes two.
func (c *Context) Room(n int) bool { return len(c.held)+n <= c.maxContext }

// expire drops what is held once the time to live has passed. The memory is
// allocated at startup and is not released here: what expires is the record of
// whose conversation is in it.
func (c *Context) expire() {
	if c.ttl <= 0 || c.held == nil {
		return
	}
	if c.now().Sub(c.last) < c.ttl {
		return
	}
	c.runner.Reset(c.slot)
	c.held = nil
	c.media = nil
	c.owner = nil
}

// common is how many positions two prompts share from the start: the same
// token, and at a soft position the same row.
func common(held []int32, media [][]float32, ids []int32, embeds [][]float32) int {
	n := 0
	for n < len(held) && n < len(ids) && held[n] == ids[n] && sameRow(rowAt(media, n), rowAt(embeds, n)) {
		n++
	}
	// A picture is read in one pass or not at all: a divergence inside one
	// goes back to where it starts.
	for n > 0 && rowAt(embeds, n) != nil && rowAt(embeds, n-1) != nil {
		n--
	}
	return n
}

// rowAt is the row a prompt put in at position i, or nil for a token of text.
func rowAt(rows [][]float32, i int) []float32 {
	if i < len(rows) {
		return rows[i]
	}
	return nil
}

// sameRow reports whether two positions were fed the same row: both text, or
// both the same soft token. The image cache hands out the same slice for the
// same picture, which is the quick answer; anything else is read through.
func sameRow(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	if len(a) == 0 || &a[0] == &b[0] {
		return true
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
