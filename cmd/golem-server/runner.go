package main

// The one place the model is touched.
//
// A conversation does not call the model. It asks the runner for a pass and
// waits for the hidden state that comes back, and the runner — alone in its
// goroutine — is what reads the weights. Two things follow from that, and the
// second is the point of it.
//
// The weights, the scratch and the caches are one set of buffers, so exactly
// one goroutine may be inside the model at a time. That used to be a mutex
// around a whole answer, which made a second request wait for the first.
//
// And what is waiting at the moment a pass is built goes into it together.
// Reading a gigabyte of weights to advance one conversation by one token, when
// four conversations each want one token, is four times the memory traffic for
// the same arithmetic; ForwardSlots carries all four in one read. That is
// llama.cpp's continuous batching, and it is why generation for several
// clients at once costs barely more than for one.
//
// The gather window is what makes it happen. When a pass is ready but other
// conversations are still between two of theirs — sampling, or being handed a
// token — the runner waits a fraction of what a pass costs, and no longer:
// enough for the others to arrive, little enough that a lone client cannot
// feel it.

import (
	"fmt"
	"os"
	"sync"
	"time"

	"github.com/ThiraSoft/golem/engine"
)

// debugBatches says what went into each pass, for measuring how well the
// conversations in flight are actually meeting.
var debugBatches = os.Getenv("GOLEM_DEBUG_BATCHES") != ""

func distinct(slots []int) map[int]bool {
	seen := map[int]bool{}
	for _, s := range slots {
		seen[s] = true
	}
	return seen
}

// Engine is what the runner drives. Nothing else in this command holds one.
type Engine interface {
	ForwardSlots(tokens []int32, slots, positions []int) [][]float32
	Logits(hidden, out []float32)
	LogitsBatch(hidden [][]float32, out [][]float32)
	UseSlot(i int)
	Reset()
}

// pass is one conversation's request for a forward pass, and for the scores of
// what it ends on. The two travel together because they always did: every pass
// but the intermediate chunks of a long prompt is followed by scoring its last
// state, and the head is a matrix large enough that reading it once for four
// conversations rather than four times is most of what batching them is worth.
type pass struct {
	slot      int
	tokens    []int32
	positions []int
	logits    []float32 // where to score the last token, or nil for a chunk
	// scores, when it is not nil, scores the last len(scores) tokens rather
	// than the last alone: weighing an option of several tokens wants the
	// distribution before each of them. A pass sets this or logits.
	scores [][]float32
	// scoreAt, when it is not nil, says which tokens of the pass scores
	// scores rather than the last of them: a pass of segments
	// (Context.PrefillSegments) scores the end of a question's words and
	// every position of its options, and not the words before.
	scoreAt []int
	reply   chan struct{} // closed once the pass has run
	// A conversation carrying a picture brings more than its tokens: the rows
	// to use instead of the embedding table, and then whatever its engine
	// needs beside them — Gemma's per-layer identifiers and how far forward
	// each position may attend, or Qwen3.8's three rotation axes. They are nil
	// for text, and a batch with none of them takes the plain path.
	embeds [][]float32
	ple    []int32
	until  []int
	axes   [][3]int
	// shifts and holes put some of the tokens on branches (engine.Chunk), one
	// of each a token; nil for a pass that has none, which is every pass but
	// the one that weighs a question's options.
	shifts []int
	holes  [][2][2]int
	// state, when it is not nil, receives a copy of the hidden state the pass
	// ended on. Only a conversation about to draft asks for it: that state is
	// the prediction block's second input, and nothing else in the server has
	// ever needed one.
	state *[]float32
}

// speculator draws the token after the one just decided, and the one after
// that when the drafter guessed it right — two tokens out of one reading of the
// weights. engine.NewSpeculator builds one for qwen35's prediction block and
// for gemma's assistant; the tests have their own.
type speculator interface {
	Step(token int32, hidden []float32, pos int, pick func([]float32) int32) ([]int32, []float32, error)
	// Span is the most positions a step writes.
	Span() int
}

// aside is anything else the model has to do, which cannot overlap a pass:
// scoring a hidden state, or forgetting a conversation.
type aside struct {
	run  func()
	done chan struct{}
}

type Runner struct {
	engine Engine
	// vision is set when the model was given a projector, and is what carries
	// a batch that holds one. A batch that holds none never touches it.
	vision engine.Media
	// branches is set when the engine can carry branches, and carries a batch
	// of text that holds some.
	branches engine.Branches
	passes   chan *pass
	asides   chan *aside

	// waiting is how many conversations are in flight, which says whether a
	// pass in hand is all there is or the first of several.
	mu      sync.Mutex
	waiting int
	// span is what the last pass took, and the gather window is a fraction of
	// it: a model drawing a token in 45ms can afford to wait; one drawing it
	// in 700µs cannot.
	span time.Duration
	// width is how wide a pass may be; zero means the processor's.
	width int

	// draft is the checkpoint's prediction block, or nil. It runs as an aside
	// rather than as a pass: it is two columns of one conversation, and it
	// cannot share a read of the weights with anybody.
	//
	// There is one of it because there is one prediction block on the card,
	// with one key-value cache of its own. Two conversations drafting in turn
	// would each read the other's keys — harmless, a bad guess is thrown away,
	// but a bad guess is also the thing this exists to avoid — so the cache is
	// forgotten whenever the conversation drafting changes.
	draft      speculator
	draftReset func()
	draftSlot  int
}

// PassWidth is how many positions go through the model in one pass, which is
// also how a prompt is cut into chunks. It is context.go's promptBatch on the
// processor and devicePassWidth on a card, and it is one number for both
// because the reason is one: whatever a single read of the weights can carry
// well, it carries as well for four conversations as for one.
func (r *Runner) PassWidth() int {
	if r.width == 0 {
		return promptBatch
	}
	return r.width
}

// OnDevice says the model's blocks are on a card, which is the only thing that
// changes the width. main.go calls it once, before anything is served.
func (r *Runner) OnDevice() { r.width = devicePassWidth }

// gatherShare is the fraction of a pass the runner will spend waiting for
// company before going without it.
const gatherShare = 8

// SetVision says which encoder carries the batches that hold a picture.
func (r *Runner) SetVision(v engine.Media) { r.vision = v }

// Between is v with its pictures encoded between two passes rather than on the
// goroutine of the request that brought them. A tower on the card records into
// the same command buffer as the passes, and two goroutines recording there at
// once hung the card and took the process down (2026-12-23, Qwen3.8's tower
// against a conversation being answered).
func (r *Runner) Between(v engine.Media) engine.Media { return betweenPasses{v, r} }

type betweenPasses struct {
	engine.Media
	r *Runner
}

func (b betweenPasses) EncodeImage(data []byte) (rows [][]float32, err error) {
	b.r.do(func() { rows, err = b.Media.EncodeImage(data) })
	return rows, err
}

// SetBranches says what carries a batch whose tokens are on branches, which
// is what lets Weigh put a question's options in one pass.
func (r *Runner) SetBranches(b engine.Branches) { r.branches = b }

// Branching says whether a pass may carry branches.
func (r *Runner) Branching() bool { return r.branches != nil }

func NewRunner(e Engine) *Runner {
	return &Runner{
		engine:    e,
		passes:    make(chan *pass),
		asides:    make(chan *aside),
		draftSlot: -1,
	}
}

// UseDrafter gives the runner the checkpoint's prediction block, and the way to
// forget its cache. main.go calls it once, when the model carries one and its
// blocks are on a card; without it the runner draws a token at a time.
func (r *Runner) UseDrafter(s speculator, reset func()) {
	r.draft, r.draftReset = s, reset
}

// CanDraft reports whether the next token should be drafted.
//
// Only for a conversation drawing alone. With two in flight the pass that
// carries both is the better bargain by far: drafting turns one read of the
// weights into two, and batching turns two into one.
func (r *Runner) CanDraft() bool { return r.draft != nil && r.inFlight() <= 1 }

// DraftSpan is the most positions a drafting step writes, or zero without a
// drafter.
func (r *Runner) DraftSpan() int {
	if r.draft == nil {
		return 0
	}
	return r.draft.Span()
}

// Draft advances one conversation by the token just decided and, when the
// prediction block guessed right, by the one after it. It returns the tokens
// decided after `token` and the state of the last of them.
func (r *Runner) Draft(slot int, token int32, hidden []float32, pos int,
	pick func([]float32) int32) (ids []int32, state []float32, err error) {
	r.do(func() {
		r.engine.UseSlot(slot)
		if r.draftSlot != slot {
			if r.draftReset != nil {
				r.draftReset()
			}
			r.draftSlot = slot
		}
		ids, state, err = r.draft.Step(token, hidden, pos, pick)
	})
	return ids, state, err
}

// Enter and Leave bracket a conversation, so that the runner knows how many
// passes to expect before it stops waiting for them.
func (r *Runner) Enter() { r.mu.Lock(); r.waiting++; r.mu.Unlock() }
func (r *Runner) Leave() { r.mu.Lock(); r.waiting--; r.mu.Unlock() }

func (r *Runner) inFlight() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.waiting
}

func (r *Runner) lastSpan() time.Duration {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.span
}

func (r *Runner) window() time.Duration {
	r.mu.Lock()
	defer r.mu.Unlock()
	w := r.span / gatherShare
	if w > 2*time.Millisecond {
		w = 2 * time.Millisecond
	}
	return w
}

// Forward advances one conversation's cache by a run of tokens, and scores the
// last of them into logits. A nil logits is a chunk in the middle of a prompt,
// which nobody reads the scores of.
func (r *Runner) Forward(slot int, tokens []int32, positions []int, logits []float32) {
	r.ForwardState(slot, tokens, positions, logits, nil)
}

// ForwardState is Forward that also keeps the hidden state the pass ended on,
// which is what a conversation about to draft needs and no other has a use for.
func (r *Runner) ForwardState(slot int, tokens []int32, positions []int, logits []float32, state *[]float32) {
	r.submit(&pass{slot: slot, tokens: tokens, positions: positions, logits: logits, state: state})
}

// ForwardEmbedded is the same, for a chunk that carries a picture.
func (r *Runner) ForwardEmbedded(slot int, tokens []int32, embeds [][]float32, ple []int32,
	positions, until []int, axes [][3]int, logits []float32) {
	r.submit(&pass{slot: slot, tokens: tokens, positions: positions, logits: logits,
		embeds: embeds, ple: ple, until: until, axes: axes})
}

// submit hands a pass to the loop and waits for it to have run.
func (r *Runner) submit(p *pass) {
	p.reply = make(chan struct{})
	r.passes <- p
	<-p.reply
}

// checkpointer is an engine that can copy a slot's recurrent state aside and
// put it back: qwen35 on a card.
type checkpointer interface {
	Checkpoints() int
	SaveCheckpoint(k int) error
	RestoreCheckpoint(k int) error
}

// Checkpoints is how many copies of its state a slot may keep, and zero for an
// engine that keeps none.
func (r *Runner) Checkpoints() int {
	if c, ok := r.engine.(checkpointer); ok {
		return c.Checkpoints()
	}
	return 0
}

// checkpointAligner is an engine whose copies stand only on some positions.
type checkpointAligner interface{ CheckpointAlign() int }

// CheckpointAlign is the multiple of positions a copy can be taken at: four
// for qwen4, whose indexer pools keys four positions at a time and cannot
// pool again the ones a slot no longer holds; one for the others.
func (r *Runner) CheckpointAlign() int {
	if a, ok := r.engine.(checkpointAligner); ok {
		return max(a.CheckpointAlign(), 1)
	}
	return 1
}

// SaveCheckpoint keeps the state of one slot as its checkpoint k.
func (r *Runner) SaveCheckpoint(slot, k int) (err error) {
	r.do(func() {
		r.engine.UseSlot(slot)
		err = r.engine.(checkpointer).SaveCheckpoint(k)
	})
	return err
}

// RestoreCheckpoint puts one slot back to its checkpoint k.
func (r *Runner) RestoreCheckpoint(slot, k int) (err error) {
	r.do(func() {
		r.engine.UseSlot(slot)
		err = r.engine.(checkpointer).RestoreCheckpoint(k)
	})
	return err
}

// Reset forgets what one slot holds.
func (r *Runner) Reset(slot int) {
	r.do(func() {
		r.engine.UseSlot(slot)
		r.engine.Reset()
	})
}

func (r *Runner) do(f func()) {
	a := &aside{run: f, done: make(chan struct{})}
	r.asides <- a
	<-a.done
}

// Run owns the model until the channel closes. Everything above is a request
// to this loop.
func (r *Runner) Run(stop <-chan struct{}) {
	var held []*pass // taken from the channel and not yet run
	for {
		batch := held
		held = nil
		if len(batch) == 0 {
			select {
			case p := <-r.passes:
				batch = append(batch, p)
			case a := <-r.asides:
				a.run()
				close(a.done)
				continue
			case <-stop:
				return
			}
		}
		batch, held = r.gather(batch, held)
		r.run(batch)
	}
}

// gather waits, briefly, for the passes of the other conversations in flight,
// and returns what goes through the model now and what waits for the next one.
func (r *Runner) gather(batch, held []*pass) (now, later []*pass) {
	if r.inFlight() <= 1 && len(held) == 0 {
		return batch, held
	}
	deadline := time.After(r.window())
	size := positions(batch)
	width := r.PassWidth()
	for size < width && len(batch)+len(held) < r.inFlight() {
		select {
		case p := <-r.passes:
			if size+len(p.tokens) > width {
				held = append(held, p)
				continue
			}
			batch = append(batch, p)
			size += len(p.tokens)
		case a := <-r.asides:
			// Somebody is scoring what the last pass gave them, which is the
			// step before they ask for another. Serve it and keep gathering.
			a.run()
			close(a.done)
		case <-deadline:
			return batch, held
		}
	}
	return batch, held
}

// run carries a batch through the model and hands each conversation the state
// of its own last token.
func (r *Runner) run(batch []*pass) {
	var tokens []int32
	var slots, at, until []int
	var embeds [][]float32
	var ple []int32
	var axes [][3]int
	var shifts []int
	var holes [][2][2]int
	pictures, branched := false, false
	for _, p := range batch {
		branched = branched || p.shifts != nil
	}
	for _, p := range batch {
		tokens = append(tokens, p.tokens...)
		at = append(at, p.positions...)
		for range p.tokens {
			slots = append(slots, p.slot)
		}
		if branched {
			if p.shifts != nil {
				shifts = append(shifts, p.shifts...)
				holes = append(holes, p.holes...)
			} else {
				shifts = append(shifts, make([]int, len(p.tokens))...)
				holes = append(holes, make([][2][2]int, len(p.tokens))...)
			}
		}
		if p.embeds != nil {
			pictures = true
			embeds = append(embeds, p.embeds...)
			ple = append(ple, p.ple...)
			until = append(until, p.until...)
			if p.axes != nil {
				axes = append(axes, p.axes...)
			} else {
				for _, q := range p.positions {
					axes = append(axes, [3]int{q, q, q})
				}
			}
			continue
		}
		// A pass with no picture still has to fill the three parallel slices,
		// because a batch is one pass whatever its conversations carry.
		for i := range p.tokens {
			embeds = append(embeds, nil)
			ple = append(ple, p.tokens[i])
			until = append(until, p.positions[i])
			axes = append(axes, [3]int{p.positions[i], p.positions[i], p.positions[i]})
		}
	}
	if debugBatches {
		fmt.Fprintf(os.Stderr, "pass: %d tokens from %d conversation(s), last took %s, window %s\n",
			len(tokens), len(distinct(slots)), r.lastSpan().Round(time.Millisecond), r.window())
	}
	start := time.Now()
	var states [][]float32
	switch {
	case pictures:
		states = r.vision.ForwardChunk(engine.Chunk{
			Tokens: tokens, Embeds: embeds, Slots: slots, Positions: at,
			PLE: ple, Until: until, Axes: axes, Shifts: shifts, Holes: holes,
		})
	case branched:
		// The three parallel slices a picture fills are filled for text too:
		// each token its own identifier and its own position.
		states = r.branches.ForwardChunk(engine.Chunk{
			Tokens: tokens, Slots: slots, Positions: at,
			PLE: tokens, Until: at, Shifts: shifts, Holes: holes,
		})
	default:
		states = r.engine.ForwardSlots(tokens, slots, at)
	}

	// And one read of the head for everything in the batch that is waiting to
	// be scored.
	var last [][]float32
	var outs [][]float32
	end := 0
	for _, p := range batch {
		end += len(p.tokens)
		if p.state != nil {
			// A copy: the engine owns what it handed back, and the next pass
			// is free to write over it before this conversation drafts.
			*p.state = append((*p.state)[:0], states[end-1]...)
		}
		if p.logits != nil {
			last = append(last, states[end-1])
			outs = append(outs, p.logits)
		}
		for i, out := range p.scores {
			at := end - len(p.scores) + i
			if p.scoreAt != nil {
				at = end - len(p.tokens) + p.scoreAt[i]
			}
			last = append(last, states[at])
			outs = append(outs, out)
		}
	}
	if len(last) == 1 {
		r.engine.Logits(last[0], outs[0])
	} else if len(last) > 1 {
		r.engine.LogitsBatch(last, outs)
	}
	took := time.Since(start)

	r.mu.Lock()
	r.span = took
	r.mu.Unlock()

	for _, p := range batch {
		close(p.reply)
	}
}

func positions(batch []*pass) int {
	n := 0
	for _, p := range batch {
		n += len(p.tokens)
	}
	return n
}
