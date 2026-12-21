package qwen35

import (
	"fmt"

	"github.com/ThiraSoft/golem/nn"
	"github.com/ThiraSoft/golem/tensors"
	"github.com/ThiraSoft/golem/vk"
)

type Model struct {
	Cfg     *Config
	W       *Weights
	file    *tensors.GGUF
	cache   *Cache
	caches  []*Cache
	slot    int
	scratch *Scratch
	rope    *nn.RoPETable

	x      []float32
	hidden []float32

	// mtp is the prediction block's own scratch and cache, built the first
	// time a draft is asked for.
	mtp *MTPScratch
	// mtpFile holds the prediction block when it came from a file of its
	// own (OpenMTP).
	mtpFile *tensors.GGUF

	// noDraft says this model will not speculate, so the card need not carry
	// the prediction block or the shadows a refused draft is undone from. It
	// has to be set before the upload, which is why it is a field and not an
	// argument: what a caller wants is known when the model is opened, and the
	// upload happens later and elsewhere.
	noDraft bool
	// draftDepth is how many tokens a speculative step guesses, the
	// prediction block run on its own output that many times; zero means
	// defaultDepth.
	// Like noDraft it has to be known before the upload, because every guess
	// past the first is another copy of the recurrence on the card.
	draftDepth int
	// checkpoints is how many state copies a slot was asked to keep; see
	// SetCheckpoints.
	checkpoints int

	// Vulkan GPU acceleration
	dev     *vk.Device
	gpuPipe *vk.QwenPipeline
	head    *vk.Q40Head
	headQ6K *vk.Q6KHead
	// The .golem head, and the lattice it reads. The head is the one matrix
	// the pipeline does not hold, so it carries its own kernels.
	golemHead    *vk.GolemHead
	golemKernels *vk.GolemKernels
	// quantHead is the head in any other format vk/quantproduct.go reads,
	// which is how a Prism checkpoint's ternary head reaches the card.
	quantHead *vk.QuantHead

	// vision is nil until a projector is opened. The tower runs once per
	// image and shares nothing with the text path.
	// imagePadID is the vocabulary's placeholder for one row of a picture,
	// which the engine is told rather than looks up: the vocabulary is opened
	// beside the model and not inside it.
	visionStartID int32
	imagePadID    int32
	visionEndID   int32

	// grids is the shape each encoded picture came from, keyed by its first
	// row. A row count does not say which way round a grid was.
	grids map[*float32][2]int

	vision *VisionTower
}

func Open(path string, maxContext int) (*Model, error) {
	g, err := tensors.OpenGGUF(path)
	if err != nil {
		return nil, err
	}
	return New(g, maxContext)
}

func New(g *tensors.GGUF, maxContext int) (*Model, error) {
	cfg, err := LoadConfig(g, maxContext)
	if err != nil {
		return nil, err
	}
	w, err := LoadWeights(g, cfg)
	if err != nil {
		return nil, err
	}

	m := &Model{
		Cfg:     cfg,
		W:       w,
		file:    g,
		cache:   NewCache(cfg),
		scratch: NewScratch(cfg),
		rope:    &nn.RoPETable{},
		x:       make([]float32, cfg.Dim),
		hidden:  make([]float32, cfg.Dim),
	}
	m.scratch.floatInputs = w.floatInputs()
	return m, nil
}

func (m *Model) Close() error {
	// The tower first: what it holds was allocated on the device closeVulkan
	// is about to destroy, and a buffer freed after its device is a call into
	// a handle that no longer names anything.
	if m.vision != nil {
		m.vision.Close()
		m.vision = nil
	}
	m.closeVulkan()
	if m.mtpFile != nil {
		m.mtpFile.Close()
		m.mtpFile = nil
	}
	if m.file != nil {
		return m.file.Close()
	}
	return nil
}

// File is the mapping the weights live in, so that a caller wanting the
// vocabulary beside them need not open it twice. qwen/model.go has the same.
func (m *Model) File() *tensors.GGUF { return m.file }

func (m *Model) Reset() {
	m.cache.Reset()
	m.ResetMTP()
	if m.gpuPipe != nil {
		if err := m.gpuPipe.ResetState(); err != nil {
			panic(fmt.Sprintf("qwen35: cannot clear the GPU recurrent state: %v", err))
		}
	}
}

func (m *Model) Slots() int {
	if len(m.caches) == 0 {
		return 1
	}
	return len(m.caches)
}

// SlotContext is the positions one conversation may use: the context cut
// between the slots, which is what golem-server's -parallel promises and what
// the card holds a key-value cache of for each.
func (m *Model) SlotContext() int {
	return m.Cfg.MaxContext / m.Slots()
}

func (m *Model) SetSlots(n int) error {
	// The card holds a delta net's state, its shadows and an attention's cache
	// for each slot, and they are allocated when the model goes up: a recurrent
	// block has no ring to cut, so a slot is a copy and not a share, and the
	// copies are sized once. Changing the count after that would leave the
	// pipeline holding the old one, so it is refused. Slots on the processor
	// are unaffected.
	if m.gpuPipe != nil {
		if n != m.Slots() {
			return fmt.Errorf("qwen35: the GPU pipeline was built for %d conversations; set the slots before UseVulkan", m.Slots())
		}
		return nil
	}
	if n <= 1 {
		m.caches = nil
		m.slot = 0
		return nil
	}
	m.caches = make([]*Cache, n)
	for i := range m.caches {
		m.caches[i] = NewCache(m.Cfg)
	}
	m.cache = m.caches[0]
	m.slot = 0
	return nil
}

func (m *Model) UseSlot(i int) {
	m.slot = i
	if m.gpuPipe != nil {
		if err := m.gpuPipe.UseSlot(i); err != nil {
			panic(fmt.Sprintf("qwen35: %v", err))
		}
	}
	if len(m.caches) > i {
		m.cache = m.caches[i]
	}
}

// X is the un-normed hidden state the last pass left, which is what the
// multi-token-prediction block reads.
func (m *Model) X() []float32 { return m.x }

// trunk is how many blocks the main pass runs: everything but the
// multi-token-prediction blocks at the end.
func (m *Model) trunk() int {
	n := len(m.Cfg.Blocks) - m.Cfg.NextN
	if n < 0 {
		return 0
	}
	return n
}

// Forward advances the model by one token at position pos and returns the
// hidden state under the model's output norm.
func (m *Model) Forward(token int32, pos int) []float32 {
	return m.ForwardBatch([]int32{token}, pos)[0]
}

// ForwardBatch processes a sequential run of tokens starting at startPos.
//
// On the card the run is carried up to eight tokens to a pass, because a pass
// reads every weight in the model once whatever it answers — a pass of two
// costs 1.056 of a pass of one. The delta net's recurrence still runs in order
// inside the pass; what is shared is the reading of the weights, which is the
// whole cost. WidthFor picks the widest binary that fits what is left, so a
// run ends on a pass of four or two rather than on a tail of single columns.
func (m *Model) ForwardBatch(tokens []int32, startPos int) [][]float32 {
	out := make([][]float32, len(tokens))
	if m.gpuPipe != nil {
		m.forwardCard(tokens, Run(m.slot, startPos, len(tokens)), out)
		return out
	}
	places := Run(m.slot, startPos, len(tokens))
	for t, tok := range tokens {
		out[t] = m.step(tok, places[t])
	}
	return out
}

// ForwardSlots processes tokens across arbitrary slots and positions.
func (m *Model) ForwardSlots(tokens []int32, slots, positions []int) [][]float32 {
	at := make([]Place, len(tokens))
	for t := range tokens {
		p := positions[t]
		at[t] = Place{Slot: slots[t], Pos: p, T: p, H: p, W: p}
	}
	return m.ForwardPlaces(tokens, at)
}

// ForwardPlaces is ForwardSlots for a caller whose positions do not agree on
// every axis, which is what an image gives. Everything else arrives through
// Run, and gets places whose axes follow the cache index.
func (m *Model) ForwardPlaces(tokens []int32, at []Place) [][]float32 {
	out := make([][]float32, len(tokens))
	if m.gpuPipe != nil {
		// One conversation is a run, and goes up in passes as wide as the
		// pipeline takes. Token by token a prompt read at fifteen positions a
		// second through the server where golem-cli read it at a hundred and
		// twenty.
		if sameSlot(at) {
			m.UseSlot(at[0].Slot)
			m.forwardCard(tokens, at, out)
			return out
		}
		// Several conversations share a pass: the weights are read once for
		// all of them, and only the recurrences and the caches are read per
		// conversation. golem-server gathers one token from each conversation
		// drawing, and that used to be one pass each.
		m.forwardMixed(tokens, at, out)
		return out
	}
	for t, tok := range tokens {
		m.UseSlot(at[t].Slot)
		out[t] = m.step(tok, at[t])
	}
	return out
}

// stepEmbedded is step for a position whose embedding is given rather than
// looked up, which is how a picture's rows reach the model.
func (m *Model) stepEmbedded(row []float32, at Place) []float32 {
	copy(m.x, row)

	if m.gpuPipe != nil {
		h, err := m.gpuPipe.ForwardPlaces([][]float32{m.x}, []vk.QwenPlace{at.gpu()})
		if err != nil {
			panic(fmt.Sprintf("qwen35: the GPU pipeline failed at position %d: %v", at.Pos, err))
		}
		copy(m.x, m.gpuPipe.Hidden())
		return append([]float32(nil), h[0]...)
	}

	m.cache.used = true
	for i, n := 0, m.trunk(); i < n; i++ {
		Block(m.Cfg, m.Cfg.Blocks[i], &m.W.Blocks[i], &m.cache.Blocks[i], m.rope, at, m.x, m.scratch)
	}
	h := make([]float32, m.Cfg.Dim)
	copy(h, m.x)
	nn.RMSNormPlain(h, m.W.OutputNorm, m.Cfg.Eps)
	// The head is a site like the four inside a block: it has activations, so
	// it has a salience, and the largest matrix in the model is the last one
	// that should be quantized without one. qwen/model.go taps the same place.
	calib(-1, "head", h)
	return h
}

// step is one token through the trunk. The hidden state it returns is a fresh
// slice, because a caller holds on to it across the next token — the
// multi-token-prediction path holds two at once.
func (m *Model) step(token int32, at Place) []float32 {
	m.W.TokenEmbd.Row(int(token), m.x)

	if m.gpuPipe != nil {
		h, err := m.gpuPipe.ForwardPlaces([][]float32{m.x}, []vk.QwenPlace{at.gpu()})
		if err != nil {
			panic(fmt.Sprintf("qwen35: the GPU pipeline failed at position %d: %v", at.Pos, err))
		}
		// The un-normed state comes back too: it is what the MTP block reads,
		// and it is the residual the next token would continue from.
		copy(m.x, m.gpuPipe.Hidden())
		return append([]float32(nil), h[0]...)
	}

	m.cache.used = true
	for i, n := 0, m.trunk(); i < n; i++ {
		Block(m.Cfg, m.Cfg.Blocks[i], &m.W.Blocks[i], &m.cache.Blocks[i], m.rope, at, m.x, m.scratch)
	}

	h := make([]float32, m.Cfg.Dim)
	copy(h, m.x)
	nn.RMSNormPlain(h, m.W.OutputNorm, m.Cfg.Eps)
	return h
}

// Logits calculates the vocabulary logits from the final hidden state.
func (m *Model) Logits(hidden []float32, out []float32) {
	if len(out) != m.Cfg.Vocab {
		panic(fmt.Sprintf("qwen35: logits need %d entries, given %d", m.Cfg.Vocab, len(out)))
	}
	if m.quantHeadLogits(hidden, out) {
		return
	}
	batchH := nn.NewBatch(m.Cfg.Dim, 1)
	copy(batchH.F[0], hidden)
	batchH.QuantizeK()

	if m.golemHead != nil {
		if err := m.golemHead.Logits(hidden, out); err == nil {
			return
		}
	}
	if m.headQ6K != nil {
		if err := m.headQ6K.MatVec(batchH, 0, out); err == nil {
			return
		}
	}
	if m.head != nil {
		if err := m.head.MatVec(batchH, out); err == nil {
			return
		}
	}
	m.W.OutputHead.MatVec(batchH, out)
}

// LogitsBatch calculates logits for multiple hidden states in parallel.
func (m *Model) LogitsBatch(hidden [][]float32, out [][]float32) {
	// A head on the card scores every column in one reading of it, which is
	// most of what scoring several conversations together is worth: the head
	// is the largest matrix a token reads.
	if m.quantHead != nil && len(hidden) > 1 {
		bs := make([]*nn.Batch, len(hidden))
		for i, h := range hidden {
			bs[i] = m.headBatch(h)
		}
		if m.quantHead.MatVecs(bs, out) == nil {
			return
		}
	}
	batch := len(hidden)
	batchH := nn.NewBatch(m.Cfg.Dim, batch)
	for i := 0; i < batch; i++ {
		copy(batchH.F[i], hidden[i])
	}
	batchH.QuantizeK()

	for i := 0; i < batch; i++ {
		if m.quantHeadLogits(hidden[i], out[i]) {
			continue
		}
		if m.golemHead != nil {
			if err := m.golemHead.Logits(hidden[i], out[i]); err == nil {
				continue
			}
		}
		if m.headQ6K != nil {
			if err := m.headQ6K.MatVec(batchH, i, out[i]); err == nil {
				continue
			}
		}
		m.W.OutputHead.MatVec(batchH, out[i])
	}
}

// quantHeadLogits runs the head on the card when it is one vk.QuantHead reads,
// and says whether it did.
//
// A Prism head carries the rotation its hidden state must go through, like
// every projection in that file. The processor's product applies it inside
// Matrix.MatVec; the card's head is handed a batch, so the rotation is done
// here on a copy, a transform of the model's width against a quarter of a
// million rows read.
func (m *Model) quantHeadLogits(hidden, out []float32) bool {
	if m.quantHead == nil {
		return false
	}
	return m.quantHead.MatVec(m.headBatch(hidden), 0, out) == nil
}

// headBatch is a hidden state in the form the card's head reads: rotated when
// the head is Prism's, and quantized.
func (m *Model) headBatch(hidden []float32) *nn.Batch {
	b := nn.NewBatch(m.Cfg.Dim, 1)
	copy(b.F[0], hidden)
	if head := m.W.OutputHead; head.Pre != nil {
		nn.PrepareGolem(b.F[0], head.Pre, head.HadGroup)
	}
	m.quantHead.Prepare(b)
	return b
}

// forwardCard is a run of one conversation's tokens through the card, in
// passes as wide as the pipeline takes, each hidden state into out. It leaves
// the last position's un-normed state in m.x, which the prediction block and
// the next position continue from.
func (m *Model) forwardCard(tokens []int32, at []Place, out [][]float32) {
	m.forwardCardRows(tokens, nil, at, out)
}

// sameSlot reports whether every place is in one conversation.
func sameSlot(at []Place) bool {
	for _, a := range at[1:] {
		if a.Slot != at[0].Slot {
			return false
		}
	}
	return true
}

// forwardMixed carries tokens of several conversations through the card, as
// many columns to a pass as the pipeline takes. Each conversation's tokens are
// contiguous and its positions consecutive, which is how golem-server builds a
// batch; a pass cut through one of them leaves the rest for the next.
func (m *Model) forwardMixed(tokens []int32, at []Place, out [][]float32) {
	widest := m.gpuPipe.Columns()
	n := min(len(tokens), widest)
	embeds := make([][]float32, n)
	for i := range embeds {
		embeds[i] = make([]float32, m.Cfg.Dim)
	}
	for t := 0; t < len(tokens); {
		n := min(len(tokens)-t, widest)
		// The furthest conversation in the pass is what its attention costs
		// at most, so the pass narrows until that fits.
		for n > 1 {
			far := 0
			for _, p := range at[t : t+n] {
				far = max(far, p.Pos)
			}
			if m.gpuPipe.FitsAt(n, far) {
				break
			}
			n /= 2
		}
		places := make([]vk.QwenPlace, n)
		slots := make([]int, n)
		for c := 0; c < n; c++ {
			m.W.TokenEmbd.Row(int(tokens[t+c]), embeds[c])
			places[c] = at[t+c].gpu()
			slots[c] = at[t+c].Slot
		}
		hs, err := m.gpuPipe.ForwardSlots(embeds[:n], places, slots)
		if err != nil {
			panic(fmt.Sprintf("qwen35: the GPU pipeline failed on a pass of %d conversations: %v", len(distinctSlots(slots)), err))
		}
		for c := 0; c < n; c++ {
			out[t+c] = append([]float32(nil), hs[c]...)
		}
		copy(m.x, m.gpuPipe.HiddenColumn(n-1))
		t += n
	}
	// The pipeline's own slot is left where the last column was, which is
	// where UseSlot would have left it had the runs gone up one by one.
	m.UseSlot(at[len(at)-1].Slot)
}

func distinctSlots(slots []int) map[int]bool {
	seen := map[int]bool{}
	for _, s := range slots {
		seen[s] = true
	}
	return seen
}

// forwardCardRows is forwardCard for a run some of whose positions are given a
// row rather than a token, which is how a picture goes in: where rows has one,
// it is the embedding, and elsewhere the token is looked up.
func (m *Model) forwardCardRows(tokens []int32, rows [][]float32, at []Place, out [][]float32) {
	// One row a column of the widest pass this run will actually take, which
	// is not the widest the pipeline can take: a card that reads a prompt a
	// hundred and twenty-eight positions at a time would otherwise allocate
	// and clear that many rows to draw one token.
	embeds := make([][]float32, m.gpuPipe.WidthFor(len(tokens)))
	for i := range embeds {
		embeds[i] = make([]float32, m.Cfg.Dim)
	}
	for t := 0; t < len(tokens); {
		n := m.gpuPipe.WidthAt(len(tokens)-t, at[t].Pos)
		places := make([]vk.QwenPlace, n)
		for c := 0; c < n; c++ {
			if rows != nil && rows[t+c] != nil {
				copy(embeds[c], rows[t+c])
			} else {
				m.W.TokenEmbd.Row(int(tokens[t+c]), embeds[c])
			}
			places[c] = at[t+c].gpu()
		}
		hs, err := m.gpuPipe.ForwardPlaces(embeds[:n], places)
		if err != nil {
			panic(fmt.Sprintf("qwen35: the GPU pipeline failed at position %d: %v", at[t].Pos, err))
		}
		for c := 0; c < n; c++ {
			out[t+c] = append([]float32(nil), hs[c]...)
		}
		copy(m.x, m.gpuPipe.HiddenColumn(n-1))
		t += n
	}
}
