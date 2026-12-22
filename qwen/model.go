package qwen

// The model: the embedding, twenty-eight blocks, the final norm, and a logit
// head that is the input embedding read the other way round.
//
// One token at a time, or a run of them. Generation is sequential by nature,
// and the prompt goes through the same path as everything else — a block sees a
// batch of positions, appends to a cache and reads it back up to itself.
//
// Gemma multiplies its embedding by the square root of the width on the way in;
// this model does not, which is a thing llama.cpp's graph says rather than a
// thing anyone should assume. There is no logit softcap and nothing suppressed.

import (
	"fmt"

	"github.com/ThiraSoft/golem/nn"
	"github.com/ThiraSoft/golem/tensors"
	"github.com/ThiraSoft/golem/vk"
)

type Model struct {
	Cfg *Config
	W   *Weights

	file        *tensors.GGUF
	cache       *Cache   // the active slot
	caches      []*Cache // every slot, when the caller asked for more than one
	slot        int
	slotContext int
	scratch     *Scratch
	embedded    map[int]*nn.Batch
	ids         []int32 // one embedding row a column, for the device path
	xs          [][]float32
	hidden      [][]float32
	outputs     [][]float32 // one per block, for the tests that locate a divergence
	batch       int

	// The Vulkan path, when the caller asked for it. qwen/vulkan.go.
	dev *vk.Device
	// borrowed says the device is somebody else's to close. UseDevice.
	borrowed bool
	stack    *vk.Stack
	head     *vk.Q40Head
	// q6kHead is the same tensor when the quantizer gave the embedding six
	// bits, which every K-quant mix does: a Q4_K_M leaves token_embd at Q6_K
	// whatever it does to the blocks.
	q6kHead *vk.Q6KHead
	// golemHead is the same tensor when the file is a .golem, which needs its
	// own kernel and its own transform. Only one of the two is ever set.
	golemHead *vk.GolemHead
	rotations []rotation
}

// Open maps a GGUF file and binds it. maxContext caps the cache; the file
// declares 40960, which no machine here would survive.
func Open(path string, maxContext int) (*Model, error) {
	g, err := tensors.OpenGGUF(path)
	if err != nil {
		return nil, err
	}
	m, err := New(g, maxContext)
	if err != nil {
		g.Close()
		return nil, err
	}
	return m, nil
}

// New binds a GGUF the caller already opened, so that something reading the
// architecture first can hand the file straight over. The model takes
// ownership from there: its Close closes the file. A New that fails closes
// nothing, and the caller still holds the file it opened.
func New(g *tensors.GGUF, maxContext int) (*Model, error) {
	cfg, err := LoadConfig(g, maxContext)
	if err != nil {
		return nil, err
	}
	w, err := LoadWeights(g, cfg)
	if err != nil {
		return nil, err
	}
	w.Repack()
	m := &Model{
		Cfg:      cfg,
		W:        w,
		file:     g,
		cache:    NewCache(cfg),
		scratch:  NewScratchFor(cfg, w),
		outputs:  make([][]float32, len(cfg.Blocks)),
		embedded: map[int]*nn.Batch{},
	}
	for i := range m.outputs {
		m.outputs[i] = make([]float32, cfg.Dim)
	}
	m.reserve(1)
	return m, nil
}

// NewDense binds a configuration and weights the caller built itself, from a
// checkpoint that is not a GGUF: the talker of a speech model read out of
// safetensors is a Qwen3 stack like any other, with an input that is not a
// token. The model owns no file, and nothing here reads W.TokenEmbd unless
// the caller asks for a token: such a model is driven by ForwardEmbeddings.
func NewDense(cfg *Config, w *Weights) *Model {
	m := &Model{
		Cfg:      cfg,
		W:        w,
		cache:    NewCache(cfg),
		scratch:  NewScratchFor(cfg, w),
		outputs:  make([][]float32, len(cfg.Blocks)),
		embedded: map[int]*nn.Batch{},
	}
	for i := range m.outputs {
		m.outputs[i] = make([]float32, cfg.Dim)
	}
	m.reserve(1)
	return m
}

// ForwardEmbeddings is ForwardMixed with the input vectors given rather than
// looked up: one Dim-wide row a position. It returns the hidden states after
// the final norm, in slices reused by the next call.
func (m *Model) ForwardEmbeddings(rows [][]float32, at []Place) [][]float32 {
	if len(rows) != len(at) {
		panic(fmt.Sprintf("qwen: %d rows for %d places", len(rows), len(at)))
	}
	if m.stack != nil && len(rows) > m.stack.Columns() {
		width := m.stack.Columns()
		out := make([][]float32, len(rows))
		for from := 0; from < len(rows); from += width {
			to := min(from+width, len(rows))
			hidden := m.ForwardEmbeddings(rows[from:to], at[from:to])
			for i := range hidden {
				out[from+i] = append([]float32(nil), hidden[i]...)
			}
		}
		return out
	}
	cfg, w := m.Cfg, m.W
	batch := len(rows)
	m.reserve(batch)
	xs := m.xs[:batch]
	for t := range rows {
		copy(xs[t], rows[t])
	}
	if m.stack != nil {
		m.runStack(xs, at)
		for t := range rows {
			copy(m.hidden[t], xs[t])
		}
		return m.hidden[:batch]
	}
	for i := range cfg.Blocks {
		bc := cfg.Blocks[i]
		ropes := m.scratch.RoPE(bc, at)
		Block(cfg, bc, &w.Blocks[i], ropes, at, m.scratch, xs)
		copy(m.outputs[i], xs[batch-1])
	}
	hidden := m.hidden[:batch]
	for t := range rows {
		copy(hidden[t], xs[t])
		nn.RMSNormPlain(hidden[t], w.OutputNorm, cfg.Eps)
	}
	return hidden
}

// Cache is the active slot's cache, for a caller laying out its own places.
func (m *Model) Cache() *Cache { return m.cache }

// reserve makes the model's own buffers, and the scratch behind them, wide
// enough for a batch of that size.
func (m *Model) reserve(batch int) {
	if batch <= m.batch {
		return
	}
	m.batch = batch
	m.scratch.Reserve(batch)
	m.ids = make([]int32, batch)
	m.xs = rows(batch, m.Cfg.Dim)
	m.hidden = rows(batch, m.Cfg.Dim)
}

func (m *Model) Close() error {
	m.closeVulkan()
	if m.file == nil {
		return nil
	}
	return m.file.Close()
}

// File is the mapped GGUF. The tokenizer lives in the same file as the weights,
// and a caller that wants both should not have to open it twice.
func (m *Model) File() *tensors.GGUF { return m.file }

// Vocabulary is how many tokens the model's vocabulary holds.
func (m *Model) Vocabulary() int { return m.W.TokenEmbd.Rows }

// Reset forgets the conversation. The weights stay mapped.
func (m *Model) Reset() { m.cache.Reset() }

// Embed writes one token's embedding. No scale: llama.cpp's graph for this
// architecture records no inp_scaled, and Gemma's square root of the width
// belongs to Gemma.
func Embed(w *Weights, token int32, out []float32) {
	w.TokenEmbd.Row(int(token), out)
	if w.PreHead != nil {
		// The table is stored the way the logit product wants it, rotated and
		// scaled. The input path wants the row itself.
		nn.UnprepareGolem(out, w.PreHead, w.HadGroup)
	}
}

// Forward advances the model by one token and returns the hidden state after
// the final norm. The slice is reused: copy it if it has to outlive the next
// call.
func (m *Model) Forward(token int32, pos int) []float32 {
	return m.ForwardBatch([]int32{token}, pos)[0]
}

// ForwardBatch advances the model by a run of consecutive positions and returns
// one hidden state per token, after the final norm.
//
// The batch exists for one reason: a matrix of weights is read once for the
// whole of it. Generating an answer offers a batch of one and reads a gigabyte
// per token; reading a prompt offers as many positions as it has, and reads the
// same gigabyte for all of them. The arithmetic is identical either way — the
// results of a batch are what the same tokens would have given one at a time,
// to the last bit — and only the memory traffic changes.
func (m *Model) ForwardBatch(tokens []int32, startPos int) [][]float32 {
	places := make([]Place, len(tokens))
	for i := range tokens {
		places[i] = Place{Cache: m.cache, Pos: startPos + i}
	}
	return m.ForwardMixed(tokens, places)
}

// ForwardMixed is the same pass over a batch whose tokens need not belong to
// the same conversation: at says, for each of them, which cache it writes to
// and where. One read of the weights then serves several conversations, which
// is what lets a server answer more than one at a time.
func (m *Model) ForwardMixed(tokens []int32, at []Place) [][]float32 {
	// A pass of the device carries at most so many columns, so a longer prompt
	// is cut into stretches of that width. What each stretch buys is the one
	// thing a batch was ever for: every matrix read once for all of them.
	if m.stack != nil && len(tokens) > m.stack.Columns() {
		width := m.stack.Columns()
		out := make([][]float32, len(tokens))
		for from := 0; from < len(tokens); from += width {
			to := min(from+width, len(tokens))
			hidden := m.ForwardMixed(tokens[from:to], at[from:to])
			for i := range hidden {
				out[from+i] = append([]float32(nil), hidden[i]...)
			}
		}
		return out
	}

	cfg, w := m.Cfg, m.W
	batch := len(tokens)
	m.reserve(batch)

	if m.stack != nil && m.stack.Embedding() {
		ids := m.ids[:batch]
		for t := range tokens {
			ids[t] = tokens[t]
		}
		if err := m.stack.SetTokens(ids); err != nil {
			panic(fmt.Sprintf("qwen: the device refused the identifiers: %v", err))
		}
		m.runStack(nil, at)
		xs := m.stack.Stream().Floats()
		for t := range tokens {
			copy(m.hidden[t], xs[t*cfg.Dim:(t+1)*cfg.Dim])
		}
		return m.hidden[:batch]
	}

	embedded, ok := m.embedded[batch]
	if !ok {
		// Its own batch rather than one from the scratch space: the blocks
		// reuse the width-Dim activations for their norms, and the embedding
		// has to survive until it has been copied into the stream.
		embedded = nn.NewBatch(cfg.Dim, batch)
		embedded.BF16 = w.ActBF16
		m.embedded[batch] = embedded
	}
	nn.InParallel(batch, batch*cfg.Dim*perPosition, func(first, last int) {
		for t := first; t < last; t++ {
			Embed(w, tokens[t], embedded.F[t])
		}
	})

	xs := m.xs[:batch]
	for t := range tokens {
		copy(xs[t], embedded.F[t])
	}

	// A device holding the attention keeps the keys and values itself, and a
	// pass carries at most so many columns; ForwardMixed above has already cut
	// a longer prompt into stretches of that width. gemma/model.go says the
	// same.
	if m.stack != nil {
		m.runStack(xs, at)
		// The card normed it: the last thing the recording does is the
		// model's final norm, in place in the stream.
		for t := range tokens {
			copy(m.hidden[t], xs[t])
		}
		return m.hidden[:batch]
	}

	for i := range cfg.Blocks {
		bc := cfg.Blocks[i]
		ropes := m.scratch.RoPE(bc, at)
		Block(cfg, bc, &w.Blocks[i], ropes, at, m.scratch, xs)
		copy(m.outputs[i], xs[batch-1])
	}

	hidden := m.hidden[:batch]
	for t := range tokens {
		copy(hidden[t], xs[t])
		nn.RMSNormPlain(hidden[t], w.OutputNorm, cfg.Eps)
	}
	calib(-1, "head", hidden)
	return hidden
}

// BlockOutput is what the given block last produced, for the tests that have to
// say which block a divergence began in.
func (m *Model) BlockOutput(block int) []float32 {
	if m.stack != nil {
		return m.stack.BlockOutput(block)
	}
	return m.outputs[block]
}

// Logits scores the whole vocabulary. The head is the input embedding read the
// other way round — this checkpoint ties them — so this reads the largest
// tensor in the file once per token.
func (m *Model) Logits(hidden []float32, out []float32) {
	if len(out) != m.Cfg.Vocab {
		panic(fmt.Sprintf("qwen: logits need %d entries, given %d", m.Cfg.Vocab, len(out)))
	}
	if m.golemHead != nil {
		// The card does the transform as well as the product, so the hidden
		// state goes over as the final norm left it.
		if err := m.golemHead.Logits(hidden, out); err != nil {
			panic(fmt.Sprintf("qwen: the device head failed: %v", err))
		}
		return
	}
	v := m.scratch.Batch(m.Cfg.Dim, 1)
	copy(v.F[0], hidden)
	if m.W.PreHead != nil {
		nn.PrepareGolem(v.F[0], m.W.PreHead, m.W.HadGroup)
	}
	// Rounds to bfloat16 when the head is bfloat16, and builds the Q8_0 form
	// otherwise.
	v.QuantizeColumnRange(0, 0, m.Cfg.Dim)
	if m.head != nil {
		if err := m.head.MatVec(v, out); err != nil {
			panic(fmt.Sprintf("qwen: the device head failed: %v", err))
		}
		return
	}
	// A K-quantized head wants the activation cut in superblocks rather than in
	// blocks of thirty-two.
	v.QuantizeK()
	if m.q6kHead != nil {
		if err := m.q6kHead.MatVec(v, 0, out); err != nil {
			panic(fmt.Sprintf("qwen: the device head failed: %v", err))
		}
		return
	}
	m.W.TokenEmbd.MatVec(v, out)
}

// LogitsBatch scores several hidden states in one read of the head, which is
// what several conversations drawing at once need: the head is the largest
// matrix in the model and reading it once per conversation is what reading it
// once per token was before batches existed.
func (m *Model) LogitsBatch(hidden [][]float32, out [][]float32) {
	for _, o := range out {
		if len(o) != m.Cfg.Vocab {
			panic(fmt.Sprintf("qwen: logits need %d entries, given %d", m.Cfg.Vocab, len(o)))
		}
	}
	if m.head != nil || m.golemHead != nil || m.q6kHead != nil {
		for i := range hidden {
			m.Logits(hidden[i], out[i])
		}
		return
	}
	m.reserve(len(hidden))
	v := m.scratch.Batch(m.Cfg.Dim, len(hidden))
	for i := range hidden {
		copy(v.F[i], hidden[i])
		if m.W.PreHead != nil {
			nn.PrepareGolem(v.F[i], m.W.PreHead, m.W.HadGroup)
		}
		v.QuantizeColumnRange(i, 0, m.Cfg.Dim)
	}
	v.QuantizeK()
	m.W.TokenEmbd.MatVecBatch(v, out)
}
