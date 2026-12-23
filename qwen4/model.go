package qwen4

import (
	"fmt"
	"github.com/ThiraSoft/golem/nn"
	"github.com/ThiraSoft/golem/qwen35"
	"github.com/ThiraSoft/golem/tensors"
	"github.com/ThiraSoft/golem/vk"
	"slices"
)

type sequence struct {
	cache      *qwen35.Cache
	index      []indexCache
	tokens     []int32
	pleHistory [][]float32
	axes       qwen35.Axes
}
type Model struct {
	// Eyes is the projector, once one is opened: the tower is Qwen3.8's.
	qwen35.Eyes

	file            *tensors.GGUF
	device          *vk.Device
	gpuHead         *vk.QuantHead
	pipe            *vk.QwenPipeline
	cfg             qwen35.Config
	blocks          []block
	embedding, head nn.Matrix
	final           mixer
	ngram           *NGramEmbedding
	ple             pleWeights
	scratch         *qwen35.Scratch
	rope            nn.RoPETable
	slots           []sequence
	active, total   int

	// mtp is the prediction block (blk.40), nil when the file has none.
	// noDraft says the card should not carry it; see SkipDraftBlock.
	mtp     *mtpWeights
	mtpFile *tensors.GGUF // the block's own file, when it came apart
	noDraft bool
	depth   int

	// checkpoints is how many state copies a slot was asked to keep, and
	// ckLen, slot by slot, how many tokens each copy was taken after; see
	// SetCheckpoints.
	checkpoints int
	ckLen       [][]int

	// imageToken is what a picture's row counts as in the n-grams.
	imageToken int32
}

// mtpWeights is the prediction block: an ordinary attention block behind a
// front of its own, and a head mixer of its own. vk/qwen4_mtp.go says how it
// runs.
type mtpWeights struct {
	block        block
	eh           nn.Matrix
	enorm, hnorm []float32
	head         mixer
}

func New(g *tensors.GGUF, context int) (*Model, error) {
	l := loader{g: g}
	m := &Model{file: g}
	// The implemented trunk is the published 35B-A3B geometry. Reject a
	// different router or cache layout before interpreting its weights.
	for key, want := range map[string]uint32{
		"embedding_length":             2048,
		"expert_count":                 256,
		"expert_used_count":            8,
		"hyper_connection.count":       4,
		"hyper_connection.low_rank":    256,
		"ssm.group_count":              16,
		"ssm.state_size":               128,
		"ssm.inner_size":               4096,
		"ssm.time_step_rank":           32,
		"ssm.conv_kernel":              4,
		"attention.head_count":         16,
		"attention.head_count_kv":      2,
		"attention.key_length":         256,
		"attention.indexer.key_length": 128,
		"attention.indexer.head_count": 4,
		"attention.indexer.top_k":      2048,
		"rope.dimension_count":         64,
		"ple.conv_kernel":              4,
	} {
		v, e := g.Uint32("qwen4exp." + key)
		if e != nil || v != want {
			return nil, fmt.Errorf("qwen4: expected %s=%d", key, want)
		}
	}
	// The trunk is forty blocks. Unsloth's dynamic quants carry the
	// prediction block as a forty-first in the same file; the plain ones
	// publish it apart (mtp-*.gguf, OpenMTP).
	blocks, err := g.Uint32("qwen4exp.block_count")
	if err != nil || (blocks != 40 && blocks != 41) {
		return nil, fmt.Errorf("qwen4: expected block_count=40 or 41")
	}
	if blocks == 41 {
		if v, e := g.Uint32("qwen4exp.nextn_predict_layers"); e != nil || v != 1 {
			return nil, fmt.Errorf("qwen4: 41 blocks and no single prediction block")
		}
	}
	maxCtx, err := g.Uint32("qwen4exp.context_length")
	if err != nil {
		return nil, err
	}
	if context <= 0 {
		context = min(int(maxCtx), 4096)
	}
	m.total = min(context, int(maxCtx))
	eps, err := g.Float32("qwen4exp.attention.layer_norm_rms_epsilon")
	if err != nil {
		return nil, err
	}
	base, err := g.Float32("qwen4exp.rope.freq_base")
	if err != nil {
		return nil, err
	}
	layers, err := g.BoolSlice("qwen4exp.attention.recurrent_layers")
	if err != nil || len(layers) != int(blocks) {
		return nil, fmt.Errorf("qwen4: invalid recurrent layer table")
	}
	ratios, err := g.Uint32Slice("qwen4exp.attention.compress_ratios")
	if err != nil || len(ratios) != int(blocks) {
		return nil, fmt.Errorf("qwen4: invalid compression ratios")
	}
	m.ngram, err = LoadNGramEmbedding(g)
	if err != nil {
		return nil, err
	}
	// A picture's rows are no tokens, and the n-grams that hold them hash the
	// identifier the file names, or the end of text when it names none:
	// llama.cpp's llm_graph_input_ple.
	m.imageToken = m.ngram.eos
	if id, err := g.Uint32("qwen4exp.ple.image_token_id"); err == nil && id != 0 {
		m.imageToken = int32(id)
	}
	pleLayers, err := g.Uint32Slice("qwen4exp.ple.layers")
	if err != nil || !slices.Equal(pleLayers, []uint32{1}) || m.ngram.Width() != 2048 || len(m.ngram.multipliers) != 3 {
		return nil, fmt.Errorf("qwen4: unsupported per-layer embedding geometry")
	}
	sections, err := g.Uint32Slice("qwen4exp.rope.dimension_sections")
	if err != nil || !slices.Equal(sections, []uint32{11, 11, 10, 0}) {
		return nil, fmt.Errorf("qwen4: unsupported rope sections")
	}
	m.cfg = qwen35.Config{Dim: 2048, Eps: eps, MaxContext: m.total, RoPESections: nn.Sections{11, 11, 10, 0}}
	t, err := g.Get("token_embd.weight")
	if err != nil || len(t.Shape) != 2 {
		return nil, fmt.Errorf("qwen4: missing embedding matrix")
	}
	m.cfg.Vocab = t.Shape[1]
	m.embedding = l.matrix("token_embd.weight", 2048, m.cfg.Vocab)
	m.head = l.matrix("output.weight", 2048, m.cfg.Vocab)
	m.final = l.mixer("output_hc_", true)
	p := "blk.1.ple_"
	m.ple = pleWeights{
		key:       l.matrix(p+"key.weight", 2048, 8192),
		value:     l.matrix(p+"value.weight", 2048, 2048),
		keyNorm:   l.vector(p+"norm_key.weight", 8192),
		queryNorm: l.vector(p+"norm_query.weight", 8192),
		convNorm:  l.vector(p+"norm_conv.weight", 8192),
		conv:      l.vector(p+"conv1d.weight", 4, 8192),
	}
	for i, recurrent := range layers[:40] {
		bc := qwen35.BlockConfig{Index: i, FFN: 512}
		if recurrent {
			bc.Type = qwen35.BlockSSM
			bc.SSMConvKernel = 4
			bc.SSMGroupCount = 16
			bc.SSMStateSize = 128
			bc.SSMTimeStepRank = 32
			bc.SSMInnerSize = 4096
			bc.SigmoidGate = true
		} else {
			if ratios[i] != 4 {
				return nil, fmt.Errorf("qwen4: unsupported compression in layer %d", i)
			}
			bc.Type = qwen35.BlockFullAttn
			bc.Heads = 16
			bc.KVHeads = 2
			bc.HeadDim = 256
			bc.RoPEBase = float64(base)
			bc.RoPEDims = 64
		}
		m.blocks = append(m.blocks, l.block(i, recurrent))
		if l.err != nil {
			return nil, l.err
		}
		m.cfg.Blocks = append(m.cfg.Blocks, bc)
	}
	if blocks == 41 {
		if m.mtp, err = loadMTP(&l); err != nil {
			return nil, err
		}
	}
	m.scratch = qwen35.NewScratch(&m.cfg)
	return m, m.SetSlots(1)
}

// loadMTP reads the prediction block, blk.40, from l's file.
func loadMTP(l *loader) (*mtpWeights, error) {
	if _, err := l.g.Get("blk.40.nextn.eh_proj.weight"); err != nil {
		return nil, fmt.Errorf("qwen4: no prediction block (blk.40.nextn) in the file")
	}
	w := &mtpWeights{block: l.block(40, false)}
	w.eh = l.matrix("blk.40.nextn.eh_proj.weight", 4096, 2048)
	w.enorm = l.vector("blk.40.nextn.enorm.weight", 2048)
	w.hnorm = l.vector("blk.40.nextn.hnorm.weight", 8192)
	w.head = l.mixer("blk.40.nextn.hc_head_", true)
	if l.err != nil {
		return nil, l.err
	}
	return w, nil
}

// OpenMTP reads the prediction block from a file of its own, the form the
// plain quants publish it in (mtp-Qwen4-35B-A3B-Q8_0.gguf beside the model).
// It has to come before the card is set up, and replaces a block the model's
// own file carried.
func (m *Model) OpenMTP(path string) error {
	if m.pipe != nil {
		return fmt.Errorf("qwen4: the prediction block is opened before the card is set up")
	}
	g, err := tensors.OpenGGUFModel(path)
	if err != nil {
		return err
	}
	if a, err := g.String("general.architecture"); err != nil || a != "qwen4exp" {
		g.Close()
		return fmt.Errorf("qwen4: %s is not a qwen4exp file", path)
	}
	w, err := loadMTP(&loader{g: g})
	if err != nil {
		g.Close()
		return fmt.Errorf("qwen4: %s: %w", path, err)
	}
	if m.mtpFile != nil {
		m.mtpFile.Close()
	}
	m.mtp, m.mtpFile = w, g
	return nil
}

func (m *Model) SetSlots(n int) error {
	if m.pipe != nil {
		return fmt.Errorf("qwen4: the slots are set before the card is")
	}
	if n <= 0 || n > m.total {
		return fmt.Errorf("qwen4: invalid slot count %d", n)
	}
	m.cfg.MaxContext = m.total / n
	m.slots = make([]sequence, n)
	m.active = 0
	return nil
}
func (m *Model) UseSlot(i int)    { m.active = i }
func (m *Model) Slot() int        { return m.active }
func (m *Model) Slots() int       { return len(m.slots) }
func (m *Model) SlotContext() int { return m.cfg.MaxContext }
func (m *Model) Reset()           { m.slots[m.active] = sequence{} }

// step runs one position on the processor. row, when it is not nil, is a
// picture's and stands in for the token's embedding.
func (m *Model) step(id int32, row []float32, at qwen35.Place, s *sequence) []float32 {
	pos := at.Pos
	if pos != len(s.tokens) || pos >= m.cfg.MaxContext {
		panic("qwen4: invalid recurrent cache position")
	}
	if s.cache == nil {
		cfg := m.cfg
		cfg.MaxContext = 0 // Grow full-attention caches with the conversation.
		s.cache = qwen35.NewCache(&cfg)
		s.pleHistory = make([][]float32, 10)
		s.index = make([]indexCache, len(m.blocks))
	}
	res := make([]float32, 8192)
	if row != nil {
		copy(res, row)
		id = m.imageToken
	} else {
		m.embedding.Row(int(id), res[:2048])
	}
	for i := 1; i < 4; i++ {
		copy(res[i*2048:], res[:2048])
	}
	emb := make([]float32, m.ngram.Width())
	m.ngram.Lookup(id, s.tokens, emb)
	s.tokens = append(s.tokens, id)
	out := make([]float32, 2048)
	for i := range m.blocks {
		b := &m.blocks[i]
		bc := m.cfg.Blocks[i]
		if i == 1 {
			m.ple.apply(res, emb, s.pleHistory, pos, m.cfg.Eps)
		}
		x, inject := b.beforeAttn.mix(res, m.cfg.Eps)
		m.scratch.SetInput(x)
		if bc.Type == qwen35.BlockSSM {
			qwen35.ForwardSSMToken(&m.cfg, bc, &b.attention, &s.cache.Blocks[i], x, out, m.scratch)
		} else {
			cache := &s.cache.Blocks[i]
			stride := bc.KVHeads * bc.HeadDim
			cache.HalfKeys = extendKV(cache.HalfKeys, stride)
			cache.HalfValues = extendKV(cache.HalfValues, stride)
			sel := b.selectPositions(&s.index[i], x, pos, [4]int{at.T, at.H, at.W, 0}, m.cfg.Eps, &m.rope, bc.RoPEBase, m.cfg.RoPESections)
			qwen35.ForwardSelectedAttnToken(&m.cfg, bc, &b.attention, &s.cache.Blocks[i], &m.rope, at, out, m.scratch, sel)
		}
		combine(res, out, inject)
		x, inject = b.beforeFFN.mix(res, m.cfg.Eps)
		combine(res, m.ffn(i, x), inject)
	}
	x, _ := m.final.mix(res, m.cfg.Eps)
	return x
}
func (m *Model) ForwardBatch(ids []int32, pos int) [][]float32 {
	if m.pipe != nil {
		return m.forwardCard(ids, m.active, pos)
	}
	out := make([][]float32, len(ids))
	s := &m.slots[m.active]
	for j, id := range ids {
		out[j] = m.step(id, nil, s.axes.Text(m.active, pos+j), s)
	}
	return out
}
func (m *Model) ForwardSlots(ids []int32, slots, positions []int) [][]float32 {
	out := make([][]float32, len(ids))
	if m.pipe != nil {
		// A column at a time read a prompt at a tenth of ForwardBatch's rate:
		// each stretch of one slot's consecutive positions goes in one pass.
		for _, r := range slotRuns(slots, positions) {
			copy(out[r[0]:r[1]], m.forwardCard(ids[r[0]:r[1]], slots[r[0]], positions[r[0]]))
		}
		return out
	}
	for j, id := range ids {
		s := &m.slots[slots[j]]
		out[j] = m.step(id, nil, s.axes.Text(slots[j], positions[j]), s)
	}
	return out
}

// slotRuns cuts a batch into stretches [from, to) of one slot at consecutive
// positions, in order.
func slotRuns(slots, positions []int) [][2]int {
	var runs [][2]int
	for from := 0; from < len(slots); {
		to := from + 1
		for to < len(slots) && slots[to] == slots[from] && positions[to] == positions[to-1]+1 {
			to++
		}
		runs = append(runs, [2]int{from, to})
		from = to
	}
	return runs
}

func (m *Model) Logits(x, out []float32) {
	if m.gpuHead == nil {
		copy(out, project(m.head, x))
		return
	}
	batch := nn.NewBatch(len(x), 1)
	batch.F[0] = x
	m.gpuHead.Prepare(batch)
	if err := m.gpuHead.MatVec(batch, 0, out); err != nil {
		panic(err)
	}
}

// LogitsBatch reads the head once for every column on the card.
func (m *Model) LogitsBatch(xs, outs [][]float32) {
	if m.gpuHead == nil || len(xs) == 1 {
		for i, x := range xs {
			m.Logits(x, outs[i])
		}
		return
	}
	bs := make([]*nn.Batch, len(xs))
	for i, x := range xs {
		bs[i] = nn.NewBatch(len(x), 1)
		bs[i].F[0] = x
		m.gpuHead.Prepare(bs[i])
	}
	if err := m.gpuHead.MatVecs(bs, outs); err != nil {
		panic(err)
	}
}

// Attention overwrites every newly exposed cell before it reads it.
func extendKV(cache []uint16, stride int) []uint16 {
	return slices.Grow(cache, stride)[:len(cache)+stride]
}
