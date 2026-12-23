package qwen4

// The card's half of the model: everything but the n-gram gather and the
// token embedding runs in one vk.QwenPipeline submission a pass, and the
// logit head is a vk.QuantHead beside it on the same device.

import (
	"fmt"
	"os"
	"runtime/debug"
	"sync"
	"sync/atomic"
	"time"

	"github.com/ThiraSoft/golem/nn"
	"github.com/ThiraSoft/golem/qwen35"
	"github.com/ThiraSoft/golem/vk"
)

func (m *Model) UseVulkanHead() error {
	if m.gpuHead != nil {
		return nil
	}
	d, err := vk.Open()
	if err != nil {
		return err
	}
	h, err := vk.NewQuantHead(d, m.head.Quant, m.head.Data, m.head.Rows, m.head.Cols)
	if err != nil {
		d.Close()
		return err
	}
	m.device = d
	m.gpuHead = h
	return nil
}

// floats is a matrix's rows in float32, for the two small projections the
// pipeline reads in floats whatever the checkpoint stores them in.
func floats(w nn.Matrix) []float32 {
	out := make([]float32, w.Rows*w.Cols)
	for r := 0; r < w.Rows; r++ {
		w.Row(r, out[r*w.Cols:(r+1)*w.Cols])
	}
	return out
}

func floatBytes(w nn.Matrix) []byte { return vk.FloatBytes(floats(w)) }

func vkMixer(x mixer) vk.Qwen4Mixer {
	return vk.Qwen4Mixer{Gain: x.norm, Down: x.down.Data, DownQ: x.down.Quant, DownRows: x.down.Rows,
		Up: x.up.Data, UpQ: x.up.Quant}
}

// passWidth is the widest pass the pipeline is built for. A prompt is read in
// passes of this many positions; the scratch is this wide.
const passWidth = 512

func (m *Model) UseVulkanStack() error {
	if m.pipe != nil {
		return nil
	}
	if err := m.UseVulkanHead(); err != nil {
		return err
	}
	cfg := m.cfg
	shape := vk.QwenShape{
		Dim: cfg.Dim, FFN: 512, MaxContext: m.SlotContext(), Slots: len(m.slots),
		Heads: 16, KVHeads: 2, HeadDim: 256, RoPEDims: 64,
		RoPESections: [4]int(cfg.RoPESections),
		ConvDim:      8192, Inner: 4096, Rank: 32, StateSize: 128, Groups: 16,
		Eps: cfg.Eps, SigmoidGate: true, PassWidth: passWidth,
		// A draft needs the delta nets' state copied aside, to undo it.
		Snapshots: m.drafts(), Drafts: m.draftDepth(),
		Checkpoints: m.checkpoints,
		Qwen4: &vk.Qwen4Shape{Streams: 4, Rank: 256, Experts: 256, Used: 8,
			ExpertFFN: 512, SharedFFN: 512, PLEBlock: 1},
	}
	for _, bc := range cfg.Blocks {
		if bc.Type == qwen35.BlockFullAttn {
			shape.RoPEBase = float32(bc.RoPEBase)
			break
		}
	}
	pipe, err := vk.NewQwenPipeline(m.device, shape)
	if err != nil {
		return fmt.Errorf("qwen4: cannot create the GPU pipeline: %w", err)
	}
	fail := func(err error) error {
		pipe.Close()
		return err
	}
	isSSM := make([]bool, len(m.blocks))
	for i := range m.blocks {
		isSSM[i] = cfg.Blocks[i].Type == qwen35.BlockSSM
	}
	pipe.SetQwen4Layout(isSSM)
	for i := range m.blocks {
		b := &m.blocks[i]
		w := &b.attention
		if isSSM[i] {
			err = pipe.AddSSMBlock(i, vk.QwenSSMData{
				WQKV: w.QKV.Data, QKV: w.QKV.Quant,
				WGate: w.AttnGate.Data, Gate: w.AttnGate.Quant,
				WAlpha: floatBytes(w.SSMAlpha), WBeta: floatBytes(w.SSMBeta),
				WOut: w.SSMOut.Data, Out: w.SSMOut.Quant,
				ConvWeight: w.Conv1D, SSMA: w.SSMA, SSMDtBias: w.SSMDtBias, SSMNorm: w.SSMNorm,
			})
		} else {
			err = addAttention(pipe, i, b)
		}
		if err != nil {
			return fail(fmt.Errorf("qwen4: block %d mixer: %w", i, err))
		}
		if err := pipe.SetQwen4Mixers(i, vkMixer(b.beforeAttn), vkMixer(b.beforeFFN)); err != nil {
			return fail(fmt.Errorf("qwen4: block %d mixers: %w", i, err))
		}
	}
	// The prediction block sits at the trunk's length; its mixture is
	// planned and added with the trunk's, below.
	mixtures := m.blocks
	if m.drafts() {
		b := &m.mtp.block
		i := len(m.blocks)
		if err := addAttention(pipe, i, b); err != nil {
			return fail(fmt.Errorf("qwen4: prediction block: %w", err))
		}
		if err := pipe.SetQwen4Mixers(i, vkMixer(b.beforeAttn), vkMixer(b.beforeFFN)); err != nil {
			return fail(fmt.Errorf("qwen4: prediction block mixers: %w", err))
		}
		if err := pipe.SetQwen4MTP(vk.Qwen4MTP{EH: m.mtp.eh.Data, EHQ: m.mtp.eh.Quant,
			ENorm: m.mtp.enorm, HNorm: m.mtp.hnorm, Head: vkMixer(m.mtp.head)}); err != nil {
			return fail(fmt.Errorf("qwen4: prediction block: %w", err))
		}
		// The model's head read once more behind the block, from the same
		// weights, so that a guess is one recording and one integer back;
		// see vk/draft_head.go.
		weights, _ := m.gpuHead.Table()
		if err := pipe.AddSharedDraftHead(weights, m.head.Quant, m.head.Rows, m.head.Cols); err != nil {
			return fail(fmt.Errorf("qwen4: draft head: %w", err))
		}
		mixtures = append(mixtures[:len(mixtures):len(mixtures)], *b)
	}
	if err := pipe.SetQwen4Head(vkMixer(m.final)); err != nil {
		return fail(fmt.Errorf("qwen4: head mixer: %w", err))
	}
	if err := pipe.SetQwen4PLE(vk.Qwen4PLE{Key: m.ple.key.Data, Value: m.ple.value.Data,
		KeyQ: m.ple.key.Quant, ValueQ: m.ple.value.Quant,
		KeyNorm: m.ple.keyNorm, QueryNorm: m.ple.queryNorm, ConvNorm: m.ple.convNorm, ConvTaps: m.ple.conv}); err != nil {
		return fail(fmt.Errorf("qwen4: per-layer embedding: %w", err))
	}
	// The mixtures last: they take whatever the card has left, and what does
	// not fit is cached there and read from the file.
	sizes := make([][3]int, len(mixtures))
	for i := range mixtures {
		e := mixtures[i].experts[0]
		for k, w := range []nn.Matrix{e.gate, e.up, e.down} {
			n, err := vk.RoutedExpertBytes(w.Quant, w.Data, w.Rows, w.Cols)
			if err != nil {
				return fail(fmt.Errorf("qwen4: block %d: %w", i, err))
			}
			sizes[i][k] = n
		}
	}
	if err := pipe.PlanQwen4Experts(sizes); err != nil {
		return fail(err)
	}
	for i := range mixtures {
		b := &mixtures[i]
		gate, up, down := stack(b.experts, 0), stack(b.experts, 1), stack(b.experts, 2)
		var files [3]vk.ExpertFile
		for k, st := range []nn.Matrix{gate, up, down} {
			if f, off, ok := m.file.FileOf(st.Data); ok {
				files[k] = vk.ExpertFile{File: f, Offset: off}
			}
		}
		if err := pipe.AddQwen4FFN(i, vk.Qwen4FFN{
			Files:  files,
			Router: floats(b.router), SharedGate: floats(b.sharedGate),
			Gate: b.shared.gate.Data, Up: b.shared.up.Data, Down: b.shared.down.Data,
			GateQ: b.shared.gate.Quant, UpQ: b.shared.up.Quant, DownQ: b.shared.down.Quant,
			GateExps: gate.Data, UpExps: up.Data, DownExps: down.Data,
			GateExpsQ: gate.Quant, UpExpsQ: up.Quant, DownExpsQ: down.Quant,
		}); err != nil {
			return fail(fmt.Errorf("qwen4: block %d mixture: %w", i, err))
		}
	}
	if os.Getenv("GOLEM_QWEN4_VERBOSE") != "" {
		fmt.Fprintf(os.Stderr, "qwen4: %d of %d blocks keep their experts on the card\n", pipe.ResidentExperts(), len(m.blocks))
	}
	m.pipe = pipe
	m.releaseUploaded()
	pipe.PreloadQwen4()
	return nil
}

// releaseUploaded gives back the memory the mapped pages of everything now on
// the card hold. On a machine whose memory is smaller than the model, the page
// cache is what serves the expert cache's misses, and every gigabyte of
// weights it keeps for nothing is a gigabyte of experts read from the disk
// instead. The token embedding, the n-gram table and the stacks still read
// from the file stay.
func (m *Model) releaseUploaded() {
	var done []nn.Matrix
	for i := range m.blocks {
		b := &m.blocks[i]
		w := &b.attention
		done = append(done, w.QKV, w.AttnGate, w.SSMAlpha, w.SSMBeta, w.SSMOut, w.Q, w.K, w.V, w.O,
			b.beforeAttn.down, b.beforeAttn.up, b.beforeFFN.down, b.beforeFFN.up,
			b.router, b.shared.gate, b.shared.up, b.shared.down, b.indexQ, b.indexK)
		if m.pipe.BlockResident(i) {
			done = append(done, stack(b.experts, 0), stack(b.experts, 1), stack(b.experts, 2))
		}
	}
	done = append(done, m.head, m.final.down, m.final.up, m.ple.key, m.ple.value)
	if m.drafts() {
		b := &m.mtp.block
		w := &b.attention
		done = append(done, w.Q, w.K, w.V, w.O, b.beforeAttn.down, b.beforeAttn.up, b.beforeFFN.down, b.beforeFFN.up,
			b.router, b.shared.gate, b.shared.up, b.shared.down, b.indexQ, b.indexK,
			stack(b.experts, 0), stack(b.experts, 1), stack(b.experts, 2),
			m.mtp.eh, m.mtp.head.down, m.mtp.head.up)
	}
	for _, w := range done {
		if len(w.Data) > 0 {
			// A no-op for bytes of another file: the prediction block's
			// own, when it came apart, is released through that one.
			m.file.Release(w.Data)
			if m.mtpFile != nil {
				m.mtpFile.Release(w.Data)
			}
		}
	}
	debug.FreeOSMemory()
}

// addAttention puts block b's attention and indexer on the card at index i.
func addAttention(pipe *vk.QwenPipeline, i int, b *block) error {
	w := &b.attention
	err := pipe.AddAttnBlock(i, vk.QwenAttnData{
		WQ: w.Q.Data, WK: w.K.Data, WV: w.V.Data, WO: w.O.Data,
		QNorm: w.QNorm, KNorm: w.KNorm,
		Formats: vk.BlockFormats{Q: w.Q.Quant, K: w.K.Quant, V: w.V.Quant, O: w.O.Quant},
	})
	if err != nil {
		return err
	}
	if !vk.IndexQuantOK(b.indexK.Quant) || !vk.IndexQuantOK(b.indexQ.Quant) {
		return fmt.Errorf("indexer is %v and %v, the card reads BF16", b.indexK.Quant, b.indexQ.Quant)
	}
	return pipe.SetQwen4Indexer(i, vk.Qwen4Indexer{K: b.indexK.Data, Q: b.indexQ.Data,
		KNorm: b.indexKNorm, QNorm: b.indexQNorm})
}

// drafts says whether the card carries the prediction block: the file has
// one and nobody said not to.
func (m *Model) drafts() bool { return m.mtp != nil && !m.noDraft }

// SkipDraftBlock says this model will not draft, so the card leaves the
// prediction block, its 550 MB of experts and the pass's run of it out.
func (m *Model) SkipDraftBlock() { m.noDraft = true }

// stack is one of the three routed stacks of a block as the file holds it,
// every expert's rows one after another. expertBank cut it into experts; the
// slices are views of one tensor, so the first one's start and the last one's
// end are the whole of it.
func stack(experts []expert, which int) nn.Matrix {
	pick := func(e expert) nn.Matrix { return [3]nn.Matrix{e.gate, e.up, e.down}[which] }
	first, last := pick(experts[0]), pick(experts[len(experts)-1])
	n := len(first.Data) * len(experts)
	out := first
	out.Data = first.Data[:n:n]
	out.Rows = first.Rows * len(experts)
	_ = last
	return out
}

// forwardCard runs ids through the card from pos, in passes of passWidth.
func (m *Model) forwardCard(ids []int32, slot int, pos int) [][]float32 {
	return m.forwardPass(ids, nil, nil, slot, pos, false)
}

// forwardPass is forwardCard, and with speculative set a pass of one
// committed token and its drafts that RestoreStateAt can undo. rows, when it
// is not nil, holds a picture's row where a position has one, and grid that
// row's place as qwen35.Prompt.Places gives it.
func (m *Model) forwardPass(ids []int32, rows [][]float32, grid [][3]int, slot int, pos int, speculative bool) [][]float32 {
	s := &m.slots[slot]
	if err := m.pipe.UseSlot(slot); err != nil {
		panic(err)
	}
	if pos != len(s.tokens) {
		panic("qwen4: the card's state is not at this position")
	}
	if pos == 0 {
		if err := m.pipe.ResetState(); err != nil {
			panic(err)
		}
	}
	out := make([][]float32, 0, len(ids))
	width := m.pipe.CacheWidth()
	for from := 0; from < len(ids); from += width {
		to := min(from+width, len(ids))
		xs := make([][]float32, to-from)
		ples := make([][]float32, to-from)
		places := make([]vk.QwenPlace, to-from)
		base := len(s.tokens)
		s.tokens = append(s.tokens, ids[from:to]...)
		for c := range places {
			at := qwen35.Place{}
			if rows != nil && rows[from+c] != nil {
				at = s.axes.picture(pos+from+c, grid[from+c])
				s.tokens[base+c] = m.imageToken
			} else {
				at = s.axes.text(pos + from + c)
			}
			places[c] = vk.QwenPlace{Pos: at.Pos, T: at.T, H: at.H, W: at.W}
		}
		// The n-gram table is ten gibibytes mapped from the file, and a
		// token reads a few rows of it at random: mostly page faults to the
		// disk. One after another they were seconds of a long prompt, so the
		// columns look theirs up side by side and the disk gets a queue.
		var wg sync.WaitGroup
		next := atomic.Int64{}
		for range min(16, to-from) {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for {
					c := int(next.Add(1) - 1)
					if c >= to-from {
						return
					}
					id := s.tokens[base+c]
					xs[c] = make([]float32, m.cfg.Dim)
					if rows != nil && rows[from+c] != nil {
						copy(xs[c], rows[from+c])
					} else {
						m.embedding.Row(int(id), xs[c])
					}
					ples[c] = make([]float32, m.ngram.Width())
					m.ngram.Lookup(id, s.tokens[:base+c], ples[c])
				}
			}()
		}
		wg.Wait()
		var h [][]float32
		var err error
		if speculative {
			h, err = m.pipe.ForwardQwen4Speculative(xs, ples, places)
		} else {
			h, err = m.pipe.ForwardQwen4(xs, ples, places, nil)
		}
		if err != nil {
			panic(err)
		}
		for _, v := range h {
			out = append(out, append([]float32(nil), v...))
		}
	}
	return out
}

// WaitPreload waits for the experts' reading into the page cache that the
// card's setup started, and answers what it read and how long it took.
func (m *Model) WaitPreload() (int64, time.Duration) {
	if m.pipe == nil {
		return 0, 0
	}
	return m.pipe.WaitQwen4Preload()
}

func (m *Model) VulkanHead() bool  { return m.gpuHead != nil }
func (m *Model) VulkanStack() bool { return m.pipe != nil }

func (m *Model) Close() error {
	// The tower before the device it is on.
	m.CloseEyes()
	if m.pipe != nil {
		m.pipe.Close()
		m.pipe = nil
	}
	if m.gpuHead != nil {
		m.gpuHead.Close()
		m.gpuHead = nil
	}
	if m.device != nil {
		m.device.Close()
		m.device = nil
	}
	if m.mtpFile != nil {
		m.mtpFile.Close()
	}
	return m.file.Close()
}

// Times is the card's and the cache's host side's share of every pass so far.
func (m *Model) Times() (card, host time.Duration) {
	if m.pipe == nil {
		return 0, 0
	}
	return m.pipe.Qwen4Times()
}

// Hits is the expert cache's hits and picks so far.
func (m *Model) Hits() (hits, picks int) {
	if m.pipe == nil {
		return 0, 0
	}
	return m.pipe.ExpertHits()
}

// ProfileToken runs one token at pos with the card's timeline on, and
// answers the report, summed by label.
func (m *Model) ProfileToken(id int32, pos int) (string, error) {
	tl, err := m.pipe.NewTimeline()
	if err != nil {
		return "", err
	}
	defer tl.Close()
	m.pipe.Profile(tl)
	start := time.Now()
	m.ForwardBatch([]int32{id}, pos)
	took := time.Since(start)
	m.pipe.Profile(nil)
	return tl.Report(took)
}

// CheckCache holds the first blocks' expert caches on the card to the experts
// the host believes they hold, for tests.
func (m *Model) CheckCache(blocks int) (int, error) {
	if m.pipe == nil {
		return 0, nil
	}
	return m.pipe.CheckQwen4Slots(blocks)
}

// SetCheckpoints asks for n copies of the delta nets' state per conversation,
// kept aside so that a prompt parting from what a slot holds starts from the
// latest copy it shares rather than from nothing. It must be called before
// UseVulkanStack.
func (m *Model) SetCheckpoints(n int) { m.checkpoints = max(n, 0) }

// Checkpoints is how many copies a slot may keep, which is none off the card.
func (m *Model) Checkpoints() int {
	if m.pipe == nil {
		return 0
	}
	return m.pipe.Checkpoints()
}

// CheckpointAlign is the multiple of positions a copy can be taken at. The
// indexer pools a pool's four raw keys when its last position is read, from a
// ring the slot overwrites as it goes on: a copy taken inside a pool would
// come back to raw keys that are no longer there.
func (m *Model) CheckpointAlign() int { return 4 }

// SaveCheckpoint keeps the state of the slot in use as its checkpoint k, and
// how many tokens it has read.
func (m *Model) SaveCheckpoint(k int) error {
	if n := len(m.slots[m.active].tokens); n%m.CheckpointAlign() != 0 {
		return fmt.Errorf("qwen4: a checkpoint after %d tokens is inside a pool of four", n)
	}
	if err := m.pipe.UseSlot(m.active); err != nil {
		return err
	}
	if err := m.pipe.SaveCheckpoint(k); err != nil {
		return err
	}
	if err := m.pipe.SaveQwen4History(k, len(m.slots[m.active].tokens)); err != nil {
		return err
	}
	if m.ckLen == nil {
		m.ckLen = make([][]int, len(m.slots))
		m.ckAxes = make([][]axes, len(m.slots))
	}
	if m.ckLen[m.active] == nil {
		m.ckLen[m.active] = make([]int, m.pipe.Checkpoints())
		m.ckAxes[m.active] = make([]axes, m.pipe.Checkpoints())
	}
	m.ckLen[m.active][k] = len(m.slots[m.active].tokens)
	m.ckAxes[m.active][k] = m.slots[m.active].axes
	return nil
}

// RestoreCheckpoint puts the slot in use back to its checkpoint k: the delta
// nets' state, the rows of the per-layer embedding's ring its convolution
// reads back, and the tokens the n-gram embedding looks back over. The
// attentions need nothing, their caches are indexed by position. The row the
// prediction block reads beside the next token is not in the copy and is
// cleared, as a new conversation starts it: a draft or two may be lost, never
// a token of the answer.
func (m *Model) RestoreCheckpoint(k int) error {
	if m.ckLen == nil || m.ckLen[m.active] == nil {
		return fmt.Errorf("qwen4: slot %d has no checkpoint %d", m.active, k)
	}
	n := m.ckLen[m.active][k]
	s := &m.slots[m.active]
	if n <= 0 || n > len(s.tokens) {
		return fmt.Errorf("qwen4: checkpoint %d stands after %d tokens, the slot holds %d", k, n, len(s.tokens))
	}
	if err := m.pipe.UseSlot(m.active); err != nil {
		return err
	}
	if err := m.pipe.RestoreCheckpoint(k); err != nil {
		return err
	}
	if err := m.pipe.RestoreQwen4History(k, n); err != nil {
		return err
	}
	if err := m.pipe.ResetQwen4Prev(); err != nil {
		return err
	}
	s.tokens = s.tokens[:n]
	s.axes = m.ckAxes[m.active][k]
	return nil
}
