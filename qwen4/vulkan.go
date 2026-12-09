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
		Qwen4: &vk.Qwen4Shape{Streams: 4, Rank: 256, Experts: 256, Used: 8,
			ExpertFFN: 512, SharedFFN: 512, PLEBlock: 1},
	}
	for _, bc := range cfg.Blocks {
		if bc.Type == qwen35.BlockFullAttn {
			shape.RoPEBase = float32(bc.RoPEBase)
			break
		}
	}
	if m.total > denseLimit {
		// The indexer is not on the card yet, and past this many positions it
		// is what decides which ones an attention reads.
		return fmt.Errorf("qwen4: the card path reads at most %d positions until its indexer lands, asked for %d", denseLimit, m.total)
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
			err = pipe.AddAttnBlock(i, vk.QwenAttnData{
				WQ: w.Q.Data, WK: w.K.Data, WV: w.V.Data, WO: w.O.Data,
				QNorm: w.QNorm, KNorm: w.KNorm,
				Formats: vk.BlockFormats{Q: w.Q.Quant, K: w.K.Quant, V: w.V.Quant, O: w.O.Quant},
			})
		}
		if err != nil {
			return fail(fmt.Errorf("qwen4: block %d mixer: %w", i, err))
		}
		if err := pipe.SetQwen4Mixers(i, vkMixer(b.beforeAttn), vkMixer(b.beforeFFN)); err != nil {
			return fail(fmt.Errorf("qwen4: block %d mixers: %w", i, err))
		}
	}
	if err := pipe.SetQwen4Head(vkMixer(m.final)); err != nil {
		return fail(fmt.Errorf("qwen4: head mixer: %w", err))
	}
	if err := pipe.SetQwen4PLE(vk.Qwen4PLE{Key: m.ple.key.Data, Value: m.ple.value.Data,
		KeyNorm: m.ple.keyNorm, QueryNorm: m.ple.queryNorm, ConvNorm: m.ple.convNorm, ConvTaps: m.ple.conv}); err != nil {
		return fail(fmt.Errorf("qwen4: per-layer embedding: %w", err))
	}
	// The mixtures last: they take whatever the card has left, and what does
	// not fit is cached there and read from the file.
	sizes := make([][3]int, len(m.blocks))
	for i := range m.blocks {
		e := m.blocks[i].experts[0]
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
	for i := range m.blocks {
		b := &m.blocks[i]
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
	for _, w := range done {
		if len(w.Data) > 0 {
			m.file.Release(w.Data)
		}
	}
	debug.FreeOSMemory()
}

// denseLimit is the longest context the card path serves before the indexer
// starts choosing positions: 512 pools of four, and the three of a pool not
// yet complete.
const denseLimit = 2048 + 3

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
		positions := make([]int, to-from)
		base := len(s.tokens)
		s.tokens = append(s.tokens, ids[from:to]...)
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
					id := ids[from+c]
					xs[c] = make([]float32, m.cfg.Dim)
					m.embedding.Row(int(id), xs[c])
					ples[c] = make([]float32, m.ngram.Width())
					m.ngram.Lookup(id, s.tokens[:base+c], ples[c])
					positions[c] = pos + from + c
				}
			}()
		}
		wg.Wait()
		h, err := m.pipe.ForwardQwen4(xs, ples, vk.RunColumns(positions), nil)
		if err != nil {
			panic(err)
		}
		for _, v := range h {
			out = append(out, append([]float32(nil), v...))
		}
	}
	return out
}

func (m *Model) VulkanHead() bool  { return m.gpuHead != nil }
func (m *Model) VulkanStack() bool { return m.pipe != nil }

func (m *Model) Close() error {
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
