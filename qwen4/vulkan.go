package qwen4

// The card's half of the model: everything but the n-gram gather and the
// token embedding runs in one vk.QwenPipeline submission a pass, and the
// logit head is a vk.QuantHead beside it on the same device.

import (
	"fmt"
	"os"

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
const passWidth = 64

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
	// not fit stays in host memory.
	for i := range m.blocks {
		b := &m.blocks[i]
		gate, up, down := stack(b.experts, 0), stack(b.experts, 1), stack(b.experts, 2)
		if err := pipe.AddQwen4FFN(i, vk.Qwen4FFN{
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
	return nil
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
		for c, id := range ids[from:to] {
			xs[c] = make([]float32, m.cfg.Dim)
			m.embedding.Row(int(id), xs[c])
			ples[c] = make([]float32, m.ngram.Width())
			m.ngram.Lookup(id, s.tokens, ples[c])
			s.tokens = append(s.tokens, id)
			positions[c] = pos + from + c
		}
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
