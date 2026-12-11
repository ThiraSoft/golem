package vk

// Qwen4's prediction block on the card (blk.40, `nextn_predict_layers = 1`).
//
// It is one more full-attention block of the trunk's own kind, mixers, indexer
// and mixture included, behind a front that builds its four streams from two
// inputs: the embedding of the token at a position and the trunk's residual of
// the position before, each under its own norm, through eh_proj once a
// stream. A head mixer of its own then gives the state the model's logit head
// reads. llama.cpp's src/models/qwen4exp.cpp graph_mtp is the other copy.
//
// Its key-value cache has to hold every position the conversation has, not
// only the drafted ones, so the block runs at the end of every pass, over all
// of the pass's columns: column c reads the token at c and the trunk's
// residual of c-1, or for a conversation's first column in the pass the
// residual its previous pass left in prev, a row a slot. That is llama.cpp's
// way too. The draft itself is a pass of its own of
// one column, once the token it starts from has been picked.

import (
	_ "embed"
	"fmt"
	"math"
	"unsafe"

	"github.com/ThiraSoft/golem/nn"
)

//go:generate glslc -O --target-env=vulkan1.1 -fshader-stage=compute shaders/qwen4_mtp_prep.comp -o shaders/qwen4_mtp_prep.spv

//go:embed shaders/qwen4_mtp_prep.spv
var qwen4MTPPrepSPIRV []byte

type mtpPrepPush struct {
	Columns    uint32
	Eps        float32
	Mode       uint32
	PrevStride uint32
}

// Qwen4MTP is the prediction block's own weights: what is not an ordinary
// block's. The block's attention, indexer, mixers and mixture go in through
// AddAttnBlock, SetQwen4Indexer, SetQwen4Mixers and AddQwen4FFN at the index
// past the trunk.
type Qwen4MTP struct {
	EH           []byte // eh_proj, Dim rows of 2*Dim
	EHQ          nn.Quant
	ENorm, HNorm []float32 // Dim and Streams*Dim
	Head         Qwen4Mixer
}

type qwen4MTP struct {
	block int // the block's index: the trunk's length

	prep                  *Pipeline
	ehW, eGain, hGain     *Buffer
	embed, trunk, prev    *Buffer
	ehIn, ehQ, ehS, out   *Buffer
	setPrep, setChainPrep *Set
	// chain is the block's own residual after a draft: what the draft
	// after it reads in place of the trunk's.
	chain           *Buffer
	setQuant, setEH *Set
	head            *qwen4Mixer
	setMixHead      *Set

	draft, fixPrev, peak map[int]*Program
}

// SetQwen4MTP puts the prediction block's front and head on the card. The
// block itself is the trunk's length as an index, and must be added like any
// other before the mixtures are planned.
func (p *QwenPipeline) SetQwen4MTP(d Qwen4MTP) error {
	s := p.shape
	q := p.q4
	if q == nil {
		return fmt.Errorf("vk: this pipeline is not Qwen4's")
	}
	dim := s.Dim
	hcw := dim * s.Qwen4.Streams
	if len(d.ENorm) != dim || len(d.HNorm) != hcw {
		return fmt.Errorf("vk: the prediction block's norms are %d and %d wide, want %d and %d", len(d.ENorm), len(d.HNorm), dim, hcw)
	}
	m := &qwen4MTP{block: len(p.isSSM)}
	var err error
	if m.prep, err = p.d.NewPipeline(qwen4MTPPrepSPIRV, 7, uint32(unsafe.Sizeof(mtpPrepPush{}))); err != nil {
		return err
	}
	q.mtp = m
	pipe, err := p.uploadInto(&m.ehW, d.EH, dim, 2*dim, d.EHQ)
	if err != nil {
		return fmt.Errorf("vk: the prediction block's eh_proj: %w", err)
	}
	if m.eGain, err = p.upload(asBytes(d.ENorm)); err != nil {
		return err
	}
	if m.hGain, err = p.upload(asBytes(d.HNorm)); err != nil {
		return err
	}
	wide := s.width()
	streams := s.Qwen4.Streams
	for _, l := range []struct {
		into  **Buffer
		bytes int
	}{
		{&m.embed, dim * wide * 4}, {&m.trunk, hcw * wide * 4}, {&m.prev, hcw * s.slots() * 4},
		{&m.ehIn, 2 * dim * streams * wide * 4}, {&m.ehQ, 2 * dim * streams * wide},
		{&m.ehS, 2 * (2 * dim / quantBlock) * streams * wide * 4},
	} {
		if *l.into, err = p.local(l.bytes); err != nil {
			return err
		}
	}
	if m.out, err = p.d.Readback(dim*4, bufferUsageStorage|bufferUsageTransferSrc); err != nil {
		return err
	}
	p.owned = append(p.owned, m.out)
	if m.chain, err = p.local(hcw * 4); err != nil {
		return err
	}
	if m.setPrep, err = m.prep.NewSet([]*Buffer{m.embed, m.trunk, m.prev, m.eGain, m.hGain, m.ehIn, p.slotBuf}); err != nil {
		return err
	}
	if m.setChainPrep, err = m.prep.NewSet([]*Buffer{m.embed, m.trunk, m.chain, m.eGain, m.hGain, m.ehIn, p.slotBuf}); err != nil {
		return err
	}
	if m.setQuant, err = p.pipeQuant.NewSet([]*Buffer{m.ehIn, m.ehQ, m.ehS}); err != nil {
		return err
	}
	if m.setEH, err = pipe.NewSet([]*Buffer{m.ehW, m.ehQ, m.ehS, q.hcX}); err != nil {
		return err
	}
	if m.head, err = p.uploadMixer(d.Head); err != nil {
		return fmt.Errorf("vk: the prediction block's head mixer: %w", err)
	}
	if m.setMixHead, err = q.hc.NewSet([]*Buffer{q.hcX, q.hcNorm, q.hcLo, q.hcGate, q.hcInj, m.out, p.none, q.hcSmall}); err != nil {
		return err
	}
	return nil
}

// HasQwen4MTP says whether the prediction block is on the card.
func (p *QwenPipeline) HasQwen4MTP() bool { return p.q4 != nil && p.q4.mtp != nil }

// recordMTP runs the prediction block over a pass's columns. fill is the
// pass's own run, which keeps the trunk's residuals for the next pass and the
// draft; a draft reads prev for its one column and leaves both alone.
func (p *QwenPipeline) recordQwen4MTP(r *Recorder, runs []span, columns int, fill, chained bool) {
	s := p.shape
	q := p.q4
	m := q.mtp
	dim := s.Dim
	hcw := dim * s.Qwen4.Streams
	streams := s.Qwen4.Streams
	cols := uint32(columns)
	r.Copy(m.embed, 0, p.xin, dim*columns*4)
	if fill {
		r.Copy(m.trunk, 0, q.hcX, hcw*columns*4)
	}
	r.Barrier()
	pp := mtpPrepPush{Columns: cols, Eps: s.Eps, PrevStride: uint32(hcw)}
	prep := m.setPrep
	if chained {
		pp.PrevStride = 0
		prep = m.setChainPrep
	}
	r.Dispatch(prep, cols, unsafe.Pointer(&pp))
	r.Barrier()
	if fill {
		// What each conversation's next pass, and the draft after this
		// pass, read as the residual before them.
		up := mtpPrepPush{Columns: cols, Mode: 1}
		r.Dispatch(m.setPrep, cols, unsafe.Pointer(&up))
	}
	qp := swigluPush{N: uint32(2 * dim), Columns: uint32(streams * columns)}
	r.Dispatch(m.setQuant, uint32((2*dim/quantBlock*streams*columns+255)/256), unsafe.Pointer(&qp))
	r.Barrier()
	p.product(r, m.setEH, dim, streams*columns, moePush{dim: uint32(dim), ffn: uint32(2 * dim), used: 1})
	r.Barrier()
	i := m.block
	p.recordMixer(r, q.attnMix[i], q.setMixAttn, p.q4quantNormed(), columns)
	p.recordIndex(r, i, columns)
	p.recordAttn(r, p.attnBlocks[i], runs)
	r.Barrier()
	p.recordCombine(r, q.setCombineMix, columns)
	p.recordMixer(r, q.ffnMix[i], q.setMixFFN, q.setQuantFFN, columns)
	p.recordMoEFront(r, i, columns)
	p.recordMoEBack(r, i, columns)
	p.recordCombine(r, q.setCombineFFN, columns)
	p.tl.Stamp(r, "mtp")
}

// DraftQwen4 runs the prediction block for token embedding x at place at,
// reading the residual the last pass left, and answers the state the logit
// head reads: the guess for the token after. chained reads instead the
// block's own residual from the draft before, which is how a second draft is
// made (llama.cpp's h_nextn of the draft graph).
func (p *QwenPipeline) DraftQwen4(x []float32, at QwenPlace, chained bool) ([]float32, error) {
	q := p.q4
	if q == nil || q.mtp == nil {
		return nil, fmt.Errorf("vk: the pipeline carries no prediction block")
	}
	m := q.mtp
	if _, err := p.stagePass([][]float32{x}, []QwenPlace{at}, nil); err != nil {
		return nil, err
	}
	if m.draft == nil {
		m.draft = map[int]*Program{}
	}
	key := p.slot * 2
	if chained {
		key++
	}
	prog, ok := m.draft[key]
	if !ok {
		hcw := p.shape.Dim * p.shape.Qwen4.Streams
		var err error
		prog, err = p.d.Compile(func(r *Recorder) {
			p.copyPlaces(r, 1)
			p.recordQwen4MTP(r, oneRun, 1, false, chained)
			r.Copy(m.chain, 0, q.hcX, hcw*4)
			p.recordMixer(r, m.head, m.setMixHead, nil, 1)
		})
		if err != nil {
			return nil, err
		}
		m.draft[key] = prog
	}
	if err := prog.Run(); err != nil {
		return nil, err
	}
	return m.out.Floats()[:p.shape.Dim], nil
}

// DraftQwen4Token is DraftQwen4 with the whole head read behind the block in
// the same recording, and its peak found there: one integer comes back where
// a quarter of a million logits did, with the softmax's value at it. It needs
// AddSharedDraftHead or AddDraftHead first.
func (p *QwenPipeline) DraftQwen4Token(x []float32, at QwenPlace, chained bool) (int32, float32, error) {
	q := p.q4
	if q == nil || q.mtp == nil {
		return 0, 0, fmt.Errorf("vk: the pipeline carries no prediction block")
	}
	h := p.draft
	if h == nil {
		return 0, 0, fmt.Errorf("vk: the pipeline carries no draft head")
	}
	m := q.mtp
	if _, err := p.stagePass([][]float32{x}, []QwenPlace{at}, nil); err != nil {
		return 0, 0, err
	}
	if m.peak == nil {
		m.peak = map[int]*Program{}
	}
	key := p.slot * 2
	if chained {
		key++
	}
	prog, ok := m.peak[key]
	if !ok {
		hcw := p.shape.Dim * p.shape.Qwen4.Streams
		var err error
		prog, err = p.d.Compile(func(r *Recorder) {
			p.copyPlaces(r, 1)
			p.recordQwen4MTP(r, oneRun, 1, false, chained)
			r.Copy(m.chain, 0, q.hcX, hcw*4)
			p.recordMixer(r, m.head, m.setMixHead, nil, 1)
			r.Barrier()
			r.Copy(p.stage, 0, m.out, p.shape.Dim*4)
			r.Barrier()
			p.recordHead(r, h, 1)
		})
		if err != nil {
			return 0, 0, err
		}
		m.peak[key] = prog
	}
	if err := prog.Run(); err != nil {
		return 0, 0, err
	}
	best := unsafe.Slice((*uint32)(unsafe.Pointer(&h.best.Bytes()[0])), 2)
	return int32(best[0]), math.Float32frombits(best[1]), nil
}

// KeepQwen4Column says the conversation stands after column k of the last
// pass, not its last one: a speculative pass whose drafts were refused. The
// prediction block's next draft reads that column's residual.
func (p *QwenPipeline) KeepQwen4Column(k int) error {
	q := p.q4
	if q == nil || q.mtp == nil {
		return nil
	}
	m := q.mtp
	if m.fixPrev == nil {
		m.fixPrev = map[int]*Program{}
	}
	key := p.slot*1024 + k
	prog, ok := m.fixPrev[key]
	if !ok {
		hcw := p.shape.Dim * p.shape.Qwen4.Streams
		slot := p.slot
		var err error
		prog, err = p.d.Compile(func(r *Recorder) {
			r.CopyFrom(m.prev, slot*hcw*4, m.trunk, k*hcw*4, hcw*4)
			r.Barrier()
		})
		if err != nil {
			return err
		}
		m.fixPrev[key] = prog
	}
	return prog.Run()
}

func (m *qwen4MTP) close() {
	if m == nil {
		return
	}
	for _, progs := range []map[int]*Program{m.draft, m.fixPrev, m.peak} {
		for _, prog := range progs {
			prog.Close()
		}
	}
	if m.prep != nil {
		m.prep.Close()
	}
}
