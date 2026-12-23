package vk

// Qwen4's lightning indexer on the card. Past 512 complete pools of four
// positions an attention block reads only the 512 pools its indexer scores
// best, plus the incomplete tail; qwen4/block.go selectPositions is the
// reference and says where it comes from.
//
// Per attention block: one BF16 product gives the raw key and the four query
// heads, shaders/qwen4_index_prep.comp rounds the keys into a ring and pools
// them, shaders/qwen4_index_score.comp scores the pools of each sparse column
// and shaders/qwen4_index_select.comp turns the best ones into a bit mask
// that the SPARSE build of shaders/qwen_attn_gqa.comp reads.

import (
	_ "embed"
	"fmt"
	"unsafe"

	"github.com/ThiraSoft/golem/nn"
)

//go:generate glslc -O --target-env=vulkan1.1 -fshader-stage=compute shaders/qwen4_index_prep.comp -o shaders/qwen4_index_prep.spv
//go:generate glslc -O --target-env=vulkan1.1 -fshader-stage=compute shaders/qwen4_index_score.comp -o shaders/qwen4_index_score.spv
//go:generate glslc -O --target-env=vulkan1.1 -fshader-stage=compute shaders/qwen4_index_select.comp -o shaders/qwen4_index_select.spv
//go:generate glslc -O -DSPARSE --target-env=vulkan1.1 -fshader-stage=compute shaders/qwen_attn_gqa.comp -o shaders/qwen_attn_sparse.spv
//go:generate glslc -O -DSPARSE -DSPLIT -DQTILE=2u --target-env=vulkan1.1 -fshader-stage=compute shaders/qwen_attn_gqa.comp -o shaders/qwen_attn_sparse_split.spv

//go:embed shaders/qwen4_index_prep.spv
var qwen4IndexPrepSPIRV []byte

//go:embed shaders/qwen4_index_score.spv
var qwen4IndexScoreSPIRV []byte

//go:embed shaders/qwen4_index_select.spv
var qwen4IndexSelectSPIRV []byte

//go:embed shaders/qwen_attn_sparse.spv
var qwenAttnSparseSPIRV []byte

//go:embed shaders/qwen_attn_sparse_split.spv
var qwenAttnSparseSplitSPIRV []byte

const (
	// indexTopK is how many pools an attention keeps once it has more.
	indexTopK = 512
	// indexRows is the projection's output: a raw key of 128, four query
	// heads of 128.
	indexRows = 640
	// indexGroup is how many columns are scored at once: the scores'
	// scratch is this many rows of a slot's pools.
	indexGroup = 64
)

// IndexDenseLimit is the longest context an attention reads whole: 512
// complete pools of four, and the three of a pool not yet complete. A
// pipeline whose context is no longer has no indexer on the card.
const IndexDenseLimit = indexTopK*4 + 3

type indexPrepPush struct {
	Mode, Ring, MaxPools uint32
	Eps, RoPEBase        float32
	Sections             [4]uint32
}

type indexScorePush struct {
	MaxPools, First, Columns, TopK uint32
}

type indexSelectPush struct {
	MaxPools, First, Columns, TopK, MaskWords uint32
}

type attnSparsePush struct {
	attnGQAPush
	MaskWords uint32
}

// Qwen4Indexer is one attention block's indexer as the file holds it.
type Qwen4Indexer struct {
	// K and Q are the BF16 projections, 128 and 512 rows of Dim.
	K, Q         []byte
	KNorm, QNorm []float32
}

// qwen4Index is the indexer's state shared by every attention block.
type qwen4Index struct {
	prep, score, sel, sparse, sparseSplit *Pipeline
	proj, scores, mask                    *Buffer
	setSelect                             *Set
	ring, maxPools, maskWords             int

	// poolIn and poolBuf are, a column, the axes of the first position of the
	// pool it stands in, and starts the last four pools' of every slot: four,
	// because a refused draft goes back into a pool after the next began.
	poolIn, poolBuf *Buffer
	starts          [][4]QwenPlace

	blocks map[int]*indexBlock
}

type indexBlock struct {
	w, kNorm, qNorm, raw, pooled *Buffer
	setProj, setPrep, setScore   *Set
}

// indexOn says whether this pipeline's context reaches past what an
// attention reads whole.
func (p *QwenPipeline) indexOn() bool { return p.shape.MaxContext > IndexDenseLimit }

func (p *QwenPipeline) newIndex() (*qwen4Index, error) {
	s := p.shape
	x := &qwen4Index{blocks: map[int]*indexBlock{}}
	x.maxPools = (s.MaxContext + 3) / 4
	x.maskWords = (x.maxPools + 31) / 32
	x.ring = 1
	for x.ring < s.width()+4 {
		x.ring *= 2
	}
	var err error
	for _, b := range []struct {
		into  **Pipeline
		spirv []byte
		binds int
		push  uintptr
	}{
		{&x.prep, qwen4IndexPrepSPIRV, 9, unsafe.Sizeof(indexPrepPush{})},
		{&x.score, qwen4IndexScoreSPIRV, 5, unsafe.Sizeof(indexScorePush{})},
		{&x.sel, qwen4IndexSelectSPIRV, 3, unsafe.Sizeof(indexSelectPush{})},
		{&x.sparse, qwenAttnSparseSPIRV, 8, unsafe.Sizeof(attnSparsePush{})},
		{&x.sparseSplit, qwenAttnSparseSplitSPIRV, 9, unsafe.Sizeof(attnSparsePush{})},
	} {
		if *b.into, err = p.d.NewPipeline(b.spirv, b.binds, uint32(b.push)); err != nil {
			x.close()
			return nil, err
		}
	}
	for _, l := range []struct {
		into  **Buffer
		bytes int
	}{
		{&x.proj, s.width() * indexRows * 4},
		{&x.scores, indexGroup * x.maxPools * 4},
		{&x.mask, s.width() * x.maskWords * 4},
	} {
		if *l.into, err = p.local(l.bytes); err != nil {
			x.close()
			return nil, err
		}
	}
	if x.poolIn, err = p.d.Host(s.width()*16, bufferUsageStorage|bufferUsageTransferSrc); err != nil {
		x.close()
		return nil, err
	}
	if x.poolBuf, err = p.d.Local(s.width()*16, bufferUsageStorage|bufferUsageTransferDst); err != nil {
		x.close()
		return nil, err
	}
	x.starts = make([][4]QwenPlace, s.slots())
	if x.setSelect, err = x.sel.NewSet([]*Buffer{x.scores, x.mask, p.posBuf}); err != nil {
		x.close()
		return nil, err
	}
	return x, nil
}

func (x *qwen4Index) close() {
	if x == nil {
		return
	}
	for _, pipe := range []*Pipeline{x.prep, x.score, x.sel, x.sparse, x.sparseSplit} {
		if pipe != nil {
			pipe.Close()
		}
	}
	if x.poolIn != nil {
		x.poolIn.Close()
	}
	if x.poolBuf != nil {
		x.poolBuf.Close()
	}
}

// stagePool writes column c's pool start, once its place is known. Columns
// come in the order of their positions, so a pool's first one is seen before
// the others, whichever pass they are read in.
func (p *QwenPipeline) stagePool(c, slot int, at QwenPlace) {
	if p.q4 == nil || p.q4.index == nil {
		return
	}
	x := p.q4.index
	start := &x.starts[slot][at.Pos/4%4]
	if at.Pos%4 == 0 {
		*start = at
	}
	v := unsafe.Slice((*uint32)(unsafe.Pointer(&x.poolIn.Bytes()[0])), p.shape.width()*4)
	v[4*c], v[4*c+1], v[4*c+2], v[4*c+3] = uint32(start.T), uint32(start.H), uint32(start.W), 0
}

// SetQwen4Indexer puts attention block i's indexer on the card and points
// its attention at the sparse kernels. It does nothing on a pipeline whose
// context every attention reads whole.
func (p *QwenPipeline) SetQwen4Indexer(i int, d Qwen4Indexer) error {
	q := p.q4
	if q == nil {
		return fmt.Errorf("vk: this pipeline is not Qwen4's")
	}
	if !p.indexOn() {
		return nil
	}
	s := p.shape
	if p.attnBlocks[i] == nil {
		return fmt.Errorf("vk: block %d has no attention for an indexer", i)
	}
	if len(d.K) != 128*s.Dim*2 || len(d.Q) != 512*s.Dim*2 || len(d.KNorm) != 128 || len(d.QNorm) != 128 {
		return fmt.Errorf("vk: the indexer wants BF16 projections of 128 and 512 rows of %d and norms of 128", s.Dim)
	}
	var err error
	if q.index == nil {
		if q.index, err = p.newIndex(); err != nil {
			return err
		}
	}
	x := q.index
	ib := &indexBlock{}
	w := make([]byte, 0, len(d.K)+len(d.Q))
	w = append(append(w, d.K...), d.Q...)
	for _, u := range []struct {
		into **Buffer
		data []byte
	}{{&ib.w, w}, {&ib.kNorm, asBytes(d.KNorm)}, {&ib.qNorm, asBytes(d.QNorm)}} {
		if *u.into, err = p.upload(u.data); err != nil {
			return err
		}
	}
	if ib.raw, err = p.local(s.slots() * x.ring * 128 * 4); err != nil {
		return err
	}
	if ib.pooled, err = p.local(s.slots() * x.maxPools * 128 * 2); err != nil {
		return err
	}
	if ib.setProj, err = q.bf16.NewSet([]*Buffer{ib.w, p.normed, x.proj}); err != nil {
		return err
	}
	if ib.setPrep, err = x.prep.NewSet([]*Buffer{x.proj, ib.raw, ib.pooled, ib.kNorm, ib.qNorm, p.posBuf, p.slotBuf, p.mposBuf, x.poolBuf}); err != nil {
		return err
	}
	if ib.setScore, err = x.score.NewSet([]*Buffer{x.proj, ib.pooled, x.scores, p.posBuf, p.slotBuf}); err != nil {
		return err
	}
	b := p.attnBlocks[i]
	if b.sparseGQA, err = x.sparse.NewSet([]*Buffer{p.qOut, b.kCache, b.vCache, p.qIn, p.attnOut, p.posBuf, p.slotBuf, x.mask}); err != nil {
		return err
	}
	if b.sparseSplit, err = x.sparseSplit.NewSet([]*Buffer{p.qOut, b.kCache, b.vCache, p.qIn, p.attnPart, p.posBuf, p.slotBuf, p.attnStats, x.mask}); err != nil {
		return err
	}
	b.maskWords = uint32(x.maskWords)
	x.blocks[i] = ib
	return nil
}

// recordIndex is attention block i's indexer up to its mask: what the
// attention after it reads.
func (p *QwenPipeline) recordIndex(r *Recorder, i, columns int) {
	x := p.q4.index
	if x == nil || x.blocks[i] == nil {
		return
	}
	s := p.shape
	ib := x.blocks[i]
	cols := uint32(columns)
	p.productK(r, ib.setProj, indexRows, columns, matvecKPush{Dim: indexRows, FFN: uint32(s.Dim)})
	r.Barrier()
	prep := indexPrepPush{Mode: 0, Ring: uint32(x.ring), MaxPools: uint32(x.maxPools), Eps: s.Eps, RoPEBase: s.RoPEBase,
		Sections: [4]uint32{uint32(s.RoPESections[0]), uint32(s.RoPESections[1]), uint32(s.RoPESections[2]), uint32(s.RoPESections[3])}}
	r.Dispatch(ib.setPrep, cols, unsafe.Pointer(&prep))
	r.Barrier()
	prep.Mode = 1
	r.Dispatch(ib.setPrep, cols, unsafe.Pointer(&prep))
	r.Barrier()
	for g := 0; g < columns; g += indexGroup {
		n := min(indexGroup, columns-g)
		sp := indexScorePush{MaxPools: uint32(x.maxPools), First: uint32(g), Columns: uint32(n), TopK: indexTopK}
		r.DispatchColumns(ib.setScore, uint32((x.maxPools+255)/256), uint32((n+7)/8), unsafe.Pointer(&sp))
		r.Barrier()
		sel := indexSelectPush{MaxPools: uint32(x.maxPools), First: uint32(g), Columns: uint32(n), TopK: indexTopK, MaskWords: uint32(x.maskWords)}
		r.Dispatch(x.setSelect, uint32(n), unsafe.Pointer(&sel))
		r.Barrier()
	}
	p.tl.Stamp(r, "index")
}

// IndexQuantOK says whether an indexer projection is in the one form the
// kernel reads, BF16.
func IndexQuantOK(q nn.Quant) bool { return q == nn.BF16 }
