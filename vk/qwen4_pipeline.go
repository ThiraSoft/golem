package vk

// Qwen4 on the card: the Qwen3.8 pipeline with three things changed.
//
// The delta nets and the gated attentions are Qwen3.8's at a narrower shape,
// and they run through the same recordSSM and recordAttn. What differs is
// around them:
//
//   - **The residual is four streams.** There is no norm before a sublayer:
//     a hyper-connection mixer reads the four streams, writes the one vector
//     the sublayer takes, and a weight a stream for putting the answer back.
//     shaders/qwen4_hc.comp does the elementwise half; the two low-rank
//     projections are ordinary quantized mat-vecs.
//   - **The feed forward is a mixture**: 256 experts, eight a token, and one
//     shared expert under a sigmoid gate of its own. The router and the pick
//     are on the card (shaders/router_pick.comp, which fits 256), and the
//     eight experts are read through vk/qwen4_routed.go's kernels.
//   - **A per-layer embedding joins at block 1**: hashed n-gram rows the host
//     gathers, projected and gated here (shaders/qwen4_ple.comp).
//
// qwen4/ is the processor's copy of every step and the reference for this one.

import (
	_ "embed"
	"fmt"
	"io"
	"os"
	"slices"
	"sort"
	"strconv"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/ThiraSoft/golem/nn"
)

//go:generate glslc -O --target-env=vulkan1.1 -fshader-stage=compute shaders/qwen4_hc.comp -o shaders/qwen4_hc.spv
//go:generate glslc -O --target-env=vulkan1.1 -fshader-stage=compute shaders/qwen4_ple.comp -o shaders/qwen4_ple.spv
//go:generate glslc -O --target-env=vulkan1.1 -fshader-stage=compute shaders/qwen4_moe_combine.comp -o shaders/qwen4_moe_combine.spv

//go:embed shaders/qwen4_hc.spv
var qwen4HCSPIRV []byte

//go:embed shaders/qwen4_ple.spv
var qwen4PLESPIRV []byte

//go:embed shaders/qwen4_moe_combine.spv
var qwen4CombineSPIRV []byte

// Qwen4Shape is what Qwen4 adds to a QwenShape.
type Qwen4Shape struct {
	Streams   int // hyper-connection streams, 4
	Rank      int // their low rank, 256
	Experts   int // 256
	Used      int // 8
	ExpertFFN int // 512
	SharedFFN int // 512
	// PLEBlock is the block the per-layer embedding joins before, or -1.
	PLEBlock int
}

// Qwen4Mixer is one hyper-connection mixer's weights: the per-stream gains,
// the projection down to the low rank (plus one row a stream for the weights
// the answer goes back with, except at the head) and the one back up.
type Qwen4Mixer struct {
	Gain     []float32
	Down     []byte
	DownQ    nn.Quant
	DownRows int
	Up       []byte
	UpQ      nn.Quant
}

// Qwen4FFN is one block's mixture.
type Qwen4FFN struct {
	Router     []float32 // experts rows of dim
	SharedGate []float32 // one row of dim
	// The shared expert.
	Gate, Up, Down    []byte
	GateQ, UpQ, DownQ nn.Quant
	// The routed stacks, every expert's rows one after another.
	GateExps, UpExps, DownExps    []byte
	GateExpsQ, UpExpsQ, DownExpsQ nn.Quant
	// Files are where the three stacks are read from when an expert is
	// fetched, with one large read, rather than through the mapped bytes
	// above: on a machine whose memory does not hold the model, a mapped
	// expert is a few hundred page faults. Nil reads the bytes above.
	Files [3]ExpertFile
}

// ExpertFile is a stack's file and where in it the stack starts.
type ExpertFile struct {
	File   io.ReaderAt
	Offset int64
}

// Qwen4PLE is the per-layer embedding's weights.
type Qwen4PLE struct {
	Key, Value                             []byte   // Streams*dim and dim rows of dim
	KeyQ, ValueQ                           nn.Quant // BF16, or one format the products read
	KeyNorm, QueryNorm, ConvNorm, ConvTaps []float32
}

type hcPush struct {
	Mode     uint32
	Columns  uint32
	LoStride uint32
	Eps      float32
}

type plePush struct {
	Mode    uint32
	Columns uint32
	Ring    uint32
	Eps     float32
}

type q4CombinePush struct {
	Dim, Used, Columns uint32
}

type qwen4Mixer struct {
	gain, down, up *Buffer
	rows           int
	// downBF16 and upBF16: the projection is BF16, read by the float
	// mat-vec on the float activation rather than by a quantized product on
	// its Q8_0 form. The plain Qwen4 quants keep some mixers in BF16.
	downBF16, upBF16 bool
	setNorm          *Set
	setDown          *Set
	setUp            *Set
}

type qwen4FFN struct {
	router, sgate        *Buffer
	setRouter, setSGate  *Set
	shGate, shUp, shDown *Buffer
	setShGate, setShUp   *Set
	setShDown            *Set
	pools                [3]*Buffer // gate, up, down: the whole stacks, or a cache of slots
	setGate, setUp       *Set
	setDown              *Set
	// The same three read by expert, for a pass wide enough that its
	// columns share experts: against the whole stacks, or for a cached block
	// against the arena every cached block borrows in turn.
	byGate, byUp, byDown *Set
	resident             bool
	// A cached block's slots copied into the arena, at a wide pass.
	setArenaFromCache [3]*Set
	// The arena's experts the last columns of a wide pass picked, kept in
	// the cache for the tokens after it.
	setWarm [3]*Set

	// A block whose stacks are not on the card keeps a cache of slots there
	// instead, and the file's own bytes on the host: what a token wants and
	// the cache does not hold is laid out and sent at the token.
	src     [3]expertSource
	setFill [3]*Set
	// The stacks the card lays out itself read the file's bytes from the
	// staging; the others are laid out on the host first.
	repack              [3]*Pipeline
	setArenaFromStaging [3]*Set
	where               []int   // expert to slot, or -1
	holds               []int   // slot to expert, or -1
	wanted              []int64 // when each slot was last wanted
	clock               int64
}

// expertSource is one routed stack as the file holds it.
type expertSource struct {
	data       []byte
	file       ExpertFile
	q          nn.Quant
	rows, cols int // one expert's
	fileBytes  int // one expert's, in the file
	cardBytes  int // one expert's, laid out for the card
}

// layout is expert e's bytes in the card's form.
func (e expertSource) layout(expert int) ([]byte, error) {
	raw := e.data[expert*e.fileBytes : (expert+1)*e.fileBytes]
	if e.file.File != nil {
		// The read buffers are pooled: a wide pass reads a few thousand
		// experts, and a fresh megabyte each was a tenth of its time in the
		// collector.
		buf := readBuffers.Get().(*[]byte)
		defer readBuffers.Put(buf)
		if cap(*buf) < e.fileBytes {
			*buf = make([]byte, e.fileBytes)
		}
		raw = (*buf)[:e.fileBytes]
		if _, err := e.file.File.ReadAt(raw, e.file.Offset+int64(expert*e.fileBytes)); err != nil {
			return nil, err
		}
	}
	return routedLayout(e.q, raw, e.rows, e.cols)
}

var readBuffers = sync.Pool{New: func() any { b := []byte(nil); return &b }}

type qwen4State struct {
	hc, ple, combine, bf16, pick *Pipeline
	routed                       *routedProducts

	// The four streams and the mixers' scratch.
	hcX, hcNorm, hcNormQ, hcNormS *Buffer
	hcLo, hcGate, hcInj           *Buffer
	hcSmall, hcSmallQ, hcSmallS   *Buffer
	setQuantNorm, setQuantSmall   *Set
	setGateStep                   *Set
	setMixAttn, setMixFFN         *Set
	setMixHead                    *Set
	setCombineMix, setCombineFFN  *Set
	setExpand                     *Set
	setQuantFFN                   *Set
	setQuantNormed                *Set

	attnMix, ffnMix []*qwen4Mixer
	head            *qwen4Mixer
	ffn             []*qwen4FFN

	// The mixture's scratch.
	logits, sgLogit, ids, cw, dscale *Buffer
	gOut, uOut, act, actQ, actS      *Buffer
	down                             *Buffer
	shG, shU, shAct, shActQ, shActS  *Buffer
	shOut                            *Buffer
	setPick, setAct, setShAct        *Set
	setCombine                       *Set

	// The per-layer embedding.
	pleIn, pleEmb, pleKey, pleKeyN, pleQueryN *Buffer
	pleValue, pleGated, pleHist               *Buffer
	// pleCk keeps, for every checkpoint of every slot, the pleTaps rows of
	// pleHist before the position the checkpoint stands at: the convolution
	// reads them, and the ring is written over once the slot goes on.
	pleCk              *Buffer
	pleKeyW, pleValueW *Buffer
	// pleQuant: the two projections are a quantized format (the plain
	// quants' Q8_0) rather than BF16, and read the embedding's Q8_0 form.
	pleQuant                       bool
	pleEmbQ, pleEmbS               *Buffer
	setPLEQuant                    *Set
	pleKeyNorm, pleQueryNorm       *Buffer
	pleConvNorm, pleConvW          *Buffer
	setPLEKey, setPLEValue         *Set
	setPLEKeyNorm, setPLEQueryNorm *Set
	setPLE                         *Set
	ring                           int
	hasPLE                         bool

	isSSM []bool

	// The expert cache. Blocks are resident in order until the plan's count,
	// and every later block gets slots of its own.
	planned        bool
	resident       []bool
	residentBlocks int
	slots          int
	fill           *Pipeline
	staging        [3]*Buffer // the misses of one block, in the file's bytes or laid out
	fills          *Buffer    // a count, then (staging index, slot) pairs
	slotIDs        *Buffer    // the picks as slots, host side
	idsBack        *Buffer    // the picks as experts, read back
	maxFetch       int
	experts, used  int
	width          int

	// A wide pass reads experts by expert. shaders/moe_scatter.comp turns the
	// picks into a list an expert, and the arena holds the whole of one
	// cached block's stacks while the pass reads them.
	scatter             *Pipeline
	counts, pairs, plan *Buffer
	setScatter          *Set
	arena               [3]*Buffer
	arenaFills          *Buffer // a count, then (slot, expert) pairs
	warmFills           *Buffer // a count, then (expert, slot) pairs
	advice              chan advice
	// keepPages: the host's memory holds every cached block's stacks, so
	// the page cache keeps them all and no hint drops any (see planPages).
	keepPages       bool
	mtp             *qwen4MTP
	preload         *preload
	repack          *repackers
	index           *qwen4Index
	fetched, picked int
	// runTime and admitTime split a pass between the card and the host.
	runTime, admitTime  time.Duration
	layoutNs, readBytes atomic.Int64
}

// advice is a page-cache hint for one expert of a cached block: the cache
// took it, so the file's copy can go, or the cache let it go, so the file's
// copy will be wanted.
type advice struct {
	b        *qwen4FFN
	expert   int
	willNeed bool
}

// advise keeps the page cache the complement of the card's: what the slots
// hold is dropped, what they let go is read ahead. A miss then reads memory,
// not the disk, as long as the host has room for what the card does not hold.
// The hints go to one goroutine, in order, off the token's path.
func (q *qwen4State) advise(b *qwen4FFN, experts []int, willNeed bool) {
	if q.keepPages || len(experts) == 0 || b.src[0].file.File == nil {
		return
	}
	if q.advice == nil {
		q.advice = make(chan advice, 4096)
		go func(c chan advice) {
			for a := range c {
				for _, src := range a.b.src {
					if src.file.File != nil {
						adviseRange(src.file.File, src.file.Offset+int64(a.expert*src.fileBytes), int64(src.fileBytes), a.willNeed)
					}
				}
			}
		}(q.advice)
	}
	for _, e := range experts {
		select {
		case q.advice <- advice{b, e, willNeed}:
		default: // a hint is not worth a wait
		}
	}
}

func (q *qwen4State) close() {
	q.preload.close()
	q.mtp.close()
	if q.advice != nil {
		close(q.advice)
	}
	for _, pipe := range []*Pipeline{q.hc, q.ple, q.combine, q.bf16, q.pick, q.fill, q.scatter} {
		if pipe != nil {
			pipe.Close()
		}
	}
	if q.routed != nil {
		q.routed.Close()
	}
	if q.repack != nil {
		q.repack.Close()
	}
	q.index.close()
}

func (p *QwenPipeline) newQwen4() (*qwen4State, error) {
	s := p.shape
	g := s.Qwen4
	if s.Dim != 2048 || g.Streams != 4 || g.Rank != 256 {
		return nil, fmt.Errorf("vk: the Qwen4 kernels are written for a width of 2048, four streams and a rank of 256, given %d, %d and %d", s.Dim, g.Streams, g.Rank)
	}
	if g.Experts > 256 || g.Used > 32 {
		return nil, fmt.Errorf("vk: the router picks up to 32 of up to 256 experts, given %d of %d", g.Used, g.Experts)
	}
	q := &qwen4State{routed: newRoutedProducts(p.d), repack: newRepackers(p.d), experts: g.Experts, used: g.Used, width: s.width()}
	fail := func(err error) (*qwen4State, error) {
		q.close()
		return nil, err
	}
	var err error
	for _, b := range []struct {
		into  **Pipeline
		spirv []byte
		binds int
		push  uintptr
	}{
		{&q.hc, qwen4HCSPIRV, 8, unsafe.Sizeof(hcPush{})},
		{&q.ple, qwen4PLESPIRV, 10, unsafe.Sizeof(plePush{})},
		{&q.combine, qwen4CombineSPIRV, 5, unsafe.Sizeof(q4CombinePush{})},
		{&q.bf16, matvecBF16SPIRV, 3, unsafe.Sizeof(matvecKPush{})},
		{&q.pick, routerPickSPIRV, 4, unsafe.Sizeof(routerPush{})},
	} {
		if *b.into, err = p.d.NewPipeline(b.spirv, b.binds, uint32(b.push)); err != nil {
			return fail(err)
		}
	}
	for _, w := range []struct {
		columns int
		spirv   []byte
	}{{2, matvecBF16_2SPIRV}, {4, matvecBF16_4SPIRV}, {8, matvecBF16_8SPIRV}, {16, matvecBF16_16SPIRV}} {
		if err := q.bf16.Wide(w.columns, w.spirv); err != nil {
			return fail(err)
		}
	}

	wide := s.width()
	dim := s.Dim
	hcw := dim * g.Streams
	sizes := []struct {
		into  **Buffer
		bytes int
	}{
		{&q.hcX, hcw * wide * 4}, {&q.hcNorm, hcw * wide * 4},
		{&q.hcNormQ, hcw * wide}, {&q.hcNormS, 2 * hcw / quantBlock * wide * 4},
		{&q.hcLo, (g.Rank + g.Streams) * wide * 4}, {&q.hcGate, hcw * wide * 4},
		{&q.hcInj, g.Streams * wide * 4},
		{&q.hcSmall, g.Rank * wide * 4}, {&q.hcSmallQ, g.Rank * wide}, {&q.hcSmallS, 2 * g.Rank / quantBlock * wide * 4},
		{&q.logits, g.Experts * wide * 4}, {&q.sgLogit, wide * 4},
		{&q.ids, g.Used * wide * 4}, {&q.cw, g.Used * wide * 4},
		{&q.gOut, g.Used * g.ExpertFFN * wide * 4}, {&q.uOut, g.Used * g.ExpertFFN * wide * 4},
		{&q.act, g.Used * g.ExpertFFN * wide * 4}, {&q.actQ, g.Used * g.ExpertFFN * wide},
		{&q.actS, 2 * g.Used * g.ExpertFFN / quantBlock * wide * 4},
		{&q.down, g.Used * dim * wide * 4},
		{&q.shG, g.SharedFFN * wide * 4}, {&q.shU, g.SharedFFN * wide * 4},
		{&q.shAct, g.SharedFFN * wide * 4}, {&q.shActQ, g.SharedFFN * wide},
		{&q.shActS, 2 * g.SharedFFN / quantBlock * wide * 4},
		{&q.shOut, dim * wide * 4},
	}
	for _, l := range sizes {
		if *l.into, err = p.local(l.bytes); err != nil {
			return fail(err)
		}
	}
	ones := make([]float32, g.Experts)
	for i := range ones {
		ones[i] = 1
	}
	if q.dscale, err = p.upload(asBytes(ones)); err != nil {
		return fail(err)
	}

	hcSet := func(x, normed, y, gain *Buffer) (*Set, error) {
		if gain == nil {
			gain = p.none
		}
		return q.hc.NewSet([]*Buffer{x, normed, q.hcLo, q.hcGate, q.hcInj, y, gain, q.hcSmall})
	}
	for _, u := range []struct {
		into **Set
		y    *Buffer
	}{
		{&q.setMixAttn, p.normed}, {&q.setMixFFN, p.ffnNorm}, {&q.setMixHead, p.stage},
		{&q.setCombineMix, p.mixOut}, {&q.setCombineFFN, p.ffnOut}, {&q.setExpand, p.xs},
		{&q.setGateStep, p.none},
	} {
		if *u.into, err = hcSet(q.hcX, q.hcNorm, u.y, nil); err != nil {
			return fail(err)
		}
	}
	for _, u := range []struct {
		into         **Set
		src, aq, as_ *Buffer
	}{
		{&q.setQuantNorm, q.hcNorm, q.hcNormQ, q.hcNormS},
		{&q.setQuantSmall, q.hcSmall, q.hcSmallQ, q.hcSmallS},
	} {
		if *u.into, err = p.pipeQuant.NewSet([]*Buffer{u.src, u.aq, u.as_}); err != nil {
			return fail(err)
		}
	}
	if q.setQuantFFN, err = p.pipeQuant.NewSet([]*Buffer{p.ffnNorm, p.ffnNormQ, p.ffnNormS}); err != nil {
		return fail(err)
	}
	if q.setPick, err = q.pick.NewSet([]*Buffer{q.logits, q.dscale, q.ids, q.cw}); err != nil {
		return fail(err)
	}
	if q.setAct, err = p.pipeSwiglu.NewSet([]*Buffer{q.gOut, q.uOut, q.act, q.actQ, q.actS}); err != nil {
		return fail(err)
	}
	if q.setShAct, err = p.pipeSwiglu.NewSet([]*Buffer{q.shG, q.shU, q.shAct, q.shActQ, q.shActS}); err != nil {
		return fail(err)
	}
	if q.setCombine, err = q.combine.NewSet([]*Buffer{q.down, q.cw, q.shOut, q.sgLogit, p.ffnOut}); err != nil {
		return fail(err)
	}
	q.attnMix = make([]*qwen4Mixer, 0)
	return q, nil
}

// uploadMixer puts one mixer on the card and binds its three steps.
func (p *QwenPipeline) uploadMixer(m Qwen4Mixer) (*qwen4Mixer, error) {
	s := p.shape
	q := p.q4
	hcw := s.Dim * s.Qwen4.Streams
	if len(m.Gain) != hcw {
		return nil, fmt.Errorf("vk: a mixer's gain is %d wide, the streams %d", len(m.Gain), hcw)
	}
	x := &qwen4Mixer{rows: m.DownRows}
	var err error
	if x.gain, err = p.upload(asBytes(m.Gain)); err != nil {
		return nil, err
	}
	if x.setNorm, err = q.hc.NewSet([]*Buffer{q.hcX, q.hcNorm, q.hcLo, q.hcGate, q.hcInj, p.none, x.gain, q.hcSmall}); err != nil {
		return nil, err
	}
	if m.DownQ == nn.BF16 {
		x.downBF16 = true
		if x.down, err = p.upload(m.Down); err != nil {
			return nil, err
		}
		if x.setDown, err = q.bf16.NewSet([]*Buffer{x.down, q.hcNorm, q.hcLo}); err != nil {
			return nil, err
		}
	} else {
		pipe, err := p.uploadInto(&x.down, m.Down, m.DownRows, hcw, m.DownQ)
		if err != nil {
			return nil, fmt.Errorf("vk: a mixer's down projection: %w", err)
		}
		if x.setDown, err = pipe.NewSet([]*Buffer{x.down, q.hcNormQ, q.hcNormS, q.hcLo}); err != nil {
			return nil, err
		}
	}
	if m.UpQ == nn.BF16 {
		x.upBF16 = true
		if x.up, err = p.upload(m.Up); err != nil {
			return nil, err
		}
		if x.setUp, err = q.bf16.NewSet([]*Buffer{x.up, q.hcSmall, q.hcGate}); err != nil {
			return nil, err
		}
	} else {
		pipe, err := p.uploadInto(&x.up, m.Up, hcw, s.Qwen4.Rank, m.UpQ)
		if err != nil {
			return nil, fmt.Errorf("vk: a mixer's up projection: %w", err)
		}
		if x.setUp, err = pipe.NewSet([]*Buffer{x.up, q.hcSmallQ, q.hcSmallS, q.hcGate}); err != nil {
			return nil, err
		}
	}
	return x, nil
}

// SetQwen4Layout names which blocks are delta nets, where Qwen3.8 has
// SetNorms do it. Every block's mixers and mixture follow.
func (p *QwenPipeline) SetQwen4Layout(isSSM []bool) {
	p.isSSM = isSSM
	q := p.q4
	// One more than the trunk: the prediction block's, at the trunk's
	// length, when the model has one (vk/qwen4_mtp.go).
	q.attnMix = make([]*qwen4Mixer, len(isSSM)+1)
	q.ffnMix = make([]*qwen4Mixer, len(isSSM)+1)
	q.ffn = make([]*qwen4FFN, len(isSSM)+1)
	// recordQwen4 walks the feed forwards by this, as record does.
	p.ffnBlocks = make([]*qwenFFNBlock, len(isSSM))
}

// SetQwen4Mixers uploads block i's two mixers.
func (p *QwenPipeline) SetQwen4Mixers(i int, attn, ffn Qwen4Mixer) error {
	var err error
	if p.q4.attnMix[i], err = p.uploadMixer(attn); err != nil {
		return err
	}
	p.q4.ffnMix[i], err = p.uploadMixer(ffn)
	return err
}

// SetQwen4Head uploads the mixer in front of the output projection.
func (p *QwenPipeline) SetQwen4Head(m Qwen4Mixer) error {
	var err error
	p.q4.head, err = p.uploadMixer(m)
	return err
}

// pleTaps is how far back the per-layer embedding's convolution reads:
// taps at nine, six and three positions (shaders/qwen4_ple.comp).
const pleTaps = 9

// SaveQwen4History keeps, as checkpoint k of the slot in use, the rows of
// the per-layer embedding's ring that a slot at position pos reads back. It
// goes with SaveCheckpoint, which keeps the delta nets' state.
func (p *QwenPipeline) SaveQwen4History(k, pos int) error {
	return p.qwen4History(k, pos, true)
}

// RestoreQwen4History puts those rows back in the ring, where a slot back at
// position pos reads them.
func (p *QwenPipeline) RestoreQwen4History(k, pos int) error {
	return p.qwen4History(k, pos, false)
}

func (p *QwenPipeline) qwen4History(k, pos int, save bool) error {
	q, s := p.q4, p.shape
	if q == nil || q.pleHist == nil {
		return nil
	}
	if k < 0 || k >= s.Checkpoints {
		return fmt.Errorf("vk: checkpoint %d of the %d a slot keeps", k, s.Checkpoints)
	}
	row := s.Dim * s.Qwen4.Streams * 4
	return p.d.Submit(func(r *Recorder) {
		for j := 0; j < pleTaps; j++ {
			at := pos - pleTaps + j
			if at < 0 {
				continue
			}
			ring := (p.slot*q.ring + at%q.ring) * row
			ck := ((p.slot*s.Checkpoints+k)*pleTaps + j) * row
			if save {
				r.CopyFrom(q.pleCk, ck, q.pleHist, ring, row)
			} else {
				r.CopyFrom(q.pleHist, ring, q.pleCk, ck, row)
			}
		}
	})
}

// SetQwen4PLE uploads the per-layer embedding.
func (p *QwenPipeline) SetQwen4PLE(w Qwen4PLE) error {
	s := p.shape
	q := p.q4
	g := s.Qwen4
	hcw := s.Dim * g.Streams
	wide := s.width()
	q.ring = wide + 16
	var err error
	if q.pleIn, err = p.d.Host(s.Dim*wide*4, bufferUsageStorage|bufferUsageTransferSrc); err != nil {
		return err
	}
	p.owned = append(p.owned, q.pleIn)
	for _, l := range []struct {
		into  **Buffer
		bytes int
	}{
		{&q.pleEmb, s.Dim * wide * 4}, {&q.pleKey, hcw * wide * 4}, {&q.pleKeyN, hcw * wide * 4},
		{&q.pleQueryN, hcw * wide * 4}, {&q.pleValue, s.Dim * wide * 4}, {&q.pleGated, hcw * wide * 4},
		{&q.pleHist, s.slots() * q.ring * hcw * 4},
		{&q.pleCk, max(4, s.slots()*s.Checkpoints*pleTaps*hcw*4)},
	} {
		if *l.into, err = p.local(l.bytes); err != nil {
			return err
		}
	}
	for _, u := range []struct {
		into **Buffer
		data []byte
	}{
		{&q.pleKeyNorm, asBytes(w.KeyNorm)}, {&q.pleQueryNorm, asBytes(w.QueryNorm)},
		{&q.pleConvNorm, asBytes(w.ConvNorm)}, {&q.pleConvW, asBytes(w.ConvTaps)},
	} {
		if *u.into, err = p.upload(u.data); err != nil {
			return err
		}
	}
	if (w.KeyQ == nn.BF16) != (w.ValueQ == nn.BF16) {
		return fmt.Errorf("vk: the per-layer embedding's key is %v and its value %v: both BF16 or neither", w.KeyQ, w.ValueQ)
	}
	if w.KeyQ == nn.BF16 {
		for _, u := range []struct {
			into **Buffer
			data []byte
		}{{&q.pleKeyW, w.Key}, {&q.pleValueW, w.Value}} {
			if *u.into, err = p.upload(u.data); err != nil {
				return err
			}
		}
		if q.setPLEKey, err = q.bf16.NewSet([]*Buffer{q.pleKeyW, q.pleEmb, q.pleKey}); err != nil {
			return err
		}
		if q.setPLEValue, err = q.bf16.NewSet([]*Buffer{q.pleValueW, q.pleEmb, q.pleValue}); err != nil {
			return err
		}
	} else {
		q.pleQuant = true
		if q.pleEmbQ, err = p.local(s.Dim * wide); err != nil {
			return err
		}
		if q.pleEmbS, err = p.local(2 * s.Dim / quantBlock * wide * 4); err != nil {
			return err
		}
		if q.setPLEQuant, err = p.pipeQuant.NewSet([]*Buffer{q.pleEmb, q.pleEmbQ, q.pleEmbS}); err != nil {
			return err
		}
		pipe, err := p.uploadInto(&q.pleKeyW, w.Key, hcw, s.Dim, w.KeyQ)
		if err != nil {
			return fmt.Errorf("vk: the per-layer embedding's key: %w", err)
		}
		if q.setPLEKey, err = pipe.NewSet([]*Buffer{q.pleKeyW, q.pleEmbQ, q.pleEmbS, q.pleKey}); err != nil {
			return err
		}
		if pipe, err = p.uploadInto(&q.pleValueW, w.Value, s.Dim, s.Dim, w.ValueQ); err != nil {
			return fmt.Errorf("vk: the per-layer embedding's value: %w", err)
		}
		if q.setPLEValue, err = pipe.NewSet([]*Buffer{q.pleValueW, q.pleEmbQ, q.pleEmbS, q.pleValue}); err != nil {
			return err
		}
	}
	if q.setPLEKeyNorm, err = q.hc.NewSet([]*Buffer{q.pleKey, q.pleKeyN, q.hcLo, q.hcGate, q.hcInj, p.none, q.pleKeyNorm, q.hcSmall}); err != nil {
		return err
	}
	if q.setPLEQueryNorm, err = q.hc.NewSet([]*Buffer{q.hcX, q.pleQueryN, q.hcLo, q.hcGate, q.hcInj, p.none, q.pleQueryNorm, q.hcSmall}); err != nil {
		return err
	}
	if q.setPLE, err = q.ple.NewSet([]*Buffer{q.hcX, q.pleKeyN, q.pleQueryN, q.pleValue, q.pleGated,
		q.pleHist, q.pleConvW, q.pleConvNorm, p.posBuf, p.slotBuf}); err != nil {
		return err
	}
	q.hasPLE = true
	return nil
}

// AddQwen4FFN uploads block i's mixture. The routed stacks go on the card
// while it has room for them and stay in host memory after, which the
// kernels read across the bus.
func (p *QwenPipeline) AddQwen4FFN(i int, f Qwen4FFN) error {
	s := p.shape
	q := p.q4
	g := s.Qwen4
	b := &qwen4FFN{}
	var err error
	if b.router, err = p.upload(asBytes(f.Router)); err != nil {
		return err
	}
	if b.sgate, err = p.upload(asBytes(f.SharedGate)); err != nil {
		return err
	}
	if b.setRouter, err = p.pipeMatF32.NewSet([]*Buffer{b.router, p.ffnNorm, q.logits}); err != nil {
		return err
	}
	if b.setSGate, err = p.pipeMatF32.NewSet([]*Buffer{b.sgate, p.ffnNorm, q.sgLogit}); err != nil {
		return err
	}
	for _, u := range []struct {
		into       **Buffer
		set        **Set
		xq, xs, y  *Buffer
		data       []byte
		rows, cols int
		q          nn.Quant
		name       string
	}{
		{&b.shGate, &b.setShGate, p.ffnNormQ, p.ffnNormS, q.shG, f.Gate, g.SharedFFN, s.Dim, f.GateQ, "gate"},
		{&b.shUp, &b.setShUp, p.ffnNormQ, p.ffnNormS, q.shU, f.Up, g.SharedFFN, s.Dim, f.UpQ, "up"},
		{&b.shDown, &b.setShDown, q.shActQ, q.shActS, q.shOut, f.Down, s.Dim, g.SharedFFN, f.DownQ, "down"},
	} {
		pipe, perr := p.uploadInto(u.into, u.data, u.rows, u.cols, u.q)
		if perr != nil {
			return fmt.Errorf("vk: block %d's shared %s: %w", i, u.name, perr)
		}
		if *u.set, err = pipe.NewSet([]*Buffer{*u.into, u.xq, u.xs, u.y}); err != nil {
			return err
		}
	}

	srcs := [3]expertSource{
		{data: f.GateExps, q: f.GateExpsQ, rows: g.ExpertFFN, cols: s.Dim},
		{data: f.UpExps, q: f.UpExpsQ, rows: g.ExpertFFN, cols: s.Dim},
		{data: f.DownExps, q: f.DownExpsQ, rows: s.Dim, cols: g.ExpertFFN},
	}
	for k := range srcs {
		srcs[k].file = f.Files[k]
	}
	total := 0
	for k := range srcs {
		if len(srcs[k].data)%g.Experts != 0 {
			return fmt.Errorf("vk: block %d's routed stack %d is %d bytes, not %d experts", i, k, len(srcs[k].data), g.Experts)
		}
		srcs[k].fileBytes = len(srcs[k].data) / g.Experts
		one, err := srcs[k].layout(0)
		if err != nil {
			return fmt.Errorf("vk: block %d's routed stack %d: %w", i, k, err)
		}
		srcs[k].cardBytes = len(one)
		total += srcs[k].cardBytes * g.Experts
	}
	if !q.planned {
		return fmt.Errorf("vk: PlanQwen4Experts comes before the mixtures")
	}
	b.resident = q.resident[i]
	if os.Getenv("GOLEM_QWEN4_VERBOSE") != "" {
		fmt.Fprintf(os.Stderr, "vk: qwen4 block %d stacks %d MiB, card free %d MiB, resident %v\n",
			i, total>>20, p.d.DeviceLocalFree()>>20, b.resident)
	}
	for k, src := range srcs {
		if b.resident {
			layout, err := routedLayout(src.q, src.data, src.rows*g.Experts, src.cols)
			if err != nil {
				return fmt.Errorf("vk: block %d's routed stack %d: %w", i, k, err)
			}
			b.pools[k], err = p.upload(layout)
			if err != nil {
				return fmt.Errorf("vk: block %d's routed stack %d: %w", i, k, err)
			}
			continue
		}
		b.src[k] = src
		stage := q.staging[k]
		// Copied from as well as read: CheckQwen4Slots reads a cache back.
		if b.pools[k], err = p.d.Local(src.cardBytes*q.slots, bufferUsageStorage|bufferUsageTransferSrc); err == nil {
			p.owned = append(p.owned, b.pools[k])
		}
		if err != nil {
			return fmt.Errorf("vk: block %d's cache %d: %w", i, k, err)
		}
		fill := q.fill
		if src.fileBytes%4 == 0 && src.fileBytes*q.maxFetch <= stage.Size() {
			if b.repack[k], err = q.repack.get(src.q, src.rows, src.cols); err != nil {
				return err
			}
			if b.repack[k] != nil {
				fill = b.repack[k]
			}
		}
		if b.setFill[k], err = fill.NewSet([]*Buffer{stage, b.pools[k], q.fills}); err != nil {
			return err
		}
		if b.setArenaFromStaging[k], err = fill.NewSet([]*Buffer{stage, q.arena[k], q.fills}); err != nil {
			return err
		}
		if b.setArenaFromCache[k], err = q.fill.NewSet([]*Buffer{b.pools[k], q.arena[k], q.arenaFills}); err != nil {
			return err
		}
		if b.setWarm[k], err = q.fill.NewSet([]*Buffer{q.arena[k], b.pools[k], q.warmFills}); err != nil {
			return err
		}
	}
	if !b.resident {
		b.where = make([]int, g.Experts)
		for e := range b.where {
			b.where[e] = -1
		}
		b.holds = make([]int, q.slots)
		for k := range b.holds {
			b.holds[k] = -1
		}
		b.wanted = make([]int64, q.slots)
	}
	for k, u := range []struct {
		into  **Set
		xq    *Buffer
		xs    *Buffer
		y     *Buffer
		quant nn.Quant
	}{
		{&b.setGate, p.ffnNormQ, p.ffnNormS, q.gOut, f.GateExpsQ},
		{&b.setUp, p.ffnNormQ, p.ffnNormS, q.uOut, f.UpExpsQ},
		{&b.setDown, q.actQ, q.actS, q.down, f.DownExpsQ},
	} {
		pipe, perr := q.routed.get(u.quant)
		if perr != nil {
			return fmt.Errorf("vk: block %d: %w", i, perr)
		}
		if *u.into, err = pipe.NewSet([]*Buffer{b.pools[k], u.xq, u.xs, u.y, q.ids}); err != nil {
			return err
		}
	}
	for k, u := range []struct {
		into  **Set
		xq    *Buffer
		xs    *Buffer
		y     *Buffer
		quant nn.Quant
	}{
		{&b.byGate, p.ffnNormQ, p.ffnNormS, q.gOut, f.GateExpsQ},
		{&b.byUp, p.ffnNormQ, p.ffnNormS, q.uOut, f.UpExpsQ},
		{&b.byDown, q.actQ, q.actS, q.down, f.DownExpsQ},
	} {
		pipe, perr := q.routed.byExpert(u.quant)
		if perr != nil {
			return fmt.Errorf("vk: block %d: %w", i, perr)
		}
		pool := b.pools[k]
		if !b.resident {
			pool = q.arena[k]
		}
		if *u.into, err = pipe.NewSet([]*Buffer{pool, u.xq, u.xs, u.y, q.counts, q.pairs, q.plan}); err != nil {
			return err
		}
	}
	q.ffn[i] = b
	return nil
}

// RoutedExpertBytes is what one expert of a routed stack occupies on the
// card, given that expert's bytes as the file holds them.
func RoutedExpertBytes(q nn.Quant, one []byte, rows, cols int) (int, error) {
	l, err := routedLayout(q, one, rows, cols)
	return len(l), err
}

// PlanQwen4Experts decides which blocks keep their whole stacks on the card
// and how many slots every other block's cache gets, from one expert's bytes
// on the card in each block (its three matrices together).
//
// A resident block costs nothing a token; a cached one costs a round trip to
// the host, for the host to see what the router picked and send what the
// cache lacks. So the plan keeps as many blocks resident as leave the others
// a cache of `want` slots each, and spends whatever is left on more slots.
// GOLEM_QWEN4_SLOTS and GOLEM_QWEN4_RESIDENT override either side.
func (p *QwenPipeline) PlanQwen4Experts(stacks [][3]int) error {
	s := p.shape
	q := p.q4
	g := s.Qwen4
	blocks := len(stacks)
	expert := make([]int, blocks)
	var largest [3]int
	for i, st := range stacks {
		for k, n := range st {
			expert[i] += n
			// The staging and the arena serve cached blocks, which the
			// prediction block past the trunk never is.
			if i < len(p.isSSM) {
				largest[k] = max(largest[k], n)
			}
		}
	}
	// What stays free: the driver's own, the passes' programs, and a desktop.
	margin := 768 << 20
	if v := envInt("GOLEM_QWEN4_MARGIN_MIB"); v > 0 {
		margin = v << 20
	}
	free := int(p.d.DeviceLocalFree()) - margin
	// The arena a wide pass lays one cached block out in, whole.
	arena := g.Experts * (largest[0] + largest[1] + largest[2])
	want := 128
	if v := envInt("GOLEM_QWEN4_SLOTS"); v > 0 {
		want = min(v, g.Experts)
	}
	// The blocks with the largest experts are the ones kept whole: what a
	// cache saves is a share of a block, and a larger block's share is more.
	order := make([]int, blocks)
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, b int) bool { return expert[order[a]] > expert[order[b]] })
	// A block past the trunk is the prediction block's: it is resident
	// whatever the rest gets, because a draft is a pass of its own and a cut
	// in it would be a second round trip to the host for one token.
	trunk := min(len(p.isSSM), blocks)
	forced := 0
	for i := trunk; i < blocks; i++ {
		forced += expert[i] * g.Experts
	}
	order = slices.DeleteFunc(order, func(i int) bool { return i >= trunk })
	used := arena + forced
	for _, i := range order {
		used += expert[i] * want
	}
	resident := 0
	for _, i := range order {
		grow := expert[i] * (g.Experts - want)
		if used+grow > free {
			break
		}
		used += grow
		resident++
	}
	if v, ok := envSet("GOLEM_QWEN4_RESIDENT"); ok {
		resident = min(max(v, 0), trunk)
	}
	if resident == trunk {
		arena = 0
	}
	q.resident = make([]bool, blocks)
	cachedBytes, residentBytes := 0, forced
	for i := trunk; i < blocks; i++ {
		q.resident[i] = true
	}
	for k, i := range order {
		if k < resident {
			q.resident[i] = true
			residentBytes += expert[i] * g.Experts
		} else {
			cachedBytes += expert[i]
		}
	}
	slots := g.Experts
	if cachedBytes > 0 {
		slots = min(g.Experts, (free-residentBytes-arena)/cachedBytes)
		if v := envInt("GOLEM_QWEN4_SLOTS"); v > 0 {
			slots = min(slots, v)
		}
	}
	if resident < trunk && slots < g.Used*narrowWidth {
		return fmt.Errorf("vk: the card has room for %d expert slots a block, and a narrow pass wants %d", slots, g.Used*narrowWidth)
	}
	q.planned, q.residentBlocks, q.slots = true, resident, slots
	blocks = trunk
	q.keepPages = planPages(cachedBytes * g.Experts)
	// The staging holds every miss of one block: a narrow pass's picks, or
	// a wide pass's whole block.
	q.maxFetch = g.Experts
	var err error
	if q.fill, err = p.d.NewPipeline(moeFillSPIRV, 3, uint32(unsafe.Sizeof(fillPush{}))); err != nil {
		return err
	}
	if q.scatter, err = p.d.NewPipeline(moeScatterSPIRV, 4, uint32(unsafe.Sizeof(scatterPush{}))); err != nil {
		return err
	}
	w := s.width()
	for _, l := range []struct {
		into  **Buffer
		bytes int
	}{
		{&q.counts, g.Experts * 4}, {&q.pairs, g.Experts * w * 4},
		{&q.plan, (1 + 2*q.planEntries()) * 4},
	} {
		if *l.into, err = p.local(l.bytes); err != nil {
			return err
		}
	}
	if q.setScatter, err = q.scatter.NewSet([]*Buffer{q.ids, q.counts, q.pairs, q.plan}); err != nil {
		return err
	}
	for k := range q.arena {
		q.arena[k], q.staging[k] = p.none, p.none
		if resident == blocks {
			continue
		}
		if q.staging[k], err = p.d.Staging(q.maxFetch*largest[k], bufferUsageStorage); err != nil {
			return err
		}
		p.owned = append(p.owned, q.staging[k])
		if q.arena[k], err = p.local(g.Experts * largest[k]); err != nil {
			return err
		}
	}
	for _, into := range []**Buffer{&q.fills, &q.arenaFills, &q.warmFills} {
		if *into, err = p.d.Host((1+2*q.maxFetch)*4, bufferUsageStorage); err != nil {
			return err
		}
		p.owned = append(p.owned, *into)
	}
	if q.slotIDs, err = p.d.Host(g.Used*w*4, bufferUsageStorage|bufferUsageTransferSrc); err != nil {
		return err
	}
	if q.idsBack, err = p.d.Readback(g.Used*w*4, bufferUsageStorage); err != nil {
		return err
	}
	p.owned = append(p.owned, q.slotIDs, q.idsBack)
	if os.Getenv("GOLEM_QWEN4_VERBOSE") != "" {
		fmt.Fprintf(os.Stderr, "vk: qwen4 plan: %d MiB free, %d resident blocks, %d slots for each of the other %d, arena %d MiB, %d MiB of memory available for %d MiB of stacks, keep pages %v\n",
			free>>20, resident, slots, blocks-resident, arena>>20, memAvailable()>>20, cachedBytes*g.Experts>>20, q.keepPages)
	}
	return nil
}

// planPages says whether the page cache can keep the whole of the stacks
// the card only caches, `host` bytes of them. When it can, the hints that keep
// it the complement of the card's cache only throw away pages a later miss
// reads from the disk again. The test is the memory available now, less a
// headroom for everything else the machine runs. GOLEM_QWEN4_KEEP_PAGES=0 or 1
// overrides it.
func planPages(host int) bool {
	if v, ok := envSet("GOLEM_QWEN4_KEEP_PAGES"); ok {
		return v != 0
	}
	avail := memAvailable()
	return avail > 0 && int64(host)+headroomBytes <= avail
}

// headroomBytes is what planPages leaves to the rest of the machine. It was
// 4 GiB, which a 32 GB desktop stands right on: one run kept the pages, the
// next dropped nine gigabytes of them, and the one after read those from the
// disk. Being wrong costs more on that side. With 3 GiB taken by another
// process, keeping them still drew 33 to 46 tokens a second against 23
// (Qwen4-35B-A3B, 2026-12-22).
const headroomBytes = 2 << 30

// narrowWidth is the widest pass read by column. A wider one reads its
// experts by expert, through the scatter, and a cached block's whole stacks
// through the arena.
var narrowWidth = func() int {
	if v := envInt("GOLEM_QWEN4_NARROW"); v > 0 {
		return v
	}
	return 4
}()

// planEntries is the most entries the scatter's plan can hold at the
// pipeline's width: one an expert, and one more per byExpertColumns picks.
func (q *qwen4State) planEntries() int {
	return q.experts + q.used*q.width/byExpertColumns
}

// CacheWidth is the widest pass the pipeline serves. A narrow pass's picks
// must fit in a block's slots; a wide one lays cached blocks out whole.
func (p *QwenPipeline) CacheWidth() int { return p.shape.width() }

func envInt(name string) int {
	v, _ := envSet(name)
	return v
}

func envSet(name string) (int, bool) {
	v, ok := os.LookupEnv(name)
	if !ok {
		return 0, false
	}
	n, err := strconv.Atoi(v)
	if err != nil {
		return 0, false
	}
	return n, true
}

// BlockResident says whether block i keeps its whole stacks on the card.
func (p *QwenPipeline) BlockResident(i int) bool {
	f := p.q4.ffn[i]
	return f != nil && f.resident
}

// ResidentExperts is how many blocks keep their routed stacks on the card.
func (p *QwenPipeline) ResidentExperts() int {
	n := 0
	for _, f := range p.q4.ffn {
		if f != nil && f.resident {
			n++
		}
	}
	return n
}

// ForwardQwen4 is ForwardSlots with the per-layer embedding's rows beside the
// token embeddings: ples[c] is column c's gathered n-gram vector.
func (p *QwenPipeline) ForwardQwen4(xs, ples [][]float32, at []QwenPlace, slots []int) ([][]float32, error) {
	return p.forwardQwen4(xs, ples, at, slots, false)
}

// ForwardQwen4Speculative is ForwardQwen4 for one conversation's committed
// column and the drafts after it: the delta nets' state is copied aside at
// the start of every drafted column, for RestoreStateAt.
func (p *QwenPipeline) ForwardQwen4Speculative(xs, ples [][]float32, at []QwenPlace) ([][]float32, error) {
	return p.forwardQwen4(xs, ples, at, nil, true)
}

func (p *QwenPipeline) forwardQwen4(xs, ples [][]float32, at []QwenPlace, slots []int, speculative bool) ([][]float32, error) {
	q := p.q4
	if q == nil {
		return nil, fmt.Errorf("vk: this pipeline is not Qwen4's")
	}
	if q.hasPLE {
		if len(ples) != len(xs) {
			return nil, fmt.Errorf("vk: %d columns and %d per-layer embeddings", len(xs), len(ples))
		}
		in := q.pleIn.Floats()
		for c, e := range ples {
			copy(in[c*p.shape.Dim:(c+1)*p.shape.Dim], e)
		}
	}
	runs, err := p.stagePass(xs, at, slots)
	if err != nil {
		return nil, err
	}
	return p.runQwen4(runs, len(xs), speculative)
}

// recordMixer is one hyper-connection mixer: the streams in, the sublayer's
// input out in floats (into the mix set's y) and in Q8_0 when quant says so.
func (p *QwenPipeline) recordMixer(r *Recorder, x *qwen4Mixer, mix, quant *Set, columns int) {
	s := p.shape
	q := p.q4
	g := s.Qwen4
	hcw := s.Dim * g.Streams
	cols := uint32(columns)
	norm := hcPush{Mode: 0, Columns: cols, LoStride: uint32(x.rows), Eps: s.Eps}
	r.DispatchColumns(x.setNorm, uint32(g.Streams), cols, unsafe.Pointer(&norm))
	r.Barrier()
	if x.downBF16 {
		p.productK(r, x.setDown, x.rows, columns, matvecKPush{Dim: uint32(x.rows), FFN: uint32(hcw)})
	} else {
		qp := swigluPush{N: uint32(hcw), Columns: cols}
		r.Dispatch(q.setQuantNorm, uint32((hcw/quantBlock*columns+255)/256), unsafe.Pointer(&qp))
		r.Barrier()
		p.product(r, x.setDown, x.rows, columns, moePush{dim: uint32(x.rows), ffn: uint32(hcw), used: 1})
	}
	r.Barrier()
	gate := hcPush{Mode: 1, Columns: cols, LoStride: uint32(x.rows), Eps: s.Eps}
	r.Dispatch(q.setGateStep, cols, unsafe.Pointer(&gate))
	r.Barrier()
	if x.upBF16 {
		p.productK(r, x.setUp, hcw, columns, matvecKPush{Dim: uint32(hcw), FFN: uint32(g.Rank)})
	} else {
		qs := swigluPush{N: uint32(g.Rank), Columns: cols}
		r.Dispatch(q.setQuantSmall, uint32((g.Rank/quantBlock*columns+255)/256), unsafe.Pointer(&qs))
		r.Barrier()
		p.product(r, x.setUp, hcw, columns, moePush{dim: uint32(hcw), ffn: uint32(g.Rank), used: 1})
	}
	r.Barrier()
	m := hcPush{Mode: 2, Columns: cols, LoStride: uint32(x.rows), Eps: s.Eps}
	r.Dispatch(mix, uint32((s.Dim*columns+255)/256), unsafe.Pointer(&m))
	r.Barrier()
	if quant != nil {
		qo := swigluPush{N: uint32(s.Dim), Columns: cols}
		r.Dispatch(quant, uint32((s.Dim/quantBlock*columns+255)/256), unsafe.Pointer(&qo))
		r.Barrier()
	}
}

// recordCombine puts a sublayer's answer back into the four streams.
func (p *QwenPipeline) recordCombine(r *Recorder, set *Set, columns int) {
	s := p.shape
	hcw := s.Dim * s.Qwen4.Streams
	c := hcPush{Mode: 3, Columns: uint32(columns)}
	r.Dispatch(set, uint32((hcw*columns+255)/256), unsafe.Pointer(&c))
	r.Barrier()
}

// recordPLE adds the per-layer embedding into the streams.
func (p *QwenPipeline) recordPLE(r *Recorder, columns int) {
	s := p.shape
	q := p.q4
	g := s.Qwen4
	hcw := s.Dim * g.Streams
	cols := uint32(columns)
	if q.pleQuant {
		qp := swigluPush{N: uint32(s.Dim), Columns: cols}
		r.Dispatch(q.setPLEQuant, uint32((s.Dim/quantBlock*columns+255)/256), unsafe.Pointer(&qp))
		r.Barrier()
		p.product(r, q.setPLEKey, hcw, columns, moePush{dim: uint32(hcw), ffn: uint32(s.Dim), used: 1})
		p.product(r, q.setPLEValue, s.Dim, columns, moePush{dim: uint32(s.Dim), ffn: uint32(s.Dim), used: 1})
	} else {
		p.productK(r, q.setPLEKey, hcw, columns, matvecKPush{Dim: uint32(hcw), FFN: uint32(s.Dim)})
		p.productK(r, q.setPLEValue, s.Dim, columns, matvecKPush{Dim: uint32(s.Dim), FFN: uint32(s.Dim)})
	}
	qn := hcPush{Mode: 0, Columns: cols, Eps: s.Eps}
	r.DispatchColumns(q.setPLEQueryNorm, uint32(g.Streams), cols, unsafe.Pointer(&qn))
	r.Barrier()
	r.DispatchColumns(q.setPLEKeyNorm, uint32(g.Streams), cols, unsafe.Pointer(&qn))
	r.Barrier()
	for mode := uint32(0); mode < 2; mode++ {
		pp := plePush{Mode: mode, Columns: cols, Ring: uint32(q.ring), Eps: s.Eps}
		r.DispatchColumns(q.setPLE, uint32(g.Streams), cols, unsafe.Pointer(&pp))
		r.Barrier()
	}
	pp := plePush{Mode: 2, Columns: cols, Ring: uint32(q.ring), Eps: s.Eps}
	r.Dispatch(q.setPLE, uint32((hcw*columns+255)/256), unsafe.Pointer(&pp))
	r.Barrier()
}

// recordMoEFront is block i's mixture up to the pick: the router, the shared
// expert's gate and up, and which experts each column wants.
func (p *QwenPipeline) recordMoEFront(r *Recorder, i, columns int) {
	s := p.shape
	q := p.q4
	g := s.Qwen4
	b := q.ffn[i]
	cols := uint32(columns)
	p.productK(r, b.setRouter, g.Experts, columns, matvecKPush{Dim: uint32(g.Experts), FFN: uint32(s.Dim)})
	p.productK(r, b.setSGate, 1, columns, matvecKPush{Dim: 1, FFN: uint32(s.Dim)})
	shared := moePush{dim: uint32(g.SharedFFN), ffn: uint32(s.Dim), used: 1}
	p.product(r, b.setShGate, g.SharedFFN, columns, shared)
	p.product(r, b.setShUp, g.SharedFFN, columns, shared)
	r.Barrier()
	pick := routerPush{n: uint32(s.Dim), experts: uint32(g.Experts), used: uint32(g.Used), columns: cols}
	r.DispatchColumns(q.setPick, 1, cols, unsafe.Pointer(&pick))
	act := swigluPush{N: uint32(g.SharedFFN), Columns: cols}
	r.Dispatch(q.setShAct, uint32((g.SharedFFN/quantBlock*columns+255)/256), unsafe.Pointer(&act))
	r.Barrier()
}

// recordMoEBack is the rest of block i's mixture: the chosen experts, the
// shared expert's down, and the sum into ffnOut.
func (p *QwenPipeline) recordMoEBack(r *Recorder, i, columns int) {
	s := p.shape
	q := p.q4
	g := s.Qwen4
	b := q.ffn[i]
	cols := uint32(columns)
	wide := columns > narrowWidth
	entries := uint32(q.experts + q.used*columns/byExpertColumns)
	if wide {
		scat := scatterPush{columns: cols, used: uint32(g.Used), experts: uint32(g.Experts),
			cap: uint32(q.width), bn: byExpertColumns}
		r.Dispatch(q.setScatter, 1, unsafe.Pointer(&scat))
		r.Barrier()
		up := moePush{dim: uint32(g.ExpertFFN), ffn: uint32(s.Dim), used: uint32(g.Used), cap: uint32(q.width)}
		r.DispatchColumns(b.byGate, uint32(g.ExpertFFN/routedOuts), entries, unsafe.Pointer(&up))
		r.DispatchColumns(b.byUp, uint32(g.ExpertFFN/routedOuts), entries, unsafe.Pointer(&up))
	} else {
		for c := 0; c < columns; c++ {
			up := moePush{dim: uint32(g.ExpertFFN), ffn: uint32(s.Dim), used: uint32(g.Used), col: uint32(c)}
			r.DispatchColumns(b.setGate, uint32(g.ExpertFFN/routedOuts), uint32(g.Used), unsafe.Pointer(&up))
			r.DispatchColumns(b.setUp, uint32(g.ExpertFFN/routedOuts), uint32(g.Used), unsafe.Pointer(&up))
		}
	}
	p.product(r, b.setShDown, s.Dim, columns, moePush{dim: uint32(s.Dim), ffn: uint32(g.SharedFFN), used: 1})
	r.Barrier()
	ra := swigluPush{N: uint32(g.ExpertFFN), Columns: uint32(g.Used * columns)}
	r.Dispatch(q.setAct, uint32((g.ExpertFFN/quantBlock*g.Used*columns+255)/256), unsafe.Pointer(&ra))
	r.Barrier()
	if wide {
		dn := moePush{dim: uint32(s.Dim), ffn: uint32(g.ExpertFFN), used: uint32(g.Used), act: 1, cap: uint32(q.width)}
		r.DispatchColumns(b.byDown, uint32(s.Dim/routedOuts), entries, unsafe.Pointer(&dn))
	} else {
		for c := 0; c < columns; c++ {
			dn := moePush{dim: uint32(s.Dim), ffn: uint32(g.ExpertFFN), used: uint32(g.Used), act: 1, col: uint32(c)}
			r.DispatchColumns(b.setDown, uint32(s.Dim/routedOuts), uint32(g.Used), unsafe.Pointer(&dn))
		}
	}
	r.Barrier()
	cp := q4CombinePush{Dim: uint32(s.Dim), Used: uint32(g.Used), Columns: cols}
	r.Dispatch(q.setCombine, uint32((s.Dim*columns+255)/256), unsafe.Pointer(&cp))
	r.Barrier()
}

// recordFetch sends block i's misses from the staging into its cache, and the
// picks as slots into the ids the expert kernels read.
func (p *QwenPipeline) recordFetch(r *Recorder, i, columns int) {
	q := p.q4
	b := q.ffn[i]
	picks := p.shape.Qwen4.Used * columns
	fetches := min(q.maxFetch, picks)
	if columns > narrowWidth {
		// The whole of what the pass picked into the arena: the slots the
		// cache has on the card's side, the rest from the staging. The ids
		// stay experts, which is what the arena is indexed by.
		for k := range b.setFill {
			fp := fillPush{Words: uint32(b.src[k].cardBytes / 4), Groups: fillGroups}
			r.Dispatch(b.setArenaFromCache[k], uint32(fetches*fillGroups), unsafe.Pointer(&fp))
			b.recordStagingFill(r, k, b.setArenaFromStaging[k], fetches)
		}
		r.Barrier()
		return
	}
	for k := range b.setFill {
		b.recordStagingFill(r, k, b.setFill[k], fetches)
	}
	r.Copy(q.ids, 0, q.slotIDs, picks*4)
	r.Barrier()
}

// warmColumns is how many of a wide pass's last columns leave their experts
// in the cache: the tokens generated after a prompt pick mostly what its end
// picked.
const warmColumns = 4

// recordWarm copies the experts the last columns of a wide pass picked from
// the arena into the slots admitQwen4 gave them, after the block has read
// the arena and before the next cached block overwrites it.
func (p *QwenPipeline) recordWarm(r *Recorder, i int) {
	b := p.q4.ffn[i]
	r.Barrier()
	for k := range b.setWarm {
		fp := fillPush{Words: uint32(b.src[k].cardBytes / 4), Groups: fillGroups}
		r.Dispatch(b.setWarm[k], uint32(p.q4.maxFetch*fillGroups), unsafe.Pointer(&fp))
	}
	r.Barrier()
}

// recordStagingFill sends stack k's misses from the staging through set:
// laid out by the card when the stack has a repacker, copied when the host
// laid them out.
func (b *qwen4FFN) recordStagingFill(r *Recorder, k int, set *Set, fetches int) {
	if b.repack[k] != nil {
		rp, groups := b.src[k].push()
		r.Dispatch(set, uint32(fetches)*groups, unsafe.Pointer(&rp))
		return
	}
	fp := fillPush{Words: uint32(b.src[k].cardBytes / 4), Groups: fillGroups}
	r.Dispatch(set, uint32(fetches*fillGroups), unsafe.Pointer(&fp))
}

// recordQwen4 is record for Qwen4: one pass, every block, one submission.
// With a cache, the pass is cut after every cached block's pick, and seg
// names which piece to record; -1 records the whole of it.
func (p *QwenPipeline) recordQwen4(r *Recorder, runs []span, snapAt int) {
	p.recordQwen4Seg(r, runs, snapAt, -1)
}

func (p *QwenPipeline) recordQwen4Seg(r *Recorder, runs []span, snapAt, want int) {
	s := p.shape
	q := p.q4
	columns := widthOf(runs)
	hcw := s.Dim * s.Qwen4.Streams
	seg := 0
	on := func() bool { return want < 0 || seg == want }

	tl := p.tl
	if on() {
		if tl != nil {
			tl.Reset(r)
			tl.Stamp(r, "start")
		}
		r.Copy(p.xs, 0, p.xin, s.Dim*columns*4)
		if q.hasPLE {
			r.Copy(q.pleEmb, 0, q.pleIn, s.Dim*columns*4)
		}
		p.copyPlaces(r, columns)
		r.Barrier()
		expand := hcPush{Mode: 4, Columns: uint32(columns)}
		r.Dispatch(q.setExpand, uint32((hcw*columns+255)/256), unsafe.Pointer(&expand))
		r.Barrier()
	}
	for i := range p.isSSM {
		if on() {
			if q.hasPLE && i == s.Qwen4.PLEBlock {
				p.recordPLE(r, columns)
				tl.Stamp(r, "ple")
			}
			p.recordMixer(r, q.attnMix[i], q.setMixAttn, p.q4quantNormed(), columns)
			tl.Stamp(r, "hc attn")
			if p.isSSM[i] {
				p.recordSSM(r, p.ssmBlocks[i], runs, snapAt)
			} else {
				p.recordIndex(r, i, columns)
				p.recordAttn(r, p.attnBlocks[i], runs)
			}
			r.Barrier()
			tl.Stamp(r, "mixer")
			p.recordCombine(r, q.setCombineMix, columns)
			p.recordMixer(r, q.ffnMix[i], q.setMixFFN, q.setQuantFFN, columns)
			tl.Stamp(r, "hc ffn")
			p.recordMoEFront(r, i, columns)
			if q.ffn[i].resident || want < 0 {
				tl.Stamp(r, "moe front")
			}
		}
		if !q.ffn[i].resident && want >= 0 {
			if on() {
				r.Copy(q.idsBack, 0, q.ids, s.Qwen4.Used*columns*4)
			}
			if on() {
				tl.Stamp(r, "moe front")
			}
			seg++
			if on() {
				// The host's turn between the two pieces lands here.
				tl.Stamp(r, "host gap")
				p.recordFetch(r, i, columns)
				tl.Stamp(r, "fetch")
			}
		}
		if on() {
			p.recordMoEBack(r, i, columns)
			if !q.ffn[i].resident && want >= 0 && columns > narrowWidth {
				p.recordWarm(r, i)
			}
			tl.Stamp(r, "moe")
			p.recordCombine(r, q.setCombineFFN, columns)
		}
	}
	if on() {
		p.recordMixer(r, q.head, q.setMixHead, nil, columns)
		tl.Stamp(r, "head mix")
		if q.mtp != nil {
			p.recordQwen4MTP(r, runs, columns, true, false)
		}
	}
}

// cuts is the blocks a pass is cut after: the ones with a cache.
func (p *QwenPipeline) cuts() []int {
	var out []int
	for i, f := range p.q4.ffn {
		if f != nil && !f.resident {
			out = append(out, i)
		}
	}
	return out
}

// runQwen4 runs a staged pass piece by piece, filling each cached block's
// cache between the pieces.
func (p *QwenPipeline) runQwen4(runs []span, columns int, speculative bool) ([][]float32, error) {
	p.q4.preload.enter()
	defer p.q4.preload.leave()
	cuts := p.cuts()
	if len(cuts) == 0 {
		return p.runPass(runs, columns, speculative)
	}
	if columns > p.CacheWidth() {
		return nil, fmt.Errorf("vk: a pass of %d columns, and the expert cache serves %d", columns, p.CacheWidth())
	}
	if p.pass == nil {
		p.pass = map[string]*Program{}
	}
	base := shapeKey(runs)
	snapAt := int(noSnapshot)
	if speculative {
		if columns < 2 || len(runs) > 1 || columns-1 > p.shape.depth() {
			return nil, fmt.Errorf("vk: a speculative pass is one conversation's committed column and one to %d drafted ones, given %d columns", p.shape.depth(), columns)
		}
		snapAt = 1
		base += "?"
	}
	p.snaps = columns - 1
	for seg := 0; seg <= len(cuts); seg++ {
		key := fmt.Sprintf("%s#%d", base, seg)
		prog, ok := p.pass[key]
		if !ok {
			if len(p.pass) >= programCap*(len(cuts)+1) {
				p.forgetPasses()
				p.pass = map[string]*Program{}
			}
			var err error
			if prog, err = p.d.Compile(func(r *Recorder) { p.recordQwen4Seg(r, runs, snapAt, seg) }); err != nil {
				return nil, err
			}
			p.pass[key] = prog
		}
		t0 := time.Now()
		if err := prog.Run(); err != nil {
			return nil, err
		}
		t1 := time.Now()
		p.q4.runTime += t1.Sub(t0)
		if seg < len(cuts) {
			if err := p.admitQwen4(p.q4.ffn[cuts[seg]], columns); err != nil {
				return nil, err
			}
			p.q4.admitTime += time.Since(t1)
		}
	}
	out := make([][]float32, columns)
	normed := p.stage.Floats()
	for c := range out {
		out[c] = normed[c*p.shape.Dim : (c+1)*p.shape.Dim]
	}
	return out, nil
}

// admitQwen4 turns the picks the card read back into slots of block b's
// cache, evicting the slot wanted longest ago for every miss, and lays the
// misses out into the staging for the next piece to send.
func (p *QwenPipeline) admitQwen4(b *qwen4FFN, columns int) error {
	q := p.q4
	g := p.shape.Qwen4
	picks := g.Used * columns
	ids := unsafe.Slice((*int32)(unsafe.Pointer(&q.idsBack.Bytes()[0])), picks)
	slots := unsafe.Slice((*int32)(unsafe.Pointer(&q.slotIDs.Bytes()[0])), picks)
	fills := unsafe.Slice((*int32)(unsafe.Pointer(&q.fills.Bytes()[0])), 1+2*q.maxFetch)
	start := b.clock + 1
	var misses, evicted []int
	var dests []int32
	if columns > narrowWidth {
		// A wide pass lays the block out whole in the arena: every expert it
		// picked, once, from the cache where the cache has it.
		arena := unsafe.Slice((*int32)(unsafe.Pointer(&q.arenaFills.Bytes()[0])), 1+2*q.maxFetch)
		seen := make([]bool, g.Experts)
		hits := 0
		for i := 0; i < picks; i++ {
			e := int(ids[i])
			if e < 0 || e >= g.Experts {
				return fmt.Errorf("vk: the router picked expert %d of %d", e, g.Experts)
			}
			if seen[e] {
				continue
			}
			seen[e] = true
			if sl := b.where[e]; sl >= 0 {
				arena[1+2*hits], arena[2+2*hits] = int32(sl), int32(e)
				hits++
				continue
			}
			misses, dests = append(misses, e), append(dests, int32(e))
		}
		arena[0] = int32(hits)
		p.warmFrom(b, ids, columns)
		return p.layMisses(b, misses, dests, fills)
	}
	for i := 0; i < picks; i++ {
		e := int(ids[i])
		if e < 0 || e >= g.Experts {
			return fmt.Errorf("vk: the router picked expert %d of %d", e, g.Experts)
		}
		sl := b.where[e]
		if sl < 0 {
			// The slot wanted longest ago, and never one this pass has
			// already given out: a column later in the pass may not take a
			// slot an earlier one reads.
			victim := -1
			for k, when := range b.wanted {
				if when < start && (victim < 0 || when < b.wanted[victim]) {
					victim = k
				}
			}
			if victim < 0 || len(misses) >= q.maxFetch {
				return fmt.Errorf("vk: a pass wants more experts than the %d slots of a block's cache", len(b.wanted))
			}
			if had := b.holds[victim]; had >= 0 {
				b.where[had] = -1
				evicted = append(evicted, had)
			}
			b.holds[victim], b.where[e] = e, victim
			misses, dests = append(misses, e), append(dests, int32(victim))
			sl = victim
		}
		b.clock++
		b.wanted[sl] = b.clock
		slots[i] = int32(sl)
	}
	q.fetched += len(misses)
	q.picked += picks
	if err := p.layMisses(b, misses, dests, fills); err != nil {
		return err
	}
	q.advise(b, misses, false)
	q.advise(b, evicted, true)
	return nil
}

// warmFrom gives a slot to every expert the last warmColumns columns of a
// wide pass picked, evicting the slot wanted longest ago, and lists the
// copies recordWarm makes. The slots are read by this pass only before the
// copies land, when the block's arena is filled.
func (p *QwenPipeline) warmFrom(b *qwen4FFN, ids []int32, columns int) {
	q := p.q4
	used := p.shape.Qwen4.Used
	warm := unsafe.Slice((*int32)(unsafe.Pointer(&q.warmFills.Bytes()[0])), 1+2*q.maxFetch)
	n := 0
	start := b.clock + 1
	var took, evicted []int
	// A slot nobody holds yet takes any expert the pass read: a cache
	// starts empty, and the first prompt fills it instead of the tokens
	// after it, one miss at a time.
	free := 0
	for i := 0; i < columns*used && n < q.maxFetch; i++ {
		e := int(ids[i])
		if b.where[e] >= 0 {
			continue
		}
		for free < len(b.holds) && b.holds[free] >= 0 {
			free++
		}
		if free == len(b.holds) {
			break
		}
		b.holds[free], b.where[e] = e, free
		b.clock++
		b.wanted[free] = b.clock
		took = append(took, e)
		warm[1+2*n], warm[2+2*n] = int32(e), int32(free)
		n++
	}
	for i := max(0, columns-warmColumns) * used; i < columns*used; i++ {
		e := int(ids[i])
		sl := b.where[e]
		if sl < 0 {
			// Never a slot this list already fills: two copies into one
			// slot would race.
			sl = -1
			for k, when := range b.wanted {
				if when < start && (sl < 0 || when < b.wanted[sl]) {
					sl = k
				}
			}
			if sl < 0 {
				continue
			}
			if had := b.holds[sl]; had >= 0 {
				b.where[had] = -1
				evicted = append(evicted, had)
			}
			b.holds[sl], b.where[e] = e, sl
			took = append(took, e)
			warm[1+2*n], warm[2+2*n] = int32(e), int32(sl)
			n++
		}
		b.clock++
		b.wanted[sl] = b.clock
	}
	warm[0] = int32(n)
	q.advise(b, took, false)
	q.advise(b, evicted, true)
}

// layMisses puts the missed experts into the staging in expert order and
// writes the fills list to match: the file's bytes for a stack the card lays
// out, the host's layout for the others.
func (p *QwenPipeline) layMisses(b *qwen4FFN, misses []int, dests []int32, fills []int32) error {
	fills[0] = int32(len(misses))
	if len(misses) == 0 {
		return nil
	}
	sortMisses(misses, dests)
	for n, d := range dests {
		fills[1+2*n], fills[2+2*n] = int32(n), d
	}
	return p.stageExperts(b, misses)
}

// stageExperts puts the experts, sorted, into b's staging, expert n of the
// list n deep.
func (p *QwenPipeline) stageExperts(b *qwen4FFN, misses []int) error {
	q := p.q4
	t0 := time.Now()
	var raw []expertSource
	var rawStaging [][]byte
	var hosted []int
	for k := range b.src {
		if b.repack[k] != nil {
			raw = append(raw, b.src[k])
			rawStaging = append(rawStaging, q.staging[k].Bytes())
		} else {
			hosted = append(hosted, k)
		}
	}
	errs := make(chan error, 1+len(hosted)*len(misses))
	for _, src := range raw {
		q.readBytes.Add(int64(len(misses) * src.fileBytes))
	}
	go func() { errs <- readRaw(raw, rawStaging, misses) }()
	// The layouts are row by row and independent, so the misses are laid out
	// side by side, a stack and an expert to a goroutine.
	for _, k := range hosted {
		for n, e := range misses {
			go func(k, n, e int) {
				one, err := b.src[k].layout(e)
				if err == nil {
					copy(q.staging[k].Bytes()[n*b.src[k].cardBytes:], one)
				}
				errs <- err
			}(k, n, e)
		}
	}
	var first error
	for range 1 + len(hosted)*len(misses) {
		if err := <-errs; err != nil && first == nil {
			first = err
		}
	}
	q.layoutNs.Add(int64(time.Since(t0)))
	return first
}

// ExpertHits is how many picks the expert cache has answered from the card,
// and how many it has seen, since the pipeline was built.
func (p *QwenPipeline) ExpertHits() (hits, picks int) {
	return p.q4.picked - p.q4.fetched, p.q4.picked
}

// Qwen4Times is how long passes have spent on the card and on the host's
// side of the expert cache.
func (p *QwenPipeline) Qwen4Times() (card, host time.Duration) {
	if os.Getenv("GOLEM_QWEN4_VERBOSE") != "" {
		fmt.Fprintf(os.Stderr, "vk: qwen4 fetch: read+layout %v, %d MiB read\n", time.Duration(p.q4.layoutNs.Load()), p.q4.readBytes.Load()>>20)
	}
	return p.q4.runTime, p.q4.admitTime
}

// q4quantNormed is the set that turns the mixer's answer for a sublayer into
// the eight-bit form the sublayer's projections read.
func (p *QwenPipeline) q4quantNormed() *Set {
	if p.q4.setQuantNormed == nil {
		set, err := p.pipeQuant.NewSet([]*Buffer{p.normed, p.normedQ, p.normedS})
		if err != nil {
			panic(fmt.Sprintf("vk: binding the normed quantizer: %v", err))
		}
		p.q4.setQuantNormed = set
	}
	return p.q4.setQuantNormed
}

func b2u(b bool) uint32 {
	if b {
		return 1
	}
	return 0
}

// FloatBytes is a float slice's bytes, for a caller handing the pipeline a
// vector it keeps in floats.
func FloatBytes(f []float32) []byte { return asBytes(f) }
