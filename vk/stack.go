package vk

// Every block of a model, run in one submission.
//
// This is the last of the four moves and the one the other three were for. A
// submission costs sixty-three microseconds whatever is in it, and a card
// handed a hundred microseconds of work and then left alone runs at half its
// clocks: measured, the same feed-forward work takes 306 microseconds a block
// submitted on its own and 117 when it is not allowed to rest. Sixty
// submissions a token was most of what a token cost, and none of it was
// arithmetic.
//
// So the arithmetic between the matrices comes over too — the norms, the
// residual adds, the routing — not because any of it is expensive but because
// as long as one of them was here, the block had to come back to have it done.
// What crosses now is the embedding in and the last hidden state out, once
// each.
//
// The logit head stays a submission of its own. Its activation is Q8_K, which
// is a different quantizer from the Q8_0 everything else uses, and a second
// submission a token costs sixty-three microseconds against the thousands this
// saves.

import (
	_ "embed"
	"fmt"
	"strconv"
	"unsafe"

	"github.com/ThiraSoft/golem/nn"
)

//go:generate glslc -O --target-env=vulkan1.1 -fshader-stage=compute shaders/norm.comp -o shaders/norm.spv
//go:generate glslc -O -DMAXN=8192u --target-env=vulkan1.1 -fshader-stage=compute shaders/norm.comp -o shaders/norm_wide.spv
//go:generate glslc -O --target-env=vulkan1.1 -fshader-stage=compute shaders/router_logits.comp -o shaders/router_logits.spv
//go:generate glslc -O -DPICK --target-env=vulkan1.1 -fshader-stage=compute shaders/router_logits.comp -o shaders/router_logits_pick.spv
//go:generate glslc -O --target-env=vulkan1.1 -fshader-stage=compute shaders/router_pick.comp -o shaders/router_pick.spv
//go:generate glslc -O --target-env=vulkan1.1 -fshader-stage=compute shaders/combine.comp -o shaders/combine.spv
//go:generate glslc -O --target-env=vulkan1.1 -fshader-stage=compute shaders/embed_q6k.comp -o shaders/embed_q6k.spv
//go:generate glslc -O --target-env=vulkan1.1 -fshader-stage=compute shaders/embed_q40.comp -o shaders/embed_q40.spv

//go:embed shaders/norm.spv
var normSPIRV []byte

//go:embed shaders/router_logits.spv
var routerLogitsSPIRV []byte

//go:embed shaders/router_logits_pick.spv
var routerLogitsPickSPIRV []byte

//go:embed shaders/router_pick.spv
var routerPickSPIRV []byte

//go:embed shaders/combine.spv
var combineSPIRV []byte

//go:embed shaders/embed_q6k.spv
var embedQ6KSPIRV []byte

//go:generate glslc -O -DKBITS=3 --target-env=vulkan1.1 -fshader-stage=compute shaders/embed_golem.comp -o shaders/embed_h3g.spv

//go:embed shaders/embed_h3g.spv
var embedH3GSPIRV []byte

//go:generate glslc -O -DKBITS=4 --target-env=vulkan1.1 -fshader-stage=compute shaders/embed_golem.comp -o shaders/embed_h4g.spv

//go:embed shaders/embed_h4g.spv
var embedH4GSPIRV []byte

//go:embed shaders/embed_q40.spv
var embedQ40SPIRV []byte

// The flags shaders/norm.comp reads.
const (
	normAdd    = 1 << iota // the input is a + b rather than a
	normSum                // write that sum, which is the block's residual
	normGain               // multiply by a gain vector
	normVScale             // and by a second one, which only the router wants
	normFloat              // write the normed vector as floats
	normQuant              // write its Q8_0 form
	normRaw                // and leave it unnormed
	normBias               // the input is a + b + the second vector
)

// normPush is shaders/norm.comp's block.
type normPush struct {
	n      uint32
	flags  uint32
	eps    float32
	scalar float32
}

// pickLanes is shaders/router_pick.comp's workgroup, which is one lane per
// expert and so also the most experts it can choose among.
const pickLanes = 256

// routerBN is how many columns shaders/router_logits.comp stages in one workgroup.
const routerBN = 8

// routerPush is shaders/router.comp's.
type routerPush struct {
	n       uint32
	experts uint32
	used    uint32
	columns uint32
	eps     float32
	scalar  float32
}

// embedPush is shaders/embed_q6k.comp's.
type embedPush struct {
	cols        uint32
	superblocks uint32
	scale       float32
}

// combinePush is shaders/combine.comp's.
type combinePush struct {
	n        uint32
	eps      float32
	outScale float32
	layout   uint32
}

// The three shapes a block's end can have, which is the whole of what differs
// between the architectures this stack runs.
const (
	// LayoutMixture is Gemma 4's mixture block: the attention normed on the way
	// out, two feed-forward branches, and three post-norms.
	LayoutMixture = iota
	// LayoutDense is Gemma 4's dense block: the same, with one branch and one
	// post-norm.
	LayoutDense
	// LayoutPreNorm is the ordinary transformer block, which is what Qwen3 has:
	// norm, attend, add; norm, feed forward, add. No norm on the way out of
	// either half, and no scalar over the block.
	LayoutPreNorm
	// layoutPreNormBiased is what AddBlock makes of one that brings biases.
	layoutPreNormBiased
)

// A Stack is a model's blocks, their norms and their router, over an Attention
// and a Mixture that hold the matrices.
type Stack struct {
	d   *Device
	dim int
	eps float32

	attn *Attention
	mix  *Mixture

	norm, routerW, routerWPick, routerPick, combine *Pipeline
	// embed reads one row of the token embedding into the stream, when the
	// caller gave the stack a table to read it from.
	embed, embedQ40 *Pipeline
	// embedGolem is the same for a .golem table, which is a trellis path to
	// walk and a rotation to undo rather than a nibble to shift.
	embedGolem *Pipeline
	// embedPre is the head's vector, uploaded when that table is bound.
	embedPre *Buffer
	embedSet *Set
	ids      *Buffer // one identifier a column, negative where the caller wrote its own
	// seeded says the pass SetTokens set up has columns of the caller's: the
	// stream is copied onto the card before the lookup fills the others.
	seeded  bool
	embedOf embedPush

	routerIn  *Buffer // the residual under the router's own norm and scale
	routerOut *Buffer // one logit per expert

	// routerCount is the atomic the fused router counts itself down with. It
	// starts at zero and the workgroup that picks leaves it at zero, so one
	// four-byte buffer serves every block of the stack.
	routerCount *Buffer

	// outGain is the model's final norm, when the caller gave it one. The
	// last thing a pass does is then the same kernel as every other norm,
	// reading the stream and writing it back in place — which is what lets a
	// caller read the hidden state out already normed and lets a step of this
	// engine be compared against llama.cpp's at the same point.
	outGain  *Buffer
	setFinal *Set

	// xs is the stream the blocks read and write, and it lives in device
	// memory. It was allocated host-visible for years because the caller
	// seeds it and reads it back, and that put the single hottest buffer in
	// the model across the bus: three of a block's stages touch it — the
	// attention norm reads it, the residual norm reads it again, the combine
	// writes it — and all three measured six to seven gigabytes a second on a
	// card that gives six hundred and forty, whatever was done to their
	// kernels. That is the forty-times figure the norm's header records, and
	// it was never the norm. stage is the host's copy of it, moved in and out
	// by two DMA copies at the ends of the recording.
	xs     *Buffer
	stage  *Buffer // the host side of xs, one copy in and one copy out a pass
	resid  *Buffer // between the two halves of a block
	normed *Buffer // the attention's output under its post-norm
	none   *Buffer // bound where a shader's optional input is unused
	pe     *Buffer // a block's end before its per-layer branch, nil without one

	// traces keeps each block's output, which the recording would otherwise
	// overwrite on its way to the next. It is a copy of eleven kilobytes a
	// block against a token's several milliseconds, and it is what lets the
	// reference tests still name the block a divergence begins in — which is
	// the instrument this engine was built with.
	traces *Buffer

	blocks []*stackBlock
	trace  bool // whether Run keeps each block's output; see traces
	tl     *Timeline

	// programs are the recordings, one per shape of pass, made the first time
	// that shape is asked for and kept. A token is one column and a prompt is
	// as many as vk.Columns allows, so a conversation makes two. Trace and
	// Profile change what is recorded, so both drop them all.
	//
	// The shape is the width and how it divides between conversations, because
	// that is what the scores kernel is dispatched on: see attention.go's span.
	// A server holding four conversations makes a few more recordings than one
	// holding a single conversation, and programCap keeps that from being
	// unbounded.
	programs map[string]*Program
}

// programCap is how many recordings a stack keeps before it drops them all and
// starts again. A recording is a command buffer of some four hundred
// dispatches, so they are not free, and the shapes a busy server asks for are
// a handful that repeat — a cap that is never reached in ordinary use, and a
// bound rather than a leak when it is.
const programCap = 64

// A stackBlock is one block's norms, its router, and the bindings that read
// them. The matrices are the Attention's and the Mixture's.
type stackBlock struct {
	gains    []*Buffer // seven of them, in the order the sets below bind them
	routerW  *Buffer
	routerV  *Buffer
	downs    *Buffer
	outScale float32
	layout   int

	setAttnNorm *Set // the stream under the attention norm, quantized
	setPostAttn *Set // the attention's answer under its post-norm
	setResid    *Set // the residual, and the shared branch's input on top of it
	setExpert   *Set // the expert branch's input
	setRouterIn *Set // the router's input, which is the residual under its own norm
	setRouterW  *Set
	setRouterWP *Set // the logits and the pick in one dispatch, for one column
	setPick     *Set
	setCombine  *Set
	attnBias    *Buffer // nil when the projections have none

	// The per-layer branch, on a block that has one: its gain, the stream's
	// Q8_0 form, and the end that adds the branch on (vk/perlayer.go). The
	// block's own end then writes s.pe rather than the stream.
	pleGain       *Buffer
	setPleNorm    *Set
	setPleCombine *Set
}

// NewStack builds the kernels and the buffers a token passes through. The
// Attention and the Mixture are taken over: closing the stack closes them.
func NewStack(d *Device, dim int, eps float32, attn *Attention, mix *Mixture) (*Stack, error) {
	s := &Stack{d: d, dim: dim, eps: eps, attn: attn, mix: mix}

	var err error
	for _, spec := range []struct {
		into     **Pipeline
		spirv    []byte
		bindings int
		push     uintptr
	}{
		{&s.norm, normSPIRV, 8, unsafe.Sizeof(normPush{})},
		{&s.routerW, routerLogitsSPIRV, 3, unsafe.Sizeof(routerPush{})},
		{&s.routerWPick, routerLogitsPickSPIRV, 7, unsafe.Sizeof(routerPush{})},
		{&s.routerPick, routerPickSPIRV, 4, unsafe.Sizeof(routerPush{})},
		{&s.combine, combineSPIRV, 7, unsafe.Sizeof(combinePush{})},
		{&s.embed, embedQ6KSPIRV, 3, unsafe.Sizeof(embedPush{})},
		{&s.embedQ40, embedQ40SPIRV, 3, unsafe.Sizeof(embedPush{})},
	} {
		if *spec.into, err = d.NewPipeline(spec.spirv, spec.bindings, uint32(spec.push)); err != nil {
			s.Close()
			return nil, err
		}
	}

	if s.xs, err = d.Local(dim*4*maxColumns, bufferUsageStorage|bufferUsageTransferSrc|bufferUsageTransferDst); err != nil {
		s.Close()
		return nil, err
	}
	if s.stage, err = d.Readback(dim*4*maxColumns, bufferUsageTransferSrc|bufferUsageTransferDst); err != nil {
		s.Close()
		return nil, err
	}
	for _, into := range []**Buffer{&s.resid, &s.normed, &s.none, &s.routerIn} {
		if *into, err = d.Local(dim*4*maxColumns, bufferUsageStorage); err != nil {
			s.Close()
			return nil, err
		}
	}
	return s, nil
}

// SetEmbedding gives the stack the token embedding to read, which is the
// tensor the logit head already holds: pass its Table. A pass then looks its
// own row up rather than being handed one, and SetTokens says which.
//
// It may be called at any time; the recordings are dropped and made again.
func (s *Stack) SetEmbedding(table *Buffer, cols int, scale float32) error {
	if cols != s.dim {
		return fmt.Errorf("vk: the embedding is %d wide and the stream is %d", cols, s.dim)
	}
	if cols%256 != 0 {
		return fmt.Errorf("vk: a Q6_K row needs a multiple of 256 columns, given %d", cols)
	}
	if s.embedSet != nil {
		return fmt.Errorf("vk: the embedding is already set")
	}
	var err error
	if s.ids, err = s.d.Host(maxColumns*4, bufferUsageStorage); err != nil {
		return err
	}
	if s.embedSet, err = s.embed.NewSet([]*Buffer{table, s.ids, s.xs}); err != nil {
		return err
	}
	s.embedOf = embedPush{cols: uint32(cols), superblocks: uint32(cols / 256), scale: scale}
	s.programs = nil
	return nil
}

// SetEmbeddingGolem points the stack at a .golem embedding table, so that a
// token crosses the bus as an identifier rather than as a row of floats. pre is
// the head's vector, which this undoes along with the rotation.
//
// An unknown tier is refused rather than given a default: falling back to
// another decoder is a way to read a file as a format it is not.
func (s *Stack) SetEmbeddingGolem(table, steps *Buffer, cols int, pre []float32, q nn.Quant) error {
	var spirv []byte
	switch q {
	case nn.H3G:
		spirv = embedH3GSPIRV
	case nn.H4G:
		spirv = embedH4GSPIRV
	default:
		return fmt.Errorf("vk: %s is not a pair tier, so it has no embedding shader", q)
	}
	if cols != s.dim {
		return fmt.Errorf("vk: the embedding is %d wide and the stream is %d", cols, s.dim)
	}
	if cols%prepareGolemGroup != 0 {
		return fmt.Errorf("vk: a rotated row needs a multiple of %d columns, given %d", prepareGolemGroup, cols)
	}
	if len(pre) != cols {
		return fmt.Errorf("vk: the head's vector is %d wide, the row is %d", len(pre), cols)
	}
	if s.embedSet != nil {
		return fmt.Errorf("vk: the embedding is already set")
	}
	var err error
	if s.embedGolem, err = s.d.NewPipeline(spirv, 5, uint32(unsafe.Sizeof(embedPush{}))); err != nil {
		return err
	}
	if s.ids, err = s.d.Host(maxColumns*4, bufferUsageStorage); err != nil {
		return err
	}
	if s.embedPre, err = s.d.Upload(asBytes(pre)); err != nil {
		return err
	}
	if s.embedSet, err = s.embedGolem.NewSet([]*Buffer{table, steps, s.ids, s.embedPre, s.xs}); err != nil {
		return err
	}
	// One workgroup a group of the rotation, and a column has cols/group of
	// them: the dispatch is per column times that, which record multiplies in.
	s.embedOf = embedPush{cols: uint32(cols), superblocks: uint32(cols / prepareGolemGroup), scale: 1}
	s.programs = nil
	return nil
}

// SetEmbeddingQ40 gives the stack a Q4_0 token embedding table to read on-card.
func (s *Stack) SetEmbeddingQ40(table *Buffer, cols int, scale float32) error {
	if cols != s.dim {
		return fmt.Errorf("vk: the embedding is %d wide and the stream is %d", cols, s.dim)
	}
	if cols%32 != 0 {
		return fmt.Errorf("vk: a Q4_0 row needs a multiple of 32 columns, given %d", cols)
	}
	if s.embedSet != nil {
		return fmt.Errorf("vk: the embedding is already set")
	}
	var err error
	if s.ids, err = s.d.Host(maxColumns*4, bufferUsageStorage); err != nil {
		return err
	}
	if s.embedSet, err = s.embedQ40.NewSet([]*Buffer{table, s.ids, s.xs}); err != nil {
		return err
	}
	s.embedOf = embedPush{cols: uint32(cols), superblocks: uint32(cols / 32), scale: scale}
	s.programs = nil
	return nil
}

// Embedding says whether the stack looks its own embedding up.
func (s *Stack) Embedding() bool { return s.embedSet != nil }

// SetTokens says which row of the embedding each column of the pass reads. A
// negative identifier leaves that column of the stream alone, which is how a
// picture reaches the model: the vision tower's rows are written there by the
// caller and nothing must overwrite them.
func (s *Stack) SetTokens(ids []int32) error {
	if s.embedSet == nil {
		return fmt.Errorf("vk: this stack has no embedding to look up")
	}
	if len(ids) > maxColumns {
		return fmt.Errorf("vk: a pass carries %d columns, given %d identifiers", maxColumns, len(ids))
	}
	copy(unsafe.Slice((*int32)(unsafe.Pointer(&s.ids.Bytes()[0])), maxColumns), ids)
	s.seeded = false
	for _, id := range ids {
		if id < 0 {
			s.seeded = true
			break
		}
	}
	return nil
}

// SetOutputNorm puts the model's final norm on the card. Without it a pass
// leaves the last block's residual in the stream and the caller norms it
// itself; with it the stream comes back normed.
//
// It is called once, before Ready, and the gain is uploaded rather than kept.
func (s *Stack) SetOutputNorm(gain []float32) error {
	if len(gain) != s.dim {
		return fmt.Errorf("vk: the final norm should be %d wide, given %d", s.dim, len(gain))
	}
	if s.outGain != nil {
		return fmt.Errorf("vk: the final norm is already set")
	}
	buf, err := s.d.Upload(asBytes(gain))
	if err != nil {
		return err
	}
	s.outGain = buf
	// a, b, gain, vscale, sum, y, yq, ys — in place, and nothing quantized.
	set, err := s.norm.NewSet([]*Buffer{s.xs, s.none, s.outGain, s.none, s.none, s.xs, s.none, s.none})
	if err != nil {
		return err
	}
	s.setFinal = set
	s.programs = nil
	return nil
}

// OutputNorm says whether the final norm is on the card.
func (s *Stack) OutputNorm() bool { return s.setFinal != nil }

// SetGeometry writes one rotation geometry's inverse frequencies. It is called
// once, when the stack is built: the angles themselves are made by the card at
// the head of every pass, out of the position buffer.
func (s *Stack) SetGeometry(i, dims int, base float64, factors []float32) error {
	return s.attn.SetGeometry(i, dims, base, factors)
}

// Columns is how many positions one pass may carry.
func (s *Stack) Columns() int { return maxColumns }

// Cache is Attention.Cache on the stack's attention: what another stack reads
// to attend over this one's keys.
func (s *Stack) Cache(block int) (k, v *Buffer, capacity int, err error) { return s.attn.Cache(block) }

// Stream is the buffer the caller seeds with the embeddings and reads the last
// hidden states back from, one column after another, dim floats each.
func (s *Stack) Stream() *Buffer { return s.stage }

// BlockNorms is one block's seven gain vectors, in the order the block uses
// them. Naming them in a structure rather than in seven arguments is the
// difference between a call that can be read and one that cannot.
type BlockNorms struct {
	Attn        []float32 // before the attention
	PostAttn    []float32 // after it, inside the residual
	FFN         []float32 // before the shared branch
	PreFFW2     []float32 // before the expert branch
	PostFFW1    []float32 // after the shared branch
	PostFFW2    []float32 // after the expert branch
	PostFFW     []float32 // after their sum, which is what makes a mixture block
	RouterScale []float32 // the router's own, in place of a gain it has not got
	DownScale   []float32 // one scalar per expert
	Router      []float32 // the router matrix, float32, experts by dim
	OutScale    float32
	// PerLayer is the gain of a per-layer branch's norm, on a block that has
	// one (Mixture.PerLayer), and nil on one that has not. The block's scale
	// then comes after the branch rather than before it.
	PerLayer []float32

	// Layout is which of the three shapes above the block's end has. Anything
	// the shape does not use is unread: a LayoutDense block reads neither the
	// router nor PreFFW2, PostFFW1 or PostFFW2, and a LayoutPreNorm block reads
	// none of those and no PostAttn or PostFFW either.
	Layout int
	// AttnBias and FFNBias are what the output projection and the feed
	// forward's last matrix add to their answer, nil where they add nothing.
	// Only a LayoutPreNorm block has them: its answers join the stream as they
	// are, so the bias is added where they do.
	AttnBias, FFNBias []float32
}

// AddBlock uploads one block's norms and router. It must be called in the
// order the blocks run, and as many times as the Attention and the Mixture
// were given blocks.
func (s *Stack) AddBlock(n BlockNorms) error {
	b := &stackBlock{outScale: n.OutScale, layout: n.Layout}
	fail := func(err error) error {
		b.close()
		return err
	}
	var err error
	// The gains a layout does not read still get a slot, so that the indices
	// the sets below are written with stay the same whatever the layout is.
	gains := [][]float32{n.Attn, n.PostAttn, n.FFN, n.PreFFW2, n.PostFFW1, n.PostFFW2, n.PostFFW}
	switch n.Layout {
	case LayoutDense:
		gains = [][]float32{n.Attn, n.PostAttn, n.FFN, n.PostFFW, n.PostFFW, n.PostFFW, n.PostFFW}
	case LayoutPreNorm:
		gains = [][]float32{n.Attn, n.Attn, n.FFN, n.FFN, n.FFN, n.FFN, n.FFN}
		if n.FFNBias != nil {
			gains[6] = n.FFNBias
		}
	}
	for _, gain := range gains {
		if len(gain) != s.dim {
			return fail(fmt.Errorf("vk: a gain should be %d wide, given %d", s.dim, len(gain)))
		}
		buf, err := s.d.Upload(asBytes(gain))
		if err != nil {
			return fail(err)
		}
		b.gains = append(b.gains, buf)
	}
	if n.Layout == LayoutMixture {
		if b.routerV, err = s.d.Upload(asBytes(n.RouterScale)); err != nil {
			return fail(err)
		}
		if b.routerW, err = s.d.Upload(asBytes(n.Router)); err != nil {
			return fail(err)
		}
		if b.downs, err = s.d.Upload(asBytes(n.DownScale)); err != nil {
			return fail(err)
		}
	}

	attnBias := s.none
	if n.AttnBias != nil || n.FFNBias != nil {
		if n.Layout != LayoutPreNorm || len(n.AttnBias) != s.dim || len(n.FFNBias) != s.dim {
			return fail(fmt.Errorf("vk: biases of %d and %d on layout %d of a stream %d wide", len(n.AttnBias), len(n.FFNBias), n.Layout, s.dim))
		}
		if b.attnBias, err = s.d.Upload(asBytes(n.AttnBias)); err != nil {
			return fail(err)
		}
		attnBias = b.attnBias
		b.layout = layoutPreNormBiased
	}

	attnQ, attnS := s.attn.Input()
	shQ, shS := s.mix.SharedInput()
	shOut, expOut := s.mix.Outputs()
	if expOut == nil {
		// A dense mixture writes no expert branch. The binding still wants a
		// buffer, and the kernel never reads it.
		expOut = s.none
	}

	type setSpec struct {
		into **Set
		pipe *Pipeline
		bufs []*Buffer
	}
	// A pre-norm block adds the attention's answer to the stream with no norm
	// between them, so the residual reads the projection itself where the two
	// Gemma layouts read it under post_attention_norm.
	fromAttn := s.normed
	if n.Layout == LayoutPreNorm {
		fromAttn = s.attn.Output()
	}

	// A Golem block reads its two inputs as floats rather than in their Q8_0
	// form, so the two norms write the float half of what they can write and
	// not the quantized one. Nothing else about them changes, and the flags
	// in record follow the same two questions.
	attnY, shY := s.none, s.none
	if s.attn.Golem() {
		attnY, attnQ, attnS = s.attn.FloatInput(), s.none, s.none
	}
	if s.mix.Golem() {
		shY, shQ, shS = s.mix.SharedFloatInput(), s.none, s.none
	}

	// A block with a per-layer branch ends twice: its own end into s.pe, and
	// the branch's end from there into the stream.
	end := s.xs
	if n.PerLayer != nil {
		if s.mix.perLayer == nil || len(s.mix.perLayer.added) <= len(s.blocks) {
			return fail(fmt.Errorf("vk: block %d has a per-layer norm and the mixture no branch for it", len(s.blocks)))
		}
		if s.mix.Golem() {
			return fail(fmt.Errorf("vk: a per-layer branch beside a Golem feed forward"))
		}
		if len(n.PerLayer) != s.dim {
			return fail(fmt.Errorf("vk: a per-layer gain should be %d wide, given %d", s.dim, len(n.PerLayer)))
		}
		if s.pe == nil {
			if s.pe, err = s.d.Local(s.dim*4*maxColumns, bufferUsageStorage); err != nil {
				return fail(err)
			}
		}
		if b.pleGain, err = s.d.Upload(asBytes(n.PerLayer)); err != nil {
			return fail(err)
		}
		end = s.pe
	}

	// a, b, gain, vscale, sum, y, yq, ys
	specs := []setSpec{
		{&b.setAttnNorm, s.norm, []*Buffer{s.xs, s.none, b.gains[0], s.none, s.none, attnY, attnQ, attnS}},
		{&b.setResid, s.norm, []*Buffer{s.xs, fromAttn, b.gains[2], attnBias, s.resid, shY, shQ, shS}},
		{&b.setCombine, s.combine, []*Buffer{shOut, expOut, s.resid, b.gains[4], b.gains[5], b.gains[6], end}},
	}
	if n.PerLayer != nil {
		specs = append(specs,
			setSpec{&b.setPleNorm, s.norm, []*Buffer{s.pe, s.none, s.none, s.none, s.none, s.none, shQ, shS}},
			setSpec{&b.setPleCombine, s.combine, []*Buffer{shOut, expOut, s.pe, b.pleGain, b.pleGain, b.pleGain, s.xs}},
		)
	}
	if n.Layout != LayoutPreNorm {
		specs = append(specs, setSpec{&b.setPostAttn, s.norm,
			[]*Buffer{s.attn.Output(), s.none, b.gains[1], s.none, s.none, s.normed, s.none, s.none}})
	}
	if n.Layout == LayoutMixture {
		expQ, expS := s.mix.ExpertInput()
		ids, cw := s.mix.Routing()
		specs = append(specs,
			setSpec{&b.setExpert, s.norm, []*Buffer{s.resid, s.none, b.gains[3], s.none, s.none, s.none, expQ, expS}},
			setSpec{&b.setRouterIn, s.norm, []*Buffer{s.resid, s.none, s.none, b.routerV, s.none, s.routerIn, s.none, s.none}},
			setSpec{&b.setRouterW, s.routerW, []*Buffer{s.routerIn, b.routerW, s.routerOut}},
			setSpec{&b.setRouterWP, s.routerWPick, []*Buffer{s.routerIn, b.routerW, s.routerOut, b.downs, ids, cw, s.routerCount}},
			setSpec{&b.setPick, s.routerPick, []*Buffer{s.routerOut, b.downs, ids, cw}},
		)
	}
	for _, spec := range specs {
		if *spec.into, err = spec.pipe.NewSet(spec.bufs); err != nil {
			return fail(err)
		}
	}
	s.blocks = append(s.blocks, b)
	return nil
}

// PerLayerInputs has the card make the projection half of the per-layer
// inputs from the stream at the head of every pass (Mixture.perLayerInputs),
// so that PerLayerStage takes the per-layer embedding's rows alone: proj is
// per_layer_model_proj in bfloat16 and gain per_layer_proj_norm.
func (s *Stack) PerLayerInputs(proj []byte, gain []float32) error {
	s.forget()
	return s.mix.perLayerInputs(s.xs, proj, gain, s.eps)
}

// UseSplitDecode is Attention.UseSplitDecode, on the attention this stack was
// given and for the passes recorded from here on.
func (s *Stack) UseSplitDecode() error {
	s.forget()
	return s.attn.UseSplitDecode()
}

// PerLayerStage is where a pass's per-layer inputs are written, for each
// column every block's slice in turn; nil when the mixture has no per-layer
// branch (Mixture.PerLayer).
func (s *Stack) PerLayerStage() []float32 { return s.mix.PerLayerStage() }

// Experts is how many logits the router produces, which Ready needs before it
// can size their buffer.
func (s *Stack) Experts(n int) error {
	if s.routerOut != nil || n == 0 {
		return nil
	}
	// shaders/router_pick.comp gives one lane to each expert.
	if n > pickLanes {
		return fmt.Errorf("vk: the router picks among at most %d experts, this model has %d", pickLanes, n)
	}
	// One row of logits per column of a pass: every position of a prompt
	// routes for itself.
	b, err := s.d.Local(n*4*maxColumns, bufferUsageStorage)
	if err != nil {
		return err
	}
	s.routerOut = b
	// The fused router's counter, uploaded rather than allocated so that it
	// starts at zero: the workgroup that picks leaves it at zero behind it,
	// and every block's dispatch finds it there.
	if s.routerCount, err = s.d.Upload(make([]byte, 4)); err != nil {
		return err
	}
	return nil
}

// Ready allocates the trace buffer, once every block has been added.
func (s *Stack) Ready() error {
	if s.traces != nil {
		return nil
	}
	b, err := s.d.Readback(len(s.blocks)*s.dim*4, bufferUsageStorage|bufferUsageTransferDst)
	if err != nil {
		return err
	}
	s.traces = b
	return nil
}

// Trace turns the per-block copies on. They are off by default: thirty copies
// and the thirty barriers around them are free beside a block's arithmetic and
// are not free beside the launch latency that a token is actually made of.
func (s *Stack) Trace(on bool) {
	s.trace = on
	s.forget()
}

// Profile makes the next tokens stamp the card's clock between the stages. See
// profile.go for what the stamps are worth.
func (s *Stack) Profile(t *Timeline) {
	s.tl = t
	s.forget()
	s.attn.Profile(t)
	s.mix.Profile(t)
}

// forget drops the recordings, which the next Run makes again.
func (s *Stack) forget() {
	for shape, p := range s.programs {
		p.Close()
		delete(s.programs, shape)
	}
}

// NewTimeline is Device.NewTimeline on the device the stack was built on,
// sized for the stamps Run writes: eight a block, and a few over.
func (s *Stack) NewTimeline() (*Timeline, error) { return s.d.NewTimeline(16*len(s.blocks) + 8) }

// BlockOutput is what the given block last left in the stream. It is nil
// unless Trace was turned on before the token ran, rather than stale, so that
// a caller that forgot fails where it reads instead of comparing against the
// last thing in the buffer.
func (s *Stack) BlockOutput(block int) []float32 {
	if !s.trace {
		return nil
	}
	at := block * s.dim
	return s.traces.Floats()[at : at+s.dim]
}

// A Position says which conversation one token belongs to, where it goes in
// it, and what each block may read. The window rule and the ring agree, so the
// range is worked out on the caller's side and neither kernel has to check the
// other.
type Position struct {
	// Slot is the conversation, and is zero for a model that holds one. Every
	// cache on the card is that many rings laid end to end.
	Slot  int
	Pos   int
	First []int // one per block
	Last  []int
	// Shift and Holes place the token on a branch (Attention.SetBranch): it is
	// turned as if it stood Shift positions before Pos, and does not see
	// either hole, each from its first position up to its second. All are
	// zero on the main line.
	Shift int
	Holes [2][2]int
}

// Run carries the stream in Stream through every block, in one submission.
//
// The recording is made on the first token and submitted again on every one
// after it. What a token changes is in the buffers: the embedding in Stream,
// the angles the card makes from it, and the position and cache range this writes
// into the attention's own. vk/compute.go says what that is worth.
func (s *Stack) Run(at []Position, experts, used int) error {
	if len(at) == 0 || len(at) > maxColumns {
		return fmt.Errorf("vk: a pass carries between one and %d columns, given %d", maxColumns, len(at))
	}
	slots := make([]int, len(at))
	for c, one := range at {
		if len(one.First) != len(s.blocks) || len(one.Last) != len(s.blocks) {
			return fmt.Errorf("vk: %d blocks want %d ranges, given %d", len(s.blocks), len(s.blocks), len(one.First))
		}
		slots[c] = one.Slot
		if err := s.attn.SetBranch(c, one.Shift, one.Holes); err != nil {
			return err
		}
		for i := range s.blocks {
			if err := s.attn.SetWhere(i, c, one.Slot, one.Pos, one.First[i], one.Last[i]); err != nil {
				return err
			}
		}
	}
	columns := len(at)
	runs := spansOf(slots)
	if s.programs == nil {
		s.programs = map[string]*Program{}
	}
	shape := shapeKey(runs)
	// A pass that brings rows of its own records the copy that a pass of
	// tokens alone goes without.
	seeded := s.embedSet != nil && s.seeded
	if seeded {
		shape += "+seeded"
	}
	p, ok := s.programs[shape]
	if !ok {
		if len(s.programs) >= programCap {
			s.forget()
		}
		var err error
		if p, err = s.d.Compile(func(r *Recorder) { s.record(r, experts, used, columns, runs, seeded) }); err != nil {
			return err
		}
		s.programs[shape] = p
	}
	return p.Run()
}

// shapeKey names a pass by how it divides between conversations, which is what
// the recording depends on. The run lengths give the width too, so one string
// is the whole of it: "512" is a prompt, "1" a token, "1,1,1,1" a token drawn
// for each of four clients.
func shapeKey(runs []span) string {
	var b []byte
	for i, run := range runs {
		if i > 0 {
			b = append(b, ',')
		}
		b = strconv.AppendInt(b, int64(run.count), 10)
	}
	return string(b)
}

// record is the whole stack, written into a command buffer once.
func (s *Stack) record(r *Recorder, experts, used, columns int, runs []span, seeded bool) {
	cols := uint32(columns)
	quant := normPush{n: uint32(s.dim), flags: normGain | normQuant, eps: s.eps, scalar: 1}
	if s.attn.Golem() {
		quant.flags = normGain | normFloat
	}
	post := normPush{n: uint32(s.dim), flags: normGain | normFloat, eps: s.eps, scalar: 1}
	resid := normPush{n: uint32(s.dim), flags: normAdd | normSum | normGain | normQuant, eps: s.eps, scalar: 1}
	if s.mix.Golem() {
		resid.flags = normAdd | normSum | normGain | normFloat
	}
	route := routerPush{
		n: uint32(s.dim), experts: uint32(experts), used: uint32(used), columns: uint32(columns),
		eps: s.eps, scalar: float32(1 / sqrtOf(s.dim)),
	}
	// The router reads the residual normed without a gain, scaled by one over
	// the square root of the width, and multiplied elementwise by a vector the
	// file carries in place of that missing gain. gemma/moe.go says what
	// routing on anything else gives: a model that answers fluently and wrongly.
	routerIn := normPush{n: uint32(s.dim), flags: normVScale | normFloat, eps: s.eps, scalar: route.scalar}

	tl := s.tl
	if tl != nil {
		tl.Reset(r)
		tl.Stamp(r, "start")
	}
	if s.embedSet != nil {
		// The embedding before anything, since the stream is what the first
		// block norms. A picture's rows were written to the stage, and the
		// lookup leaves their columns alone: they are copied first, or the
		// model reads whatever the last pass left there.
		if seeded {
			r.CopyFrom(s.xs, 0, s.stage, 0, columns*s.dim*4)
			r.Barrier()
		}
		groups := cols
		if s.embedGolem != nil {
			// A workgroup a group of the rotation rather than a column.
			groups = cols * s.embedOf.superblocks
		}
		r.Dispatch(s.embedSet, groups, unsafe.Pointer(&s.embedOf))
		r.Barrier()
		tl.Stamp(r, "embed")
	} else {
		// What the caller wrote into the stream this pass. A picture's rows reach
		// the model this way, and so does a model whose embedding is not on the
		// card; the copy is four megabytes at the widest and costs a fraction of
		// a millisecond against the eighty it saves.
		r.CopyFrom(s.xs, 0, s.stage, 0, columns*s.dim*4)
		r.Barrier()
	}
	// The angles first: every block reads them and nothing writes them but
	// this, so one dispatch a geometry at the head of the pass serves the
	// whole of it.
	s.attn.RecordRotations(r, columns)
	if s.mix.perLayer != nil {
		s.mix.recordPerLayerInputs(r, columns)
	}
	r.Barrier()
	tl.Stamp(r, "rotations")
	for i, b := range s.blocks {
		combine := combinePush{n: uint32(s.dim), eps: s.eps, outScale: b.outScale, layout: uint32(b.layout)}

		r.DispatchColumns(b.setAttnNorm, 1, cols, unsafe.Pointer(&quant))
		r.Barrier()
		tl.Stamp(r, "attn norm")
		s.attn.Record(r, i, columns, runs)
		r.Barrier()
		tl.Stamp(r, "attn out")
		if b.layout != LayoutPreNorm && b.layout != layoutPreNormBiased {
			r.DispatchColumns(b.setPostAttn, 1, cols, unsafe.Pointer(&post))
			r.Barrier()
		}
		residual := resid
		if b.attnBias != nil {
			residual.flags |= normBias
		}
		r.DispatchColumns(b.setResid, 1, cols, unsafe.Pointer(&residual))
		r.Barrier()
		tl.Stamp(r, "post+resid")
		sharedUp, sharedDown := false, false
		if b.layout == LayoutMixture {
			// The routing rides beside the shared branch rather than in front
			// of it. Each of these three is one workgroup, and a dispatch of
			// one workgroup costs six and a half microseconds to serialize
			// whatever is in it; beside a product that fills the card they
			// cost nothing. vk/mixture.go says what may ride with what.
			sharedUp = s.mix.RecordSharedUp(r, i, columns)
			// The expert branch's norm and the routing both read the residual
			// and neither reads the other.
			r.DispatchColumns(b.setExpert, 1, cols, unsafe.Pointer(&quant))
			r.DispatchColumns(b.setRouterIn, 1, cols, unsafe.Pointer(&routerIn))
			r.Barrier()
			tl.Stamp(r, "expert norm")
			sharedDown = s.mix.RecordSharedDown(r, i, columns)
			// One column takes the router that picks for itself: the last of
			// its hundred and twenty-eight workgroups reads the logits back
			// and chooses, which is a whole phase that stops being spent.
			fused := columns == 1
			set := b.setRouterW
			if fused {
				set = b.setRouterWP
			}
			r.DispatchColumns(set, uint32(experts), uint32((columns+routerBN-1)/routerBN), unsafe.Pointer(&route))
			r.Barrier()
			tl.Stamp(r, "router")
			if !fused {
				r.DispatchColumns(b.setPick, 1, cols, unsafe.Pointer(&route))
				r.Barrier()
			}
			tl.Stamp(r, "pick")
		}
		s.mix.Record(r, i, columns, sharedUp, sharedDown)
		r.Barrier()
		if b.pleGain != nil {
			// The block's scale waits for the branch: gemma/block.go applies
			// it to the stream the branch has been added to.
			inner := combine
			inner.outScale = 1
			r.DispatchColumns(b.setCombine, 1, cols, unsafe.Pointer(&inner))
			r.Barrier()
			raw := normPush{n: uint32(s.dim), flags: normRaw | normQuant, eps: s.eps, scalar: 1}
			r.DispatchColumns(b.setPleNorm, 1, cols, unsafe.Pointer(&raw))
			r.Barrier()
			s.mix.recordPerLayer(r, i, columns)
			r.Barrier()
			outer := combinePush{n: uint32(s.dim), eps: s.eps, outScale: b.outScale, layout: uint32(LayoutDense)}
			r.DispatchColumns(b.setPleCombine, 1, cols, unsafe.Pointer(&outer))
		} else {
			r.DispatchColumns(b.setCombine, 1, cols, unsafe.Pointer(&combine))
		}
		r.Barrier()
		tl.Stamp(r, "combine")
		if s.trace {
			// The last column of the pass, which is what the CPU path keeps
			// too: a batch's earlier positions are a prompt being read, and
			// the waypoint a test names is the one at its end.
			r.CopyFrom(s.traces, i*s.dim*4, s.xs, (columns-1)*s.dim*4, s.dim*4)
			r.Barrier()
		}
	}
	if s.setFinal != nil {
		// In place: the kernel loads its column into shared memory before it
		// writes anything, so the stream is both what it reads and where it
		// leaves the answer.
		final := normPush{n: uint32(s.dim), flags: normGain | normFloat, eps: s.eps, scalar: 1}
		r.DispatchColumns(s.setFinal, 1, cols, unsafe.Pointer(&final))
		r.Barrier()
		tl.Stamp(r, "final norm")
	}
	r.CopyFrom(s.stage, 0, s.xs, 0, columns*s.dim*4)
	r.Barrier()
}

// sqrtOf is math.Sqrt on an int, kept here so that this file imports no more
// than it needs.
func sqrtOf(n int) float64 {
	x := float64(n)
	if x <= 0 {
		return 1
	}
	guess := x
	for i := 0; i < 40; i++ {
		guess = 0.5 * (guess + x/guess)
	}
	return guess
}

func (s *Stack) Close() {
	if s.embedSet != nil {
		s.embedSet.Close()
		s.embedSet = nil
	}
	if s.embedGolem != nil {
		s.embedGolem.Close()
		s.embedGolem = nil
	}
	if s.embedPre != nil {
		s.embedPre.Close()
		s.embedPre = nil
	}
	if s.ids != nil {
		s.ids.Close()
		s.ids = nil
	}
	if s.setFinal != nil {
		s.setFinal.Close()
		s.setFinal = nil
	}
	if s.outGain != nil {
		s.outGain.Close()
		s.outGain = nil
	}
	s.forget()
	for _, b := range s.blocks {
		b.close()
	}
	s.blocks = nil
	for _, b := range []**Buffer{&s.pe, &s.traces, &s.routerCount, &s.routerOut, &s.routerIn, &s.none, &s.normed, &s.resid, &s.stage, &s.xs} {
		if *b != nil {
			(*b).Close()
			*b = nil
		}
	}
	for _, p := range []**Pipeline{&s.embed, &s.embedQ40, &s.combine, &s.routerPick, &s.routerWPick, &s.routerW, &s.norm} {
		if *p != nil {
			(*p).Close()
			*p = nil
		}
	}
	if s.mix != nil {
		s.mix.Close()
		s.mix = nil
	}
	if s.attn != nil {
		s.attn.Close()
		s.attn = nil
	}
}

func (b *stackBlock) close() {
	if b.pleGain != nil {
		b.pleGain.Close()
		b.pleGain = nil
	}
	for _, set := range []**Set{&b.setPleNorm, &b.setPleCombine, &b.setCombine, &b.setPick, &b.setRouterW, &b.setRouterIn, &b.setExpert, &b.setResid, &b.setPostAttn, &b.setAttnNorm} {
		if *set != nil {
			(*set).Close()
			*set = nil
		}
	}
	for i := range b.gains {
		if b.gains[i] != nil {
			b.gains[i].Close()
			b.gains[i] = nil
		}
	}
	for _, x := range []**Buffer{&b.attnBias, &b.downs, &b.routerW, &b.routerV} {
		if *x != nil {
			(*x).Close()
			*x = nil
		}
	}
}
