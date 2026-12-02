package vk

// Wan 2.2's kernels beside Krea 2's (wan/ lays the networks out): its
// LayerNorm with an affine part and an adaLN modulation, its gated residual,
// and umT5's attention with a relative position bias.

import (
	_ "embed"
	"unsafe"
)

//go:generate glslc -O --target-env=vulkan1.1 -fshader-stage=compute shaders/wan_norm.comp -o shaders/wan_norm.spv
//go:generate glslc -O --target-env=vulkan1.1 -fshader-stage=compute shaders/wan_gate.comp -o shaders/wan_gate.spv
//go:generate glslc -O --target-env=vulkan1.1 -fshader-stage=compute shaders/wan_t5attn.comp -o shaders/wan_t5attn.spv

//go:embed shaders/wan_norm.spv
var wanNormSPIRV []byte

//go:embed shaders/wan_gate.spv
var wanGateSPIRV []byte

//go:embed shaders/wan_t5attn.spv
var wanT5AttnSPIRV []byte

// K2GeGLU is gelu(x)·y in K2Act, the tanh form: umT5's gated feed forward.
const K2GeGLU = 6

// K2WanNorm is a LayerNorm (or with RMS set an RMS norm) of rows, with an
// optional affine weight and bias in the parameters and an optional
// modulation x·(1 + s) + h, s and h each an arena vector plus a parameter
// vector. See shaders/wan_norm.comp.
type K2WanNorm struct {
	Src, SrcStride uint32
	Dst, DstStride uint32
	N, Rows        uint32
	Weight, Bias   uint32 // K2None for none
	ScaleA, ScaleB uint32 // K2None for no modulation
	ShiftA, ShiftB uint32
	Eps            float32
	RMS            uint32
	Halves         uint32
}

// K2WanGate is x += y·(a + b), the gate an arena vector plus a parameter one.
type K2WanGate struct {
	X, XStride uint32
	Y, YStride uint32
	GateA      uint32
	GateB      uint32
	N, Rows    uint32
}

// K2WanT5Attn is umT5's attention over Tokens tokens of Heads heads of 64.
type K2WanT5Attn struct {
	Q, K, V, O, Stride uint32
	Tokens, Heads      uint32
	Bias, Bucket       uint32
}

func (k *K2) WanNorm(r *Recorder, n K2WanNorm) {
	k.dispatch(r, k2WanNorm, -1, int(n.Rows), unsafe.Pointer(&n))
}

func (k *K2) WanGate(r *Recorder, g K2WanGate) {
	k.dispatch(r, k2WanGate, -1, groups256(int(g.N*g.Rows)), unsafe.Pointer(&g))
}

func (k *K2) WanT5Attn(r *Recorder, a K2WanT5Attn) {
	if a.Tokens > 512 {
		panic("vk: umT5 attention over more than 512 tokens")
	}
	k.dispatch(r, k2WanT5Attn, -1, int(a.Tokens*a.Heads), unsafe.Pointer(&a))
}

// Side buffers: storage on the card beside the arena, which no kernel binds
// and which copies go to and from. The video VAE keeps there the frames its
// causal convolutions look back on, gigabytes the arena's four could not
// hold with the frame being worked on.

// NewSide makes a side buffer of bytes on the card, zeroed.
func (k *K2) NewSide(bytes int) (*Buffer, error) {
	b, err := k.d.Local(bytes, bufferUsageStorage|bufferUsageTransferSrc|bufferUsageTransferDst)
	if err != nil {
		return nil, err
	}
	p, err := k.d.Compile(func(r *Recorder) { r.Fill(b, 0) })
	if err != nil {
		b.Close()
		return nil, err
	}
	defer p.Close()
	if err := p.Run(); err != nil {
		b.Close()
		return nil, err
	}
	return b, nil
}

// ToSide records a copy of n floats from the arena at arenaAt to the side
// buffer at sideAt (both in floats), then a barrier.
func (k *K2) ToSide(r *Recorder, side *Buffer, sideAt, arenaAt, n uint32) {
	region := bufferCopy{srcOffset: 4 * uint64(arenaAt), dstOffset: 4 * uint64(sideAt), size: 4 * uint64(n)}
	vkCmdCopyBuffer(r.cb, k.arena.handle, side.handle, 1, &region)
	r.Barrier()
}

// FromSide records a copy of n floats from the side buffer at sideAt to the
// arena at arenaAt, then a barrier.
func (k *K2) FromSide(r *Recorder, side *Buffer, sideAt, arenaAt, n uint32) {
	region := bufferCopy{srcOffset: 4 * uint64(sideAt), dstOffset: 4 * uint64(arenaAt), size: 4 * uint64(n)}
	vkCmdCopyBuffer(r.cb, side.handle, k.arena.handle, 1, &region)
	r.Barrier()
}

// SideToSide records a copy of n floats inside side buffers.
func (k *K2) SideToSide(r *Recorder, dst *Buffer, dstAt uint32, src *Buffer, srcAt, n uint32) {
	region := bufferCopy{srcOffset: 4 * uint64(srcAt), dstOffset: 4 * uint64(dstAt), size: 4 * uint64(n)}
	vkCmdCopyBuffer(r.cb, src.handle, dst.handle, 1, &region)
	r.Barrier()
}

// ZeroSide records a fill of a side buffer with zeros.
func (k *K2) ZeroSide(r *Recorder, side *Buffer) {
	r.Fill(side, 0)
	r.Barrier()
}
