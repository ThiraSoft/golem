package vk

// Wan 2.2's kernels beside Krea 2's (wan/ lays the networks out): its
// LayerNorm with an affine part and an adaLN modulation, its gated residual,
// and umT5's attention with a relative position bias.

import (
	_ "embed"
	"os"
	"unsafe"
)

//go:generate glslc -O --target-env=vulkan1.1 -fshader-stage=compute shaders/wan_norm.comp -o shaders/wan_norm.spv
//go:generate glslc -O --target-env=vulkan1.1 -fshader-stage=compute shaders/wan_gate.comp -o shaders/wan_gate.spv
//go:generate glslc -O --target-env=vulkan1.1 -fshader-stage=compute shaders/wan_t5attn.comp -o shaders/wan_t5attn.spv
//go:generate glslc -O --target-env=vulkan1.1 -fshader-stage=compute shaders/wan_conv.comp -o shaders/wan_conv.spv
//go:generate glslc -O --target-env=vulkan1.1 -fshader-stage=compute -DBM=64 shaders/wan_conv.comp -o shaders/wan_conv64.spv

//go:embed shaders/wan_norm.spv
var wanNormSPIRV []byte

//go:embed shaders/wan_gate.spv
var wanGateSPIRV []byte

//go:embed shaders/wan_t5attn.spv
var wanT5AttnSPIRV []byte

//go:generate glslc -O --target-env=vulkan1.3 -fshader-stage=compute shaders/wan_kv8.comp -o shaders/wan_kv8.spv
//go:generate glslc -O --target-env=vulkan1.3 -fshader-stage=compute -DSTATS shaders/wan_kv8.comp -o shaders/wan_kv8max.spv
//go:generate glslc -O --target-env=vulkan1.3 -fshader-stage=compute shaders/wan_flash8.comp -o shaders/wan_flash8.spv

//go:embed shaders/wan_kv8.spv
var wanKV8SPIRV []byte

//go:embed shaders/wan_kv8max.spv
var wanKV8MaxSPIRV []byte

//go:embed shaders/wan_flash8.spv
var wanFlash8SPIRV []byte

func (k k2Kernel) float8() bool {
	return k == k2WanKV8Max || k == k2WanKV8 || k == k2WanFlash8
}

type wanKV8Push struct {
	k, kStride, v, vStride, tokens, np, kt, vt, ks, vs, st, chunks uint32
}

type wanFlash8Push struct {
	q, qStride, o, oStride, queries, keys, np, kt, vt, ks, vs, tiles uint32
	scale                                                            float32
}

// NoFloat8Attention keeps the long attention in fp16 whatever asks for it.
var NoFloat8Attention = os.Getenv("GOLEM_WAN_FP16_ATTN") != ""

// WanAttn8 records a's attention, one sequence of heads of 128, in eight bits.
// At 832 × 480 and 81 frames (32 760 tokens, 40 heads) it takes 173 ms where
// the fp16 one takes 224: the softmax, not the matrix cores, is most of it
// now. A call of the DiT comes out 1 to 3% off ComfyUI's where fp16 is 0.1%,
// half of it from the values in fp8 (in fp16 beside int8 scores it was
// slower than fp16 throughout).
// (shaders/wan_kv8.comp, shaders/wan_flash8.comp): the keys
// and values to fp8 in k.kv, then the attention. It says false, recording
// nothing, when the card or the room for it is not there.
func (k *K2) WanAttn8(r *Recorder, a K2Attn) bool {
	if NoFloat8Attention || !k.d.float8 || k.kv == nil || a.Seqs != 1 || a.Group != 1 || a.HeadDim != 128 {
		return false
	}
	heads := uint32(a.Heads)
	np := kvRows(a.Keys)
	kt := uint32(0)
	vt := heads * np * 128
	ks := 2 * heads * np * 128 / 4
	vs := ks + heads*np
	st := vs + heads*128
	chunks := (a.Keys + 511) / 512
	if int(st+heads*chunks*256)*4 > k.kvBytes {
		return false
	}
	kv := wanKV8Push{a.K, a.KStride, a.V, a.VStride, a.Keys, np, kt, vt, ks, vs, st, chunks}
	r.DispatchColumns(k.set(k2WanKV8Max, -1), chunks, heads, unsafe.Pointer(&kv))
	r.Barrier()
	r.DispatchColumns(k.set(k2WanKV8, -1), np/64, heads, unsafe.Pointer(&kv))
	r.Barrier()
	tiles := (a.Queries + k2FlashRows - 1) / k2FlashRows
	f := wanFlash8Push{a.Q, a.QStride, a.O, a.OStride, a.Queries, a.Keys, np, kt, vt, ks, vs, tiles, a.Scale}
	r.DispatchColumns(k.set(k2WanFlash8, -1), tiles, heads, unsafe.Pointer(&f))
	r.Barrier()
	return true
}

//go:embed shaders/wan_conv.spv
var wanConvSPIRV []byte

//go:embed shaders/wan_conv64.spv
var wanConv64SPIRV []byte

// K2WanConv is the video VAE's convolution with its shared dimension
// tap-major (shaders/wan_conv.comp): Depth frames (X0 the oldest, X2 the
// one it is at; X0 alone when Depth is 1) of Taps taps of Inputs channels,
// Inputs a multiple of 32.
type K2WanConv struct {
	Outputs, Inputs uint32
	H, W            uint32
	Taps, Depth     uint32
	WAt, KStride    uint32
	X0, X1, X2, Y   uint32
	Bias            uint32
	Residual        uint32
	Up              uint32
	Down            uint32
}

// WanConv records the convolution; tiles of 64 rows for 64·k outputs that
// tiles of 128 would leave a third or a quarter idle.
func (k *K2) WanConv(r *Recorder, w int, c K2WanConv) {
	if c.Depth == 1 {
		c.X1, c.X2 = c.X0, c.X0
	}
	kern, bm := k2WanConv, uint32(128)
	if c.Outputs%128 != 0 {
		kern, bm = k2WanConv64, 64
	}
	tiles := int((c.Outputs+bm-1)/bm) * int((c.H*c.W+127)/128)
	k.dispatch(r, kern, w, tiles, unsafe.Pointer(&c))
}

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

// Streamed weights: a network bigger than the card keeps some of its
// weights in system memory and copies them, before they are used, into slots
// on the card that the products read. A product reading across the bus reads
// its weights again for every band of columns; a copy reads them once.

// AddStreamedWeights keeps one tensor's bytes in system memory, to be copied
// into a slot (CopyWeights), and returns its handle.
func (k *K2) AddStreamedWeights(data []byte) (int, error) {
	size := (len(data) + 15) &^ 15
	b, err := k.d.Host(size, bufferUsageStorage|bufferUsageTransferSrc)
	if err != nil {
		return 0, err
	}
	copyWide(b.Bytes(), data)
	k.weights = append(k.weights, b)
	return len(k.weights) - 1, nil
}

// AddSlot makes room on the card for weights of bytes, which CopyWeights
// fills, and returns its handle.
func (k *K2) AddSlot(bytes int) (int, error) {
	b, err := k.d.Local((bytes+15)&^15, bufferUsageStorage|bufferUsageTransferDst)
	if err != nil {
		return 0, err
	}
	k.weights = append(k.weights, b)
	return len(k.weights) - 1, nil
}

// CopyWeights records a copy of the weights of handle src into the slot dst.
// A barrier follows.
func (k *K2) CopyWeights(r *Recorder, dst, src int) {
	s, d := k.weights[src], k.weights[dst]
	region := bufferCopy{size: uint64(min(s.size, d.size))}
	vkCmdCopyBuffer(r.cb, s.handle, d.handle, 1, &region)
	r.Barrier()
}

// SetParams writes floats into the parameter buffer at an offset in floats:
// a LoRA that changes biases and norm weights changes them there.
func (k *K2) SetParams(at int, data []float32) error {
	if len(data) == 0 {
		return nil
	}
	return k.d.CopyInto(k.params, at*4, floatBytes(data))
}
