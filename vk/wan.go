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
