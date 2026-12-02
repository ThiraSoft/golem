package wan

// The text encoder: umT5-XXL's encoder (comfy/text_encoders/t5.py with
// umt5_config_xxl.json), from ComfyUI's fp8 checkpoint with a scale a
// tensor. Twenty-four layers of T5: an RMS norm without a mean, attention
// without a scale and with a relative position bias every layer learns its
// own of, a feed forward of gelu(x·W0)·(x·W1), and a last norm.
//
// ComfyUI pads the prompt to 512 tokens and masks the pads as keys, then
// zeroes their outputs: the real tokens' outputs are what the prompt alone
// gives, so only those run here, and the rest of the 512 are zeros.
//
// The weights stay in system memory, which the card reads across the bus: a
// prompt reads each once, about 4.6 GB, which costs the bus about a second
// and none of the card the DiT wants.

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/ThiraSoft/golem/tensors"
	"github.com/ThiraSoft/golem/vk"
)

const (
	encWidth   = 4096
	encHeads   = 64
	encHeadDim = 64
	encFFN     = 10240
	encLayers  = 24
	encVocab   = 256384
	encEps     = 1e-6
	encBuckets = 32
)

type encLayer struct {
	q, k, v, o, wi0, wi1, wo int
	scale                    [7]float32
	attnNorm, ffNorm, bias   uint32
}

// Encoder is umT5-XXL on the card.
type Encoder struct {
	k       *vk.K2
	ck      *checkpoint
	embed   tensors.Tensor
	layers  [encLayers]encLayer
	final   uint32
	buckets uint32

	x, n, q, kk, v, att, g, u uint32
	programs                  map[int]*vk.Program
}

// relativeBucket is T5's bucket for a key rel positions after its query,
// bidirectional over 32 buckets up to a distance of 128, in float32 as torch
// computes it.
func relativeBucket(rel int) int {
	b := 0
	const half = encBuckets / 2
	if rel > 0 {
		b = half
	}
	if rel < 0 {
		rel = -rel
	}
	const exact = half / 2
	if rel < exact {
		return b + rel
	}
	l := float32(math.Log(float64(float32(rel) / exact)))
	l = l / float32(math.Log(128.0/exact)) * float32(half-exact)
	large := exact + int(l)
	if large > half-1 {
		large = half - 1
	}
	return b + large
}

// OpenEncoder reads the encoder; its products stay in system memory.
func OpenEncoder(d *vk.Device, path string) (*Encoder, error) {
	ck, err := openCheckpoint(path)
	if err != nil {
		return nil, err
	}
	e := &Encoder{ck: ck, programs: map[int]*vk.Program{}}
	fail := func(err error) (*Encoder, error) {
		e.Close()
		return nil, err
	}
	if e.embed, err = ck.get("shared.weight", "F16", encVocab, encWidth); err != nil {
		return fail(err)
	}
	var par params
	bk := make([]float32, 2*TextLen-1)
	for i := range bk {
		bk[i] = float32(relativeBucket(i - (TextLen - 1)))
	}
	e.buckets = par.add(bk)
	names := [7]string{"layer.0.SelfAttention.q", "layer.0.SelfAttention.k", "layer.0.SelfAttention.v", "layer.0.SelfAttention.o",
		"layer.1.DenseReluDense.wi_0", "layer.1.DenseReluDense.wi_1", "layer.1.DenseReluDense.wo"}
	for i := range e.layers {
		l := &e.layers[i]
		pre := fmt.Sprintf("encoder.block.%d.", i)
		for j, name := range names {
			if l.scale[j], err = ck.scalar(pre + name + ".scale_weight"); err != nil {
				return fail(err)
			}
		}
		an, err := ck.floats(pre+"layer.0.layer_norm.weight", encWidth)
		if err != nil {
			return fail(err)
		}
		fn, err := ck.floats(pre+"layer.1.layer_norm.weight", encWidth)
		if err != nil {
			return fail(err)
		}
		bias, err := ck.floats(pre+"layer.0.SelfAttention.relative_attention_bias.weight", encBuckets*encHeads)
		if err != nil {
			return fail(err)
		}
		l.attnNorm, l.ffNorm, l.bias = par.add(an), par.add(fn), par.add(bias)
	}
	fin, err := ck.floats("encoder.final_layer_norm.weight", encWidth)
	if err != nil {
		return fail(err)
	}
	e.final = par.add(fin)

	var a arena
	T := TextLen
	e.x = a.take(T * encWidth)
	e.n = a.take(T * encWidth)
	e.q = a.take(T * encWidth)
	e.kk = a.take(T * encWidth)
	e.v = a.take(T * encWidth)
	e.att = a.take(T * encWidth)
	e.g = a.take(T * encFFN)
	e.u = a.take(T * encFFN)
	if e.k, err = vk.NewK2(d, a.n, par.data); err != nil {
		return fail(err)
	}
	dr, err := newDirectReader(ck.m)
	if err != nil {
		return fail(err)
	}
	defer dr.close()
	shapes := [7][2]int{{encWidth, encWidth}, {encWidth, encWidth}, {encWidth, encWidth}, {encWidth, encWidth},
		{encFFN, encWidth}, {encFFN, encWidth}, {encWidth, encFFN}}
	for i := range e.layers {
		l := &e.layers[i]
		pre := fmt.Sprintf("encoder.block.%d.", i)
		handles := [7]*int{&l.q, &l.k, &l.v, &l.o, &l.wi0, &l.wi1, &l.wo}
		for j, name := range names {
			t, err := ck.get(pre+name+".weight", "F8_E4M3", shapes[j][0], shapes[j][1])
			if err != nil {
				return fail(err)
			}
			raw, err := dr.read(t)
			if err != nil {
				return fail(err)
			}
			if *handles[j], err = e.k.AddHostWeights(raw); err != nil {
				return fail(err)
			}
		}
	}
	return e, nil
}

func (e *Encoder) program(tokens int) (*vk.Program, error) {
	if p, ok := e.programs[tokens]; ok {
		return p, nil
	}
	T := uint32(tokens)
	mm := func(r *vk.Recorder, w int, scale float32, outs, ins, x, y, mode uint32) {
		e.k.MM(r, w, true, vk.K2MM{Outputs: outs, Inputs: ins, Cols: T, X: x, XStride: ins, Y: y, YStride: outs,
			Bias: vk.K2None, Scale: scale, Mode: mode})
	}
	norm := func(r *vk.Recorder, w uint32, dst uint32) {
		e.k.WanNorm(r, vk.K2WanNorm{Src: e.x, SrcStride: encWidth, Dst: dst, DstStride: encWidth, N: encWidth, Rows: T,
			Weight: w, Bias: vk.K2None, ScaleA: vk.K2None, Eps: encEps, RMS: 1})
	}
	p, err := e.k.Compile(func(r *vk.Recorder) {
		for _, l := range e.layers {
			norm(r, l.attnNorm, e.n)
			mm(r, l.q, l.scale[0], encWidth, encWidth, e.n, e.q, vk.K2Store)
			mm(r, l.k, l.scale[1], encWidth, encWidth, e.n, e.kk, vk.K2Store)
			mm(r, l.v, l.scale[2], encWidth, encWidth, e.n, e.v, vk.K2Store)
			e.k.WanT5Attn(r, vk.K2WanT5Attn{Q: e.q, K: e.kk, V: e.v, O: e.att, Stride: encWidth,
				Tokens: T, Heads: encHeads, Bias: l.bias, Bucket: e.buckets})
			mm(r, l.o, l.scale[3], encWidth, encWidth, e.att, e.x, vk.K2Add)
			norm(r, l.ffNorm, e.n)
			mm(r, l.wi0, l.scale[4], encFFN, encWidth, e.n, e.g, vk.K2Store)
			mm(r, l.wi1, l.scale[5], encFFN, encWidth, e.n, e.u, vk.K2Store)
			e.k.Act(r, vk.K2Act{X: e.g, XStride: encFFN, Y: e.u, YStride: encFFN, N: encFFN, Rows: T, Op: vk.K2GeGLU})
			mm(r, l.wo, l.scale[6], encWidth, encFFN, e.g, e.x, vk.K2Add)
		}
		norm(r, e.final, e.n)
	})
	if err != nil {
		return nil, err
	}
	e.programs[tokens] = p
	return p, nil
}

// Encode is the conditioning the DiT reads: TextLen rows of 4096, the
// prompt's tokens' then zeros.
func (e *Encoder) Encode(ids []int32) ([]float32, error) {
	T := len(ids)
	if T == 0 || T > TextLen {
		return nil, fmt.Errorf("wan: a prompt of %d tokens, want 1 to %d", T, TextLen)
	}
	x := make([]float32, T*encWidth)
	for i, id := range ids {
		if id < 0 || int(id) >= encVocab {
			return nil, fmt.Errorf("wan: token %d is outside the vocabulary", id)
		}
		row := e.embed.Raw[int(id)*encWidth*2:]
		for j := 0; j < encWidth; j++ {
			x[i*encWidth+j] = halfToFloat(binary.LittleEndian.Uint16(row[2*j:]))
		}
	}
	if err := e.k.Write(int(e.x), x); err != nil {
		return nil, err
	}
	prog, err := e.program(T)
	if err != nil {
		return nil, err
	}
	if err := prog.Run(); err != nil {
		return nil, err
	}
	out, err := e.k.Read(int(e.n), T*encWidth)
	if err != nil {
		return nil, err
	}
	cond := make([]float32, TextLen*encWidth)
	copy(cond, out)
	return cond, nil
}

// Trim gives the encoder's working memory back to the card.
func (e *Encoder) Trim() {
	for _, p := range e.programs {
		p.Close()
	}
	e.programs = map[int]*vk.Program{}
	e.k.FreeArena()
}

// Close frees the card and the checkpoint.
func (e *Encoder) Close() {
	for _, p := range e.programs {
		p.Close()
	}
	e.programs = nil
	if e.k != nil {
		e.k.Close()
		e.k = nil
	}
	if e.ck != nil {
		e.ck.close()
		e.ck = nil
	}
}
