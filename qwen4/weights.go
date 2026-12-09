package qwen4

import (
	"fmt"
	"github.com/ThiraSoft/golem/nn"
	"github.com/ThiraSoft/golem/qwen35"
	"github.com/ThiraSoft/golem/tensors"
	"slices"
)

type mixer struct {
	norm     []float32
	down, up nn.Matrix
}
type expert struct{ gate, up, down nn.Matrix }
type block struct {
	attention              qwen35.BlockWeights
	beforeAttn, beforeFFN  mixer
	router, sharedGate     nn.Matrix
	shared                 expert
	experts                []expert
	indexQ, indexK         nn.Matrix
	indexQNorm, indexKNorm []float32
}
type pleWeights struct {
	key, value                         nn.Matrix
	keyNorm, queryNorm, convNorm, conv []float32
}

type loader struct {
	g   *tensors.GGUF
	err error
}

func (l *loader) tensor(name string, shape ...int) tensors.Tensor {
	if l.err != nil {
		return tensors.Tensor{}
	}
	t, err := l.g.Get(name)
	if err != nil {
		l.err = err
		return tensors.Tensor{}
	}
	if !slices.Equal(t.Shape, shape) {
		l.err = fmt.Errorf("qwen4: %s has shape %v, expected %v", name, t.Shape, shape)
		return tensors.Tensor{}
	}
	return t
}
func (l *loader) matrix(name string, cols, rows int) nn.Matrix {
	t := l.tensor(name, cols, rows)
	if l.err != nil {
		return nn.Matrix{}
	}
	q, ok := nn.QuantOf(t.DType)
	if !ok {
		l.err = fmt.Errorf("qwen4: unsupported %s in %s", t.DType, name)
	}
	return nn.Matrix{Data: t.Raw, Cols: cols, Rows: rows, Quant: q}
}
func (l *loader) vector(name string, shape ...int) []float32 {
	t := l.tensor(name, shape...)
	if l.err != nil {
		return nil
	}
	if t.DType == "F16" {
		n := len(t.Raw) / 2
		v := make([]float32, n)
		m := nn.Matrix{Rows: 1, Cols: n, Quant: nn.F16, Data: t.Raw}
		m.Row(0, v)
		return v
	}
	v, err := t.F32()
	if err != nil {
		l.err = err
	}
	return v
}
func (l *loader) mixer(prefix string, head bool) mixer {
	down := "down_inject"
	rows := 260
	if head {
		down = "down"
		rows = 256
	}
	return mixer{
		norm: l.vector(prefix+"norm.weight", 8192),
		down: l.matrix(prefix+down+".weight", 8192, rows),
		up:   l.matrix(prefix+"up.weight", 256, 8192),
	}
}
func rowsOf(m nn.Matrix, first, n int) nn.Matrix {
	stride := m.RowBytes()
	m.Data = m.Data[first*stride : (first+n)*stride]
	m.Rows = n
	return m
}
func (l *loader) expertBank(name string, cols, rows int) []nn.Matrix {
	t := l.tensor(name, cols, rows, 256)
	if l.err != nil {
		return nil
	}
	q, ok := nn.QuantOf(t.DType)
	if !ok {
		l.err = fmt.Errorf("qwen4: unsupported expert type %s", t.DType)
		return nil
	}
	m := nn.Matrix{Cols: cols, Rows: rows * 256, Data: t.Raw, Quant: q}
	bank := make([]nn.Matrix, 256)
	for i := range bank {
		bank[i] = rowsOf(m, i*rows, rows)
	}
	return bank
}
func (l *loader) block(i int, recurrent bool) block {
	p := fmt.Sprintf("blk.%d.", i)
	var b block
	b.beforeAttn = l.mixer(p+"hc_attn_", false)
	b.beforeFFN = l.mixer(p+"hc_ffn_", false)
	w := &b.attention
	if recurrent {
		fused := l.matrix(p+"attn_qkv_gate.weight", 2048, 12288)
		ba := l.matrix(p+"ssm_beta_alpha.weight", 2048, 64)
		if l.err != nil {
			return b
		}
		w.QKV = rowsOf(fused, 0, 8192)
		w.AttnGate = rowsOf(fused, 8192, 4096)
		w.SSMBeta = rowsOf(ba, 0, 32)
		w.SSMAlpha = rowsOf(ba, 32, 32)
		w.SSMA = l.vector(p+"ssm_a", 32)
		w.SSMDtBias = l.vector(p+"ssm_dt.bias", 32)
		w.Conv1D = l.vector(p+"ssm_conv1d.weight", 4, 8192)
		w.SSMNorm = l.vector(p+"ssm_norm.weight", 128)
		w.SSMOut = l.matrix(p+"ssm_out.weight", 4096, 2048)
	} else {
		w.Q = l.matrix(p+"attn_q.weight", 2048, 8192)
		w.K = l.matrix(p+"attn_k.weight", 2048, 512)
		w.V = l.matrix(p+"attn_v.weight", 2048, 512)
		w.O = l.matrix(p+"attn_output.weight", 4096, 2048)
		w.QNorm = l.vector(p+"attn_q_norm.weight", 256)
		w.KNorm = l.vector(p+"attn_k_norm.weight", 256)
		b.indexQ = l.matrix(p+"indexer.q_proj.weight", 2048, 512)
		b.indexK = l.matrix(p+"indexer.k_proj.weight", 2048, 128)
		b.indexQNorm = l.vector(p+"indexer.q_norm.weight", 128)
		b.indexKNorm = l.vector(p+"indexer.k_norm.weight", 128)
	}
	b.router = l.matrix(p+"ffn_gate_inp.weight", 2048, 256)
	t := l.tensor(p+"ffn_gate_inp_shexp.weight", 2048)
	if t.DType != "F32" && l.err == nil {
		l.err = fmt.Errorf("qwen4: unsupported shared gate type %s", t.DType)
	}
	b.sharedGate = nn.Matrix{Data: t.Raw, Rows: 1, Cols: 2048, Quant: nn.F32}
	b.shared = expert{
		gate: l.matrix(p+"ffn_gate_shexp.weight", 2048, 512),
		up:   l.matrix(p+"ffn_up_shexp.weight", 2048, 512),
		down: l.matrix(p+"ffn_down_shexp.weight", 512, 2048),
	}
	gate := l.expertBank(p+"ffn_gate_exps.weight", 2048, 512)
	up := l.expertBank(p+"ffn_up_exps.weight", 2048, 512)
	down := l.expertBank(p+"ffn_down_exps.weight", 512, 2048)
	if l.err == nil {
		b.experts = make([]expert, len(gate))
		for j := range gate {
			b.experts[j] = expert{gate[j], up[j], down[j]}
		}
	}
	return b
}
