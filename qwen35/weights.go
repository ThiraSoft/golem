package qwen35

import (
	"fmt"

	"github.com/ThiraSoft/golem/nn"
	"github.com/ThiraSoft/golem/tensors"
)

type BlockWeights struct {
	AttnNorm []float32
	FFNNorm  []float32

	// Full Attention weights
	QNorm []float32
	KNorm []float32
	Q     nn.Matrix // [5120, 12288] (fused Q [6144] and Gate [6144])
	K     nn.Matrix // [5120, 1024]
	V     nn.Matrix // [5120, 1024]
	O     nn.Matrix // [6144, 5120]

	// Linear Attention (Gated Delta Net) weights
	QKV       nn.Matrix // [5120, 10240]
	AttnGate  nn.Matrix // [5120, 6144] (Gate Z)
	Conv1D    []float32 // [4, 10240]
	SSMA      []float32 // [48]
	SSMAlpha  nn.Matrix // [5120, 48]
	SSMBeta   nn.Matrix // [5120, 48]
	SSMDtBias []float32 // [48]
	SSMNorm   []float32 // [128]
	SSMOut    nn.Matrix // [6144, 5120] (Q5_K or Q4_K)
	// SSMOutGather reorders the output projection's input before it is read,
	// input[i] = y[SSMOutGather[i]], and is nil unless a Prism file asks for
	// it: see prism.go. It lives here and not on nn.Matrix because a closure
	// copies a Matrix by value only up to 128 bytes, and one more slice put it
	// past that and every product on the processor allocated once more.
	SSMOutGather []int32

	// FFN weights (shared by both block types)
	Gate nn.Matrix // [5120, 17408]
	Up   nn.Matrix // [5120, 17408]
	Down nn.Matrix // [17408, 5120]
}

type MTPWeights struct {
	ENorm          []float32
	HNorm          []float32
	EHProj         nn.Matrix // [10240, 5120] Q8_0
	SharedHeadNorm []float32
	HasMTP         bool
}

type Weights struct {
	TokenEmbd  nn.Matrix
	OutputNorm []float32
	OutputHead nn.Matrix
	Blocks     []BlockWeights
	MTP        MTPWeights

	// Rotated says the file's projections carry Prism's activation rotation.
	Rotated bool
}

func LoadWeights(g *tensors.GGUF, cfg *Config) (*Weights, error) {
	w := &Weights{
		Blocks: make([]BlockWeights, len(cfg.Blocks)),
	}

	embd, ok := g.Tensors["token_embd.weight"]
	if !ok {
		return nil, fmt.Errorf("token_embd.weight missing")
	}
	q, ok := nn.QuantOf(embd.DType)
	if !ok {
		return nil, fmt.Errorf("token_embd format %s unsupported", embd.DType)
	}
	w.TokenEmbd = nn.Matrix{
		Data:  embd.Raw,
		Quant: q,
		Rows:  cfg.Vocab,
		Cols:  cfg.Dim,
	}
	bindGolem(g, &w.TokenEmbd, "token_embd.weight")

	outNorm, ok := g.Tensors["output_norm.weight"]
	if !ok {
		return nil, fmt.Errorf("output_norm.weight missing")
	}
	var err error
	if w.OutputNorm, err = outNorm.F32(); err != nil {
		return nil, err
	}

	if outHead, ok := g.Tensors["output.weight"]; ok {
		hq, _ := nn.QuantOf(outHead.DType)
		w.OutputHead = nn.Matrix{
			Data:  outHead.Raw,
			Quant: hq,
			Rows:  cfg.Vocab,
			Cols:  cfg.Dim,
		}
		bindGolem(g, &w.OutputHead, "output.weight")
	} else {
		w.OutputHead = w.TokenEmbd
	}

	for i, bc := range cfg.Blocks {
		loadBlock(g, i, bc, cfg, &w.Blocks[i])
	}

	loadMTP(g, cfg, w)

	if err := bindPrism(g, w, cfg); err != nil {
		return nil, err
	}

	return w, nil
}

// loadBlock binds block i's weights, of configuration bc, from g.
func loadBlock(g *tensors.GGUF, i int, bc BlockConfig, cfg *Config, bw *BlockWeights) {
	prefix := fmt.Sprintf("blk.%d.", i)

	// Norms
	if t, ok := g.Tensors[prefix+"attn_norm.weight"]; ok {
		bw.AttnNorm, _ = t.F32()
	}
	if t, ok := g.Tensors[prefix+"post_attention_norm.weight"]; ok {
		bw.FFNNorm, _ = t.F32()
	}

	// FFN
	bindMatrix(g, prefix+"ffn_gate.weight", &bw.Gate, bc.FFN, cfg.Dim)
	bindMatrix(g, prefix+"ffn_up.weight", &bw.Up, bc.FFN, cfg.Dim)
	bindMatrix(g, prefix+"ffn_down.weight", &bw.Down, cfg.Dim, bc.FFN)

	if bc.Type == BlockFullAttn {
		// In Qwen 3.8, Q is fused with Gate: [5120, Heads*HeadDim*2]
		bindMatrix(g, prefix+"attn_q.weight", &bw.Q, bc.Heads*bc.HeadDim*2, cfg.Dim)
		bindMatrix(g, prefix+"attn_k.weight", &bw.K, bc.KVHeads*bc.HeadDim, cfg.Dim)
		bindMatrix(g, prefix+"attn_v.weight", &bw.V, bc.KVHeads*bc.HeadDim, cfg.Dim)
		bindMatrix(g, prefix+"attn_output.weight", &bw.O, cfg.Dim, bc.Heads*bc.HeadDim)
		if t, ok := g.Tensors[prefix+"attn_q_norm.weight"]; ok {
			bw.QNorm, _ = t.F32()
		}
		if t, ok := g.Tensors[prefix+"attn_k_norm.weight"]; ok {
			bw.KNorm, _ = t.F32()
		}
	} else {
		// Linear Attention (Gated Delta Net)
		bindMatrix(g, prefix+"attn_qkv.weight", &bw.QKV, 10240, cfg.Dim)
		bindMatrix(g, prefix+"attn_gate.weight", &bw.AttnGate, bc.SSMInnerSize, cfg.Dim)
		bindMatrix(g, prefix+"ssm_out.weight", &bw.SSMOut, cfg.Dim, bc.SSMInnerSize)
		bindMatrix(g, prefix+"ssm_alpha.weight", &bw.SSMAlpha, bc.SSMTimeStepRank, cfg.Dim)
		bindMatrix(g, prefix+"ssm_beta.weight", &bw.SSMBeta, bc.SSMTimeStepRank, cfg.Dim)

		if t, ok := g.Tensors[prefix+"ssm_conv1d.weight"]; ok {
			bw.Conv1D, _ = t.F32()
		}
		if t, ok := g.Tensors[prefix+"ssm_a"]; ok {
			bw.SSMA, _ = t.F32()
		}
		if t, ok := g.Tensors[prefix+"ssm_dt.bias"]; ok {
			bw.SSMDtBias, _ = t.F32()
		}
		if t, ok := g.Tensors[prefix+"ssm_norm.weight"]; ok {
			bw.SSMNorm, _ = t.F32()
		}
	}
}

// loadMTP binds the prediction block's own weights from g: the front of the
// last block, which the checkpoint counts past the trunk.
func loadMTP(g *tensors.GGUF, cfg *Config, w *Weights) {
	prefix := fmt.Sprintf("blk.%d.nextn.", len(cfg.Blocks)-1)
	if t, ok := g.Tensors[prefix+"enorm.weight"]; ok {
		w.MTP.ENorm, _ = t.F32()
		w.MTP.HasMTP = true
	}
	if t, ok := g.Tensors[prefix+"hnorm.weight"]; ok {
		w.MTP.HNorm, _ = t.F32()
	}
	if t, ok := g.Tensors[prefix+"shared_head_norm.weight"]; ok {
		w.MTP.SharedHeadNorm, _ = t.F32()
	}
	bindMatrix(g, prefix+"eh_proj.weight", &w.MTP.EHProj, cfg.Dim, cfg.Dim*2)
}

func bindMatrix(g *tensors.GGUF, name string, m *nn.Matrix, rows, cols int) {
	t, ok := g.Tensors[name]
	if !ok {
		return
	}
	q, _ := nn.QuantOf(t.DType)
	m.Data = t.Raw
	m.Quant = q
	m.Rows = rows
	m.Cols = cols
	bindGolem(g, m, name)
}

// bindGolem gives a Golem matrix the vector its activation must go through and
// the rotation that follows it, both from the file under a name
// nn.GolemVectorNames knows. A matrix in any other format has neither and this
// leaves it alone; the product does the transform itself, so nothing else in
// this package changes.
func bindGolem(g *tensors.GGUF, m *nn.Matrix, name string) {
	width, err := g.Uint32("golem.hadamard_group")
	if err != nil || width == 0 || !m.Quant.Golem() {
		return
	}
	for _, at := range nn.GolemVectorNames(name) {
		t, ok := g.Tensors[at]
		if !ok {
			continue
		}
		v, err := t.F32()
		if err != nil || len(v) != m.Cols {
			continue
		}
		m.Pre, m.HadGroup = v, int(width)
		return
	}
}

// floatInputs says every matrix of every block reads its activation as floats
// or prepares it itself, so that a block's batches need no quantized form.
func (w *Weights) floatInputs() bool {
	for i := range w.Blocks {
		b := &w.Blocks[i]
		for _, m := range []nn.Matrix{b.Q, b.K, b.V, b.O, b.QKV, b.AttnGate, b.SSMAlpha, b.SSMBeta, b.SSMOut, b.Gate, b.Up, b.Down} {
			if m.Data == nil {
				continue
			}
			switch m.Quant {
			case nn.PQ2_0, nn.PTQ1_0, nn.BF16, nn.F16, nn.F32:
			default:
				return false
			}
		}
	}
	return true
}
