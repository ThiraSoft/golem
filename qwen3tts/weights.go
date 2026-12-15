package qwen3tts

import (
	"fmt"

	"github.com/ThiraSoft/golem/nn"
	"github.com/ThiraSoft/golem/qwen"
	"github.com/ThiraSoft/golem/tensors"
)

// talkerWeights is everything of model.safetensors but the speaker encoder.
// The matrices point into the mapping: bfloat16, read as they are on the
// processor, converted to Q8_0 when the stacks go on a card.
type talkerWeights struct {
	talker, predictor *qwen.Weights

	textEmbed  nn.Matrix // [text vocab][2048], read a row at a time
	textFC1    nn.Matrix // the text projection, with biases
	textFC2    nn.Matrix
	codecEmbed nn.Matrix     // [3072][2048], the first group's codes and the tags
	codecHead  nn.Matrix     // [3072][2048]
	cpEmbed    [15]nn.Matrix // groups 1..15, [2048][2048]
	cpHead     [15]nn.Matrix // [2048][1024]
	cpProj     nn.Matrix     // 2048 to 1024, with a bias
}

func matrix(f *tensors.Model, name string) (nn.Matrix, error) {
	t, err := f.Get(name)
	if err != nil {
		return nn.Matrix{}, err
	}
	if len(t.Shape) != 2 {
		return nn.Matrix{}, fmt.Errorf("qwen3tts: %s has %d dimensions", name, len(t.Shape))
	}
	q, ok := nn.QuantOf(t.DType)
	if !ok {
		return nn.Matrix{}, fmt.Errorf("qwen3tts: %s is %s", name, t.DType)
	}
	return nn.Matrix{Data: t.Raw, Quant: q, Rows: t.Shape[0], Cols: t.Shape[1]}, nil
}

func vector(f *tensors.Model, name string) ([]float32, error) {
	t, err := f.Get(name)
	if err != nil {
		return nil, err
	}
	return t.F32()
}

func linear(f *tensors.Model, name string, bias bool) (nn.Matrix, error) {
	m, err := matrix(f, name+".weight")
	if err != nil || !bias {
		return m, err
	}
	m.Bias, err = vector(f, name+".bias")
	return m, err
}

// stack binds one Qwen3 stack under prefix, checking every shape against sc.
func stack(f *tensors.Model, prefix string, sc stackConfig) (*qwen.Config, *qwen.Weights, error) {
	cfg := &qwen.Config{Arch: "qwen3tts", Dim: sc.Hidden, Vocab: sc.Vocab, Eps: float32(sc.Eps)}
	w := &qwen.Weights{Blocks: make([]qwen.BlockWeights, sc.Layers)}
	var err error
	if w.OutputNorm, err = vector(f, prefix+".norm.weight"); err != nil {
		return nil, nil, err
	}
	for i := 0; i < sc.Layers; i++ {
		cfg.Blocks = append(cfg.Blocks, qwen.BlockConfig{
			Index: i, Heads: sc.Heads, KVHeads: sc.KVHeads, HeadDim: sc.HeadDim,
			RoPEBase: sc.RopeTheta, RoPEDims: sc.HeadDim, FFN: sc.FFN,
		})
		p := fmt.Sprintf("%s.layers.%d.", prefix, i)
		b := &w.Blocks[i]
		for _, v := range []struct {
			into *[]float32
			name string
		}{
			{&b.AttnNorm, "input_layernorm.weight"}, {&b.FFNNorm, "post_attention_layernorm.weight"},
			{&b.QNorm, "self_attn.q_norm.weight"}, {&b.KNorm, "self_attn.k_norm.weight"},
		} {
			if *v.into, err = vector(f, p+v.name); err != nil {
				return nil, nil, err
			}
		}
		for _, m := range []struct {
			into       *nn.Matrix
			name       string
			rows, cols int
		}{
			{&b.Q, "self_attn.q_proj.weight", sc.Heads * sc.HeadDim, sc.Hidden},
			{&b.K, "self_attn.k_proj.weight", sc.KVHeads * sc.HeadDim, sc.Hidden},
			{&b.V, "self_attn.v_proj.weight", sc.KVHeads * sc.HeadDim, sc.Hidden},
			{&b.O, "self_attn.o_proj.weight", sc.Hidden, sc.Heads * sc.HeadDim},
			{&b.Gate, "mlp.gate_proj.weight", sc.FFN, sc.Hidden},
			{&b.Up, "mlp.up_proj.weight", sc.FFN, sc.Hidden},
			{&b.Down, "mlp.down_proj.weight", sc.Hidden, sc.FFN},
		} {
			if *m.into, err = matrix(f, p+m.name); err != nil {
				return nil, nil, err
			}
			if m.into.Rows != m.rows || m.into.Cols != m.cols {
				return nil, nil, fmt.Errorf("qwen3tts: %s%s is %dx%d, expected %dx%d",
					p, m.name, m.into.Rows, m.into.Cols, m.rows, m.cols)
			}
		}
	}
	return cfg, w, nil
}

func loadTalker(f *tensors.Model, c *Config) (tw *talkerWeights, tcfg, pcfg *qwen.Config, err error) {
	tw = &talkerWeights{}
	if tcfg, tw.talker, err = stack(f, "talker.model", c.Talker.stackConfig); err != nil {
		return nil, nil, nil, err
	}
	if pcfg, tw.predictor, err = stack(f, "talker.code_predictor.model", c.Talker.Predictor); err != nil {
		return nil, nil, nil, err
	}
	for _, m := range []struct {
		into *nn.Matrix
		name string
		bias bool
	}{
		{&tw.textEmbed, "talker.model.text_embedding", false},
		{&tw.textFC1, "talker.text_projection.linear_fc1", true},
		{&tw.textFC2, "talker.text_projection.linear_fc2", true},
		{&tw.codecEmbed, "talker.model.codec_embedding", false},
		{&tw.codecHead, "talker.codec_head", false},
		{&tw.cpProj, "talker.code_predictor.small_to_mtp_projection", true},
	} {
		if *m.into, err = linear(f, m.name, m.bias); err != nil {
			return nil, nil, nil, err
		}
	}
	for i := 0; i < Groups-1; i++ {
		if tw.cpEmbed[i], err = matrix(f, fmt.Sprintf("talker.code_predictor.model.codec_embedding.%d.weight", i)); err != nil {
			return nil, nil, nil, err
		}
		if tw.cpHead[i], err = matrix(f, fmt.Sprintf("talker.code_predictor.lm_head.%d.weight", i)); err != nil {
			return nil, nil, nil, err
		}
	}
	return tw, tcfg, pcfg, nil
}

// toQ8_0 converts a stack's block matrices for the card, which reads no
// bfloat16. The mapping keeps the originals.
func toQ8_0(w *qwen.Weights) {
	for i := range w.Blocks {
		b := &w.Blocks[i]
		for _, m := range []*nn.Matrix{&b.Q, &b.K, &b.V, &b.O, &b.Gate, &b.Up, &b.Down} {
			if m.Quant != nn.BF16 {
				continue
			}
			m.Data = nn.QuantizeQ8_0BF16(m.Data, m.Rows, m.Cols)
			m.Quant = nn.Q8_0
		}
	}
}

// product computes y = m·x (+ bias) for one vector.
func product(m nn.Matrix, x, y []float32) {
	b := nn.NewBatch(m.Cols, 1)
	copy(b.F[0], x)
	if m.Quant != nn.BF16 && m.Quant != nn.F32 {
		b.Quantize()
	}
	m.MatVec(b, y)
}
