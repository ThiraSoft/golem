package qwen3tts

// The codec's decoder: sixteen codes a frame to 1920 samples, in streaming.
//
// Every layer of it is causal — convolutions padded on the left only,
// transposed convolutions whose overhang is cut on the right, attention that
// looks back over a window of 72 frames — so a frame decoded as it arrives
// gives the samples the whole utterance decoded at once would give, to the
// rounding of the sums. That is what lets the voice start before the text is
// drawn: nothing here waits for a frame that is not there yet.
//
// Signals are channel-major, x[c*T+t], which is nn's convolutions' layout;
// the transformer reads them time-major and transposes on the way in and out.

import (
	"fmt"
	"math"

	"github.com/ThiraSoft/golem/nn"
	"github.com/ThiraSoft/golem/tensors"
)

const (
	decLatent    = 1024
	decCodebook  = 512 // the quantizer's output
	decVQ        = 256 // a codebook's own width
	decHidden    = 512
	decHeads     = 16
	decHeadDim   = 64
	decFFN       = 1024
	decLayers    = 8
	decWindow    = 72
	decRopeTheta = 10000
	decEps       = 1e-5
	decDim       = 1536
)

var decRates = [4]int{8, 5, 4, 3}

type snake struct{ alpha, invBeta []float32 } // exp(alpha), 1/(exp(beta)+1e-9)

func (s snake) apply(x []float32, steps int) {
	for c := range s.alpha {
		a, b := s.alpha[c], s.invBeta[c]
		row := x[c*steps : (c+1)*steps]
		for i, v := range row {
			sn := float32(math.Sin(float64(v * a)))
			row[i] = v + b*sn*sn
		}
	}
}

type resUnit struct {
	act1, act2   snake
	conv1, conv2 nn.Conv1d
}

type decBlock struct {
	act  snake
	up   nn.ConvTranspose1d
	res  [3]resUnit
	in   int
	out  int
	rate int
}

type convNeXt struct {
	dw         []float32 // [dim][7]
	dwBias     []float32
	norm, bias []float32
	pw1, pw2   nn.Matrix
	gamma      []float32
}

type decLayer struct {
	attnNorm, ffnNorm []float32
	q, k, v, o        nn.Matrix
	gate, up, down    nn.Matrix
	attnScale, ffnSc  []float32
}

// Decoder holds the decoder's weights, in float32 as the file ships them.
type Decoder struct {
	codebooks [Groups][]float32 // [2048][256], already divided by the usage
	projFirst []float32         // [512][256]
	projRest  []float32
	preConv   nn.Conv1d
	inProj    nn.Matrix
	layers    [decLayers]decLayer
	norm      []float32
	outProj   nn.Matrix
	upsample  [2]struct {
		up nn.ConvTranspose1d
		// upRows is the same transposed convolution as a matrix: its kernel
		// is its stride, so no two inputs reach the same output and a step
		// is one product, rows o·2 + k of the 1024 inputs. nn's streaming
		// form spent a third of the decoder's time on what is this.
		upRows nn.Matrix
		cn     convNeXt
	}
	inConv  nn.Conv1d
	blocks  [4]decBlock
	outAct  snake
	outConv nn.Conv1d
	rope    []float64 // inverse frequencies

	card *cardDecoder // the stack after the upsampler, when on a card
}

// UseVulkan puts the decoder's heavy end on a card.
func (d *Decoder) UseVulkan() error {
	if d.card != nil {
		return nil
	}
	c, err := newCardDecoder(d)
	if err != nil {
		return err
	}
	d.card = c
	return nil
}

// Close releases the card, if the decoder is on one.
func (d *Decoder) Close() {
	if d.card != nil {
		d.card.Close()
		d.card = nil
	}
}

func f32(m *tensors.Model, name string) ([]float32, error) {
	t, err := m.Get(name)
	if err != nil {
		return nil, err
	}
	return t.F32()
}

func conv(m *tensors.Model, name string, in, out, k, dil int) (nn.Conv1d, error) {
	w, err := f32(m, name+".weight")
	if err != nil {
		return nn.Conv1d{}, err
	}
	if len(w) != in*out*k {
		return nn.Conv1d{}, fmt.Errorf("qwen3tts: %s holds %d weights, want %dx%dx%d", name, len(w), out, in, k)
	}
	c := nn.Conv1d{Weights: w, Inputs: in, Outputs: out, Kernel: k, Stride: 1, Dilation: dil}
	if _, err := m.Get(name + ".bias"); err == nil {
		c.Bias, _ = f32(m, name+".bias")
	}
	return c, nil
}

func convT(m *tensors.Model, name string, in, out, k, stride int) (nn.ConvTranspose1d, error) {
	w, err := f32(m, name+".weight")
	if err != nil {
		return nn.ConvTranspose1d{}, err
	}
	if len(w) != in*out*k {
		return nn.ConvTranspose1d{}, fmt.Errorf("qwen3tts: %s holds %d weights, want %dx%dx%d", name, len(w), in, out, k)
	}
	c := nn.ConvTranspose1d{Weights: w, Inputs: in, Outputs: out, Kernel: k, Stride: stride, Groups: 1}
	c.Bias, err = f32(m, name+".bias")
	return c, err
}

func loadSnake(m *tensors.Model, name string) (snake, error) {
	a, err := f32(m, name+".alpha")
	if err != nil {
		return snake{}, err
	}
	b, err := f32(m, name+".beta")
	if err != nil {
		return snake{}, err
	}
	s := snake{alpha: make([]float32, len(a)), invBeta: make([]float32, len(b))}
	for i := range a {
		s.alpha[i] = float32(math.Exp(float64(a[i])))
		s.invBeta[i] = float32(1 / (math.Exp(float64(b[i])) + 1e-9))
	}
	return s, nil
}

func f32Matrix(m *tensors.Model, name string, bias bool) (nn.Matrix, error) {
	mat, err := matrix(m, name+".weight")
	if err != nil || !bias {
		return mat, err
	}
	mat.Bias, err = f32(m, name+".bias")
	return mat, err
}

// LoadDecoder reads the decoder out of speech_tokenizer/model.safetensors.
func LoadDecoder(m *tensors.Model) (*Decoder, error) {
	d := &Decoder{}
	var err error
	for g := 0; g < Groups; g++ {
		prefix := "decoder.quantizer.rvq_first.vq.layers.0._codebook."
		if g > 0 {
			prefix = fmt.Sprintf("decoder.quantizer.rvq_rest.vq.layers.%d._codebook.", g-1)
		}
		sum, err := f32(m, prefix+"embedding_sum")
		if err != nil {
			return nil, err
		}
		usage, err := f32(m, prefix+"cluster_usage")
		if err != nil {
			return nil, err
		}
		for i := range usage {
			u := max(usage[i], 1e-5)
			for j := 0; j < decVQ; j++ {
				sum[i*decVQ+j] /= u
			}
		}
		d.codebooks[g] = sum
	}
	if d.projFirst, err = f32(m, "decoder.quantizer.rvq_first.output_proj.weight"); err != nil {
		return nil, err
	}
	if d.projRest, err = f32(m, "decoder.quantizer.rvq_rest.output_proj.weight"); err != nil {
		return nil, err
	}
	if d.preConv, err = conv(m, "decoder.pre_conv.conv", decCodebook, decLatent, 3, 1); err != nil {
		return nil, err
	}
	p := "decoder.pre_transformer."
	if d.inProj, err = f32Matrix(m, p+"input_proj", true); err != nil {
		return nil, err
	}
	if d.outProj, err = f32Matrix(m, p+"output_proj", true); err != nil {
		return nil, err
	}
	if d.norm, err = f32(m, p+"norm.weight"); err != nil {
		return nil, err
	}
	for i := range d.layers {
		l, lp := &d.layers[i], fmt.Sprintf("%slayers.%d.", p, i)
		for _, v := range []struct {
			into *[]float32
			name string
		}{{&l.attnNorm, "input_layernorm.weight"}, {&l.ffnNorm, "post_attention_layernorm.weight"},
			{&l.attnScale, "self_attn_layer_scale.scale"}, {&l.ffnSc, "mlp_layer_scale.scale"}} {
			if *v.into, err = f32(m, lp+v.name); err != nil {
				return nil, err
			}
		}
		for _, v := range []struct {
			into *nn.Matrix
			name string
		}{{&l.q, "self_attn.q_proj"}, {&l.k, "self_attn.k_proj"}, {&l.v, "self_attn.v_proj"}, {&l.o, "self_attn.o_proj"},
			{&l.gate, "mlp.gate_proj"}, {&l.up, "mlp.up_proj"}, {&l.down, "mlp.down_proj"}} {
			if *v.into, err = f32Matrix(m, lp+v.name, false); err != nil {
				return nil, err
			}
		}
	}
	for i := range d.upsample {
		u, up := &d.upsample[i], fmt.Sprintf("decoder.upsample.%d.", i)
		if u.up, err = convT(m, up+"0.conv", decLatent, decLatent, 2, 2); err != nil {
			return nil, err
		}
		rows := make([]float32, 2*decLatent*decLatent)
		for i := 0; i < decLatent; i++ {
			for o := 0; o < decLatent; o++ {
				for k := 0; k < 2; k++ {
					rows[(o*2+k)*decLatent+i] = u.up.Weights[(i*decLatent+o)*2+k]
				}
			}
		}
		bias := make([]float32, 2*decLatent)
		for o := 0; o < decLatent; o++ {
			bias[2*o], bias[2*o+1] = u.up.Bias[o], u.up.Bias[o]
		}
		u.upRows = nn.Matrix{Data: f32Bytes(rows), Quant: nn.F32, Rows: 2 * decLatent, Cols: decLatent, Bias: bias}
		cn := &u.cn
		if cn.dw, err = f32(m, up+"1.dwconv.conv.weight"); err != nil {
			return nil, err
		}
		if cn.dwBias, err = f32(m, up+"1.dwconv.conv.bias"); err != nil {
			return nil, err
		}
		if cn.norm, err = f32(m, up+"1.norm.weight"); err != nil {
			return nil, err
		}
		if cn.bias, err = f32(m, up+"1.norm.bias"); err != nil {
			return nil, err
		}
		if cn.gamma, err = f32(m, up+"1.gamma"); err != nil {
			return nil, err
		}
		if cn.pw1, err = f32Matrix(m, up+"1.pwconv1", true); err != nil {
			return nil, err
		}
		if cn.pw2, err = f32Matrix(m, up+"1.pwconv2", true); err != nil {
			return nil, err
		}
	}
	if d.inConv, err = conv(m, "decoder.decoder.0.conv", decLatent, decDim, 7, 1); err != nil {
		return nil, err
	}
	for i := range d.blocks {
		b, bp := &d.blocks[i], fmt.Sprintf("decoder.decoder.%d.block.", i+1)
		b.in, b.out, b.rate = decDim>>i, decDim>>(i+1), decRates[i]
		if b.act, err = loadSnake(m, bp+"0"); err != nil {
			return nil, err
		}
		if b.up, err = convT(m, bp+"1.conv", b.in, b.out, 2*b.rate, b.rate); err != nil {
			return nil, err
		}
		for r, dil := range []int{1, 3, 9} {
			ru, rp := &b.res[r], fmt.Sprintf("%s%d.", bp, r+2)
			if ru.act1, err = loadSnake(m, rp+"act1"); err != nil {
				return nil, err
			}
			if ru.act2, err = loadSnake(m, rp+"act2"); err != nil {
				return nil, err
			}
			if ru.conv1, err = conv(m, rp+"conv1.conv", b.out, b.out, 7, dil); err != nil {
				return nil, err
			}
			if ru.conv2, err = conv(m, rp+"conv2.conv", b.out, b.out, 1, 1); err != nil {
				return nil, err
			}
		}
	}
	if d.outAct, err = loadSnake(m, "decoder.decoder.5"); err != nil {
		return nil, err
	}
	if d.outConv, err = conv(m, "decoder.decoder.6.conv", decDim>>4, 1, 7, 1); err != nil {
		return nil, err
	}
	d.rope = make([]float64, decHeadDim/2)
	for i := range d.rope {
		d.rope[i] = 1 / math.Pow(decRopeTheta, float64(2*i)/decHeadDim)
	}
	return d, nil
}

// Stream is one utterance's state: every convolution's context and the
// attention's last frames.
type Stream struct {
	d      *Decoder
	pos    int
	pre    *nn.ConvState
	keys   [decLayers][][]float32 // the last decWindow frames' keys, by position
	values [decLayers][][]float32
	ups    [2]struct {
		dw [][]float32 // the last six inputs of the depthwise convolution
	}
	in     *nn.ConvState
	blocks [4]struct {
		up  *nn.ConvTState
		res [3][2]*nn.ConvState
	}
	out *nn.ConvState

	// Trace keeps every stage's output, channel-major, for the tests.
	Trace map[string][]float32

	// card, when set, decodes from the latent on; context is the latent's
	// last receptiveSteps steps, time-major.
	card    *cardDecoder
	context []float32
}

// cardBack is back on the card: the new steps behind the context, the new
// samples kept.
func (s *Stream) cardBack(x []float32, steps int) ([]float32, error) {
	ctx := len(s.context) / decLatent
	latent := make([]float32, 0, (ctx+steps)*decLatent)
	latent = append(latent, s.context...)
	for t := 0; t < steps; t++ {
		for c := 0; c < decLatent; c++ {
			latent = append(latent, x[c*steps+t])
		}
	}
	total := ctx + steps
	var out []float32
	for from := 0; from < steps; {
		// A call holds at most maxCardSteps, context included.
		n := min(steps-from, maxCardSteps-receptiveSteps)
		lo := max(0, ctx+from-receptiveSteps)
		hi := ctx + from + n
		wav, err := s.card.run(latent[lo*decLatent:hi*decLatent], hi-lo)
		if err != nil {
			return nil, fmt.Errorf("qwen3tts: the card decoder: %w", err)
		}
		keep := wav[len(wav)-n*SamplesPerFrame/4:]
		for _, v := range keep {
			out = append(out, max(-1, min(1, v)))
		}
		from += n
	}
	keep := min(total, receptiveSteps)
	s.context = append(s.context[:0], latent[(total-keep)*decLatent:]...)
	return out, nil
}

// NewStream starts an utterance.
func (d *Decoder) NewStream() *Stream {
	s := &Stream{d: d, card: d.card, pre: d.preConv.NewState(), in: d.inConv.NewState(), out: d.outConv.NewState()}
	for i := range s.ups {
		s.ups[i].dw = make([][]float32, decLatent)
		for c := range s.ups[i].dw {
			s.ups[i].dw[c] = make([]float32, 6)
		}
	}
	for i := range s.blocks {
		s.blocks[i].up = d.blocks[i].up.NewState()
		for r := range s.blocks[i].res {
			s.blocks[i].res[r][0] = d.blocks[i].res[r].conv1.NewState()
			s.blocks[i].res[r][1] = d.blocks[i].res[r].conv2.NewState()
		}
	}
	return s
}

func (s *Stream) trace(name string, x []float32) {
	if s.Trace != nil {
		s.Trace[name] = append(s.Trace[name], x...)
	}
}

// Push decodes frames and returns their samples, 1920 a frame. Only the
// card can fail: a device lost or out of memory.
func (s *Stream) Push(frames [][Groups]int32) ([]float32, error) {
	if len(frames) == 0 {
		return nil, nil
	}
	x, steps := s.front(frames)
	if s.card != nil {
		return s.cardBack(x, steps)
	}
	return s.back(x, steps), nil
}

// front is everything up to the latent the heavy end reads: the codes, the
// first convolution, the transformer and the two upsamplers, on the
// processor. It returns the latent channel-major and its length.
func (s *Stream) front(frames [][Groups]int32) ([]float32, int) {
	d := s.d
	n := len(frames)
	// The codes, as the quantizer's two halves sum them, channel-major.
	first := make([]float32, decVQ*n)
	rest := make([]float32, decVQ*n)
	for t, f := range frames {
		for g := 0; g < Groups; g++ {
			row := d.codebooks[g][int(f[g])*decVQ : (int(f[g])+1)*decVQ]
			dst := rest
			if g == 0 {
				dst = first
			}
			for j, v := range row {
				dst[j*n+t] += v
			}
		}
	}
	x := make([]float32, decCodebook*n)
	for c := 0; c < decCodebook; c++ {
		for t := 0; t < n; t++ {
			var a float32
			for j := 0; j < decVQ; j++ {
				a += d.projFirst[c*decVQ+j]*first[j*n+t] + d.projRest[c*decVQ+j]*rest[j*n+t]
			}
			x[c*n+t] = a
		}
	}
	s.traceT("quantized", x, decCodebook, n)
	y, steps := d.preConv.Apply(x, n, s.pre)
	x = append([]float32(nil), y...)
	s.traceT("preconv", x, decLatent, steps)
	x = s.transformer(x, n)
	s.traceT("transformer", x, decLatent, n)

	steps = n
	for i := range d.upsample {
		x, steps = d.upsampleStep(i, x, steps)
		x = s.convNeXt(i, x, steps)
		s.traceT(fmt.Sprintf("upsample%d", i), x, decLatent, steps)
	}
	return x, steps
}

// back is the stack after the upsampler on the processor.
func (s *Stream) back(x []float32, steps int) []float32 {
	d := s.d
	y, steps := d.inConv.Apply(x, steps, s.in)
	x = append([]float32(nil), y...)
	s.traceT("block0", x, decDim, steps)
	for i := range d.blocks {
		b := &d.blocks[i]
		b.act.apply(x, steps)
		y, steps = b.up.Apply(x, steps, s.blocks[i].up)
		x = append([]float32(nil), y...)
		for r := range b.res {
			ru := &b.res[r]
			v := append([]float32(nil), x...)
			ru.act1.apply(v, steps)
			y, _ = ru.conv1.Apply(v, steps, s.blocks[i].res[r][0])
			v = append(v[:0], y...)
			ru.act2.apply(v, steps)
			y, _ = ru.conv2.Apply(v, steps, s.blocks[i].res[r][1])
			for j := range x {
				x[j] += y[j]
			}
		}
		s.traceT(fmt.Sprintf("block%d", i+1), x, b.out, steps)
	}
	d.outAct.apply(x, steps)
	s.traceT("block5", x, decDim>>4, steps)
	y, steps = d.outConv.Apply(x, steps, s.out)
	out := make([]float32, steps)
	for i, v := range y[:steps] {
		out[i] = max(-1, min(1, v))
	}
	return out
}

// traceT records x, channel-major, time-major: the fixtures are [t][c].
func (s *Stream) traceT(name string, x []float32, channels, steps int) {
	if s.Trace == nil {
		return
	}
	for t := 0; t < steps; t++ {
		for c := 0; c < channels; c++ {
			s.Trace[name] = append(s.Trace[name], x[c*steps+t])
		}
	}
}

// upsampleStep doubles the rate of x, channel-major, through upsample i's
// transposed convolution.
func (d *Decoder) upsampleStep(i int, x []float32, steps int) ([]float32, int) {
	in := nn.NewBatch(decLatent, steps)
	for t := 0; t < steps; t++ {
		for c := 0; c < decLatent; c++ {
			in.F[t][c] = x[c*steps+t]
		}
	}
	y := rowsOf(steps, 2*decLatent)
	d.upsample[i].upRows.MatVecBatch(in, y)
	out := make([]float32, decLatent*2*steps)
	for t := 0; t < steps; t++ {
		for o := 0; o < decLatent; o++ {
			out[o*2*steps+2*t] = y[t][2*o]
			out[o*2*steps+2*t+1] = y[t][2*o+1]
		}
	}
	return out, 2 * steps
}

// convNeXt is the upsampler's block, in place on x.
func (s *Stream) convNeXt(i int, x []float32, steps int) []float32 {
	cn := &s.d.upsample[i].cn
	hist := s.ups[i].dw
	// The causal depthwise convolution, kernel seven.
	h := make([]float32, decLatent*steps)
	for c := 0; c < decLatent; c++ {
		w := cn.dw[c*7 : c*7+7]
		buf := append(append([]float32(nil), hist[c]...), x[c*steps:(c+1)*steps]...)
		for t := 0; t < steps; t++ {
			a := cn.dwBias[c]
			for k := 0; k < 7; k++ {
				a += w[k] * buf[t+k]
			}
			h[c*steps+t] = a
		}
		copy(hist[c], buf[len(buf)-6:])
	}
	// Norm and the two pointwise layers, a time step at a time.
	in := nn.NewBatch(decLatent, steps)
	for t := 0; t < steps; t++ {
		col := in.F[t]
		for c := 0; c < decLatent; c++ {
			col[c] = h[c*steps+t]
		}
		layerNorm(col, cn.norm, cn.bias, 1e-6)
	}
	mid := rowsOf(steps, 4*decLatent)
	cn.pw1.MatVecBatch(in, mid)
	hb := nn.NewBatch(4*decLatent, steps)
	for t := range mid {
		copy(hb.F[t], mid[t])
		nn.GELUErf(hb.F[t])
	}
	out := rowsOf(steps, decLatent)
	cn.pw2.MatVecBatch(hb, out)
	for t := 0; t < steps; t++ {
		for c := 0; c < decLatent; c++ {
			x[c*steps+t] += cn.gamma[c] * out[t][c]
		}
	}
	return x
}

func layerNorm(x, gain, bias []float32, eps float64) {
	var mean, v float64
	for _, a := range x {
		mean += float64(a)
	}
	mean /= float64(len(x))
	for _, a := range x {
		d := float64(a) - mean
		v += d * d
	}
	inv := 1 / math.Sqrt(v/float64(len(x))+eps)
	for i, a := range x {
		x[i] = float32((float64(a)-mean)*inv)*gain[i] + bias[i]
	}
}

func rmsNorm(x, gain []float32, eps float64) {
	var ss float64
	for _, a := range x {
		ss += float64(a) * float64(a)
	}
	inv := float32(1 / math.Sqrt(ss/float64(len(x))+eps))
	for i := range x {
		x[i] = gain[i] * (x[i] * inv)
	}
}

// transformer runs the eight layers over n new frames, channel-major in and
// out, keeping each layer's keys and values for the window.
func (s *Stream) transformer(x []float32, n int) []float32 {
	d := s.d
	in := nn.NewBatch(decLatent, n)
	for t := 0; t < n; t++ {
		for c := 0; c < decLatent; c++ {
			in.F[t][c] = x[c*n+t]
		}
	}
	h := rowsOf(n, decHidden)
	d.inProj.MatVecBatch(in, h)

	qd := decHeads * decHeadDim
	normed := nn.NewBatch(decHidden, n)
	q, k, v := rowsOf(n, qd), rowsOf(n, qd), rowsOf(n, qd)
	attn := nn.NewBatch(qd, n)
	o := rowsOf(n, decHidden)
	gate, up := rowsOf(n, decFFN), rowsOf(n, decFFN)
	act := nn.NewBatch(decFFN, n)
	for li := range d.layers {
		l := &d.layers[li]
		for t := 0; t < n; t++ {
			copy(normed.F[t], h[t])
			rmsNorm(normed.F[t], l.attnNorm, decEps)
		}
		l.q.MatVecBatch(normed, q)
		l.k.MatVecBatch(normed, k)
		l.v.MatVecBatch(normed, v)
		for t := 0; t < n; t++ {
			pos := s.pos + t
			for hd := 0; hd < decHeads; hd++ {
				s.rotate(q[t][hd*decHeadDim:(hd+1)*decHeadDim], pos)
				s.rotate(k[t][hd*decHeadDim:(hd+1)*decHeadDim], pos)
			}
			s.keys[li] = append(s.keys[li], append([]float32(nil), k[t]...))
			s.values[li] = append(s.values[li], append([]float32(nil), v[t]...))
			// The window: this frame and the 71 before it.
			first := max(0, len(s.keys[li])-decWindow)
			keys, values := s.keys[li][first:], s.values[li][first:]
			scores := make([]float32, len(keys))
			out := attn.F[t]
			clear(out)
			for hd := 0; hd < decHeads; hd++ {
				qh := q[t][hd*decHeadDim : (hd+1)*decHeadDim]
				for j, key := range keys {
					scores[j] = nn.DotF32(qh, key[hd*decHeadDim:(hd+1)*decHeadDim]) / 8 // 1/sqrt(64)
				}
				nn.SoftmaxF32(scores)
				oh := out[hd*decHeadDim : (hd+1)*decHeadDim]
				for j, val := range values {
					w := scores[j]
					for e, a := range val[hd*decHeadDim : (hd+1)*decHeadDim] {
						oh[e] += w * a
					}
				}
			}
		}
		l.o.MatVecBatch(attn, o)
		for t := 0; t < n; t++ {
			for c := range h[t] {
				h[t][c] += l.attnScale[c] * o[t][c]
			}
			copy(normed.F[t], h[t])
			rmsNorm(normed.F[t], l.ffnNorm, decEps)
		}
		l.gate.MatVecBatch(normed, gate)
		l.up.MatVecBatch(normed, up)
		for t := 0; t < n; t++ {
			for c := range gate[t] {
				g := gate[t][c]
				act.F[t][c] = g / (1 + float32(math.Exp(float64(-g)))) * up[t][c]
			}
		}
		l.down.MatVecBatch(act, o)
		for t := 0; t < n; t++ {
			for c := range h[t] {
				h[t][c] += l.ffnSc[c] * o[t][c]
			}
		}
		// Only the window is ever read again.
		if extra := len(s.keys[li]) - decWindow; extra > 4*decWindow {
			s.keys[li] = append([][]float32(nil), s.keys[li][extra:]...)
			s.values[li] = append([][]float32(nil), s.values[li][extra:]...)
		}
	}
	s.pos += n
	fin := nn.NewBatch(decHidden, n)
	for t := 0; t < n; t++ {
		copy(fin.F[t], h[t])
		rmsNorm(fin.F[t], d.norm, decEps)
	}
	outRows := rowsOf(n, decLatent)
	d.outProj.MatVecBatch(fin, outRows)
	res := make([]float32, decLatent*n)
	for t := 0; t < n; t++ {
		for c := 0; c < decLatent; c++ {
			res[c*n+t] = outRows[t][c]
		}
	}
	return res
}

// rotate is the rotation of rotate_half: element i turns with element i+32.
func (s *Stream) rotate(x []float32, pos int) {
	half := decHeadDim / 2
	for i := 0; i < half; i++ {
		a := float64(pos) * s.d.rope[i]
		c, sn := float32(math.Cos(a)), float32(math.Sin(a))
		x0, x1 := x[i], x[i+half]
		x[i] = x0*c - x1*sn
		x[i+half] = x1*c + x0*sn
	}
}
