package qwen3tts

// The speaker encoder: an ECAPA-TDNN that reads a log-mel spectrogram of the
// reference and returns the 2048 numbers the talker reads among its tags.
// It runs once per voice, on the processor.

import (
	"fmt"
	"math"

	"github.com/ThiraSoft/golem/audio/mel"
	"github.com/ThiraSoft/golem/nn"
	"github.com/ThiraSoft/golem/tensors"
)

// The reference's mel_spectrogram: 1024-point frames every 256 samples, a
// periodic Hann window, 128 Slaney mel bands up to 12 kHz, the natural log
// floored at 1e-5.
const (
	melFFT  = 1024
	melHop  = 256
	melBins = 128
	melFMax = 12000
)

// slaneyMel is librosa.filters.mel with htk=False and norm="slaney".
func slaneyMel() []float32 {
	toMel := func(f float64) float64 {
		const sp, minLog = 200.0 / 3, 1000.0
		if f < minLog {
			return f / sp
		}
		return minLog/sp + math.Log(f/minLog)/(math.Log(6.4)/27)
	}
	toHz := func(m float64) float64 {
		const sp, minLog = 200.0 / 3, 1000.0
		if m < minLog/sp {
			return m * sp
		}
		return minLog * math.Exp(math.Log(6.4)/27*(m-minLog/sp))
	}
	nb := melFFT/2 + 1
	freqs := make([]float64, nb)
	for k := range freqs {
		freqs[k] = float64(k) * SampleRate / 2 / float64(nb-1)
	}
	lo, hi := toMel(0), toMel(melFMax)
	pts := make([]float64, melBins+2)
	for i := range pts {
		pts[i] = toHz(lo + (hi-lo)*float64(i)/float64(melBins+1))
	}
	out := make([]float32, melBins*nb)
	for m := 0; m < melBins; m++ {
		norm := 2 / (pts[m+2] - pts[m])
		for k, f := range freqs {
			lower := (f - pts[m]) / (pts[m+1] - pts[m])
			upper := (pts[m+2] - f) / (pts[m+2] - pts[m+1])
			out[m*nb+k] = float32(math.Max(0, math.Min(lower, upper)) * norm)
		}
	}
	return out
}

// Mel returns the log-mel spectrogram, [frame][128].
func Mel(samples []float32) [][]float32 {
	pad := (melFFT - melHop) / 2
	n := len(samples)
	x := make([]float32, n+2*pad)
	for i := range x {
		j := i - pad
		// Reflect, without repeating the edge.
		if j < 0 {
			j = -j
		}
		if j >= n {
			j = 2*(n-1) - j
		}
		x[i] = samples[j]
	}
	frames := (len(x)-melFFT)/melHop + 1
	window := make([]float32, melFFT)
	for i := range window {
		window[i] = float32(0.5 - 0.5*math.Cos(2*math.Pi*float64(i)/melFFT))
	}
	bank := slaneyMel()
	nb := melFFT/2 + 1
	out := make([][]float32, frames)
	nn.InParallel(frames, frames*melFFT*10, func(first, last int) {
		fft := mel.NewFFT(melFFT)
		buf := make([]float32, melFFT)
		spec := make([]complex64, nb)
		mag := make([]float64, nb)
		for f := first; f < last; f++ {
			for i := range buf {
				buf[i] = x[f*melHop+i] * window[i]
			}
			fft.Real(buf, spec)
			for k, c := range spec {
				re, im := float64(real(c)), float64(imag(c))
				mag[k] = math.Sqrt(re*re + im*im + 1e-9)
			}
			row := make([]float32, melBins)
			for m := range row {
				var s float64
				for k, w := range bank[m*nb : (m+1)*nb] {
					s += float64(w) * mag[k]
				}
				row[m] = float32(math.Log(math.Max(s, 1e-5)))
			}
			out[f] = row
		}
	})
	return out
}

// tdnn is a convolution padded "same" by reflection, then a ReLU (unless
// plain), applied over a time-major signal [t][in].
type tdnn struct {
	w        nn.Matrix // [out][in·K]
	k, dil   int
	in, out  int
	relu     bool
	operands *nn.Batch
}

func loadTDNN(f *tensors.Model, name string, relu bool, dil int) (*tdnn, error) {
	t, err := f.Get(name + ".weight")
	if err != nil {
		return nil, err
	}
	w, err := t.F32()
	if err != nil {
		return nil, err
	}
	b, err := f.Get(name + ".bias")
	if err != nil {
		return nil, err
	}
	bias, err := b.F32()
	if err != nil {
		return nil, err
	}
	out, in, k := t.Shape[0], t.Shape[1], t.Shape[2]
	m := nn.Matrix{Data: f32Bytes(w), Quant: nn.F32, Rows: out, Cols: in * k, Bias: bias}
	return &tdnn{w: m, k: k, dil: dil, in: in, out: out, relu: relu}, nil
}

func (c *tdnn) apply(x [][]float32) [][]float32 {
	T := len(x)
	cols := c.in * c.k
	width := (cols + nn.QuantBlock - 1) / nn.QuantBlock * nn.QuantBlock
	b := nn.NewBatch(width, T)
	pad := c.dil * (c.k - 1) / 2
	for t := 0; t < T; t++ {
		row := b.F[t]
		for k := 0; k < c.k; k++ {
			j := t + k*c.dil - pad
			if j < 0 {
				j = -j
			}
			if j >= T {
				j = 2*(T-1) - j
			}
			for i := 0; i < c.in; i++ {
				row[i*c.k+k] = x[j][i]
			}
		}
	}
	m := c.w
	if width != cols {
		panic(fmt.Sprintf("qwen3tts: a speaker convolution of %d inputs", cols))
	}
	y := rowsOf(T, c.out)
	m.MatVecBatch(b, y)
	if c.relu {
		for _, r := range y {
			for i, v := range r {
				r[i] = max(v, 0)
			}
		}
	}
	return y
}

type seRes2Net struct {
	tdnn1, tdnn2 *tdnn
	res          [7]*tdnn
	se1, se2     *tdnn
}

// Speaker is the ECAPA-TDNN.
type Speaker struct {
	first   *tdnn
	blocks  [3]seRes2Net
	mfa     *tdnn
	aspTDNN *tdnn
	aspConv *tdnn
	fc      *tdnn
}

func LoadSpeaker(f *tensors.Model) (*Speaker, error) {
	s := &Speaker{}
	var err error
	p := "speaker_encoder."
	if s.first, err = loadTDNN(f, p+"blocks.0.conv", true, 1); err != nil {
		return nil, err
	}
	for i := range s.blocks {
		b, bp := &s.blocks[i], fmt.Sprintf("%sblocks.%d.", p, i+1)
		if b.tdnn1, err = loadTDNN(f, bp+"tdnn1.conv", true, 1); err != nil {
			return nil, err
		}
		if b.tdnn2, err = loadTDNN(f, bp+"tdnn2.conv", true, 1); err != nil {
			return nil, err
		}
		for r := range b.res {
			if b.res[r], err = loadTDNN(f, fmt.Sprintf("%sres2net_block.blocks.%d.conv", bp, r), true, i+2); err != nil {
				return nil, err
			}
		}
		if b.se1, err = loadTDNN(f, bp+"se_block.conv1", true, 1); err != nil {
			return nil, err
		}
		if b.se2, err = loadTDNN(f, bp+"se_block.conv2", false, 1); err != nil {
			return nil, err
		}
	}
	if s.mfa, err = loadTDNN(f, p+"mfa.conv", true, 1); err != nil {
		return nil, err
	}
	if s.aspTDNN, err = loadTDNN(f, p+"asp.tdnn.conv", true, 1); err != nil {
		return nil, err
	}
	if s.aspConv, err = loadTDNN(f, p+"asp.conv", false, 1); err != nil {
		return nil, err
	}
	if s.fc, err = loadTDNN(f, p+"fc", false, 1); err != nil {
		return nil, err
	}
	return s, nil
}

func (b *seRes2Net) apply(x [][]float32) [][]float32 {
	h := b.tdnn1.apply(x)
	T := len(h)
	const scale, part = 8, 64
	chunk := func(i int) [][]float32 {
		c := make([][]float32, T)
		for t := range c {
			c[t] = h[t][i*part : (i+1)*part]
		}
		return c
	}
	out := rowsOf(T, scale*part)
	var prev [][]float32
	for i := 0; i < scale; i++ {
		in := chunk(i)
		var o [][]float32
		switch i {
		case 0:
			o = in
		case 1:
			o = b.res[0].apply(in)
		default:
			sum := rowsOf(T, part)
			for t := range sum {
				for j := range sum[t] {
					sum[t][j] = in[t][j] + prev[t][j]
				}
			}
			o = b.res[i-1].apply(sum)
		}
		for t := range out {
			copy(out[t][i*part:], o[t])
		}
		prev = o
	}
	h = b.tdnn2.apply(out)
	// Squeeze and excitation: the mean over time scales each channel.
	mean := make([]float32, len(h[0]))
	for _, r := range h {
		for i, v := range r {
			mean[i] += v
		}
	}
	for i := range mean {
		mean[i] /= float32(T)
	}
	g := b.se2.apply(b.se1.apply([][]float32{mean}))[0]
	for i := range g {
		g[i] = float32(1 / (1 + math.Exp(-float64(g[i]))))
	}
	for t, r := range h {
		for i := range r {
			r[i] = r[i]*g[i] + x[t][i]
		}
	}
	return h
}

// stats is the weighted mean and standard deviation over time, per channel.
func stats(x [][]float32, w func(t, c int) float64) (mean, std []float64) {
	C := len(x[0])
	mean, std = make([]float64, C), make([]float64, C)
	for t, r := range x {
		for c, v := range r {
			mean[c] += w(t, c) * float64(v)
		}
	}
	for t, r := range x {
		for c, v := range r {
			d := float64(v) - mean[c]
			std[c] += w(t, c) * d * d
		}
	}
	for c := range std {
		std[c] = math.Sqrt(math.Max(std[c], 1e-12))
	}
	return
}

// Embed returns the speaker vector of a log-mel spectrogram, [frame][128].
func (s *Speaker) Embed(mels [][]float32) []float32 {
	h := s.first.apply(mels)
	var outs [][][]float32
	for i := range s.blocks {
		h = s.blocks[i].apply(h)
		outs = append(outs, h)
	}
	T := len(h)
	cat := rowsOf(T, 3*len(h[0]))
	for t := range cat {
		for i, o := range outs {
			copy(cat[t][i*len(o[t]):], o[t])
		}
	}
	x := s.mfa.apply(cat)
	C := len(x[0])
	inv := 1 / float64(T)
	mean, std := stats(x, func(int, int) float64 { return inv })
	att := rowsOf(T, 3*C)
	for t := range att {
		copy(att[t], x[t])
		for c := 0; c < C; c++ {
			att[t][C+c] = float32(mean[c])
			att[t][2*C+c] = float32(std[c])
		}
	}
	a := s.aspTDNN.apply(att)
	for _, r := range a {
		for i, v := range r {
			r[i] = float32(math.Tanh(float64(v)))
		}
	}
	a = s.aspConv.apply(a)
	// Softmax over time, per channel.
	weights := make([][]float64, T)
	for t := range weights {
		weights[t] = make([]float64, C)
	}
	for c := 0; c < C; c++ {
		top := math.Inf(-1)
		for t := range a {
			top = math.Max(top, float64(a[t][c]))
		}
		var sum float64
		for t := range a {
			e := math.Exp(float64(a[t][c]) - top)
			weights[t][c] = e
			sum += e
		}
		for t := range a {
			weights[t][c] /= sum
		}
	}
	mean, std = stats(x, func(t, c int) float64 { return weights[t][c] })
	pooled := make([]float32, 2*C)
	for c := 0; c < C; c++ {
		pooled[c] = float32(mean[c])
		pooled[C+c] = float32(std[c])
	}
	return s.fc.apply([][]float32{pooled})[0]
}
