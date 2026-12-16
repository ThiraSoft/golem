// Package wav2vec2 runs the chinese wav2vec2 base model on the CPU, the audio
// encoder InfiniteTalk reads a voice with. It follows the wrapper's variant:
// the convolutional features are interpolated to the video's frame rate
// before the projection and the encoder, and every layer's output is kept.
package wav2vec2

import (
	"fmt"
	"math"
	"runtime"
	"sync"

	"github.com/ThiraSoft/golem/tensors"
)

const (
	hidden    = 768
	convDim   = 512
	layers    = 12
	heads     = 12
	ffnDim    = 3072
	posKernel = 128
	posGroups = 16
	eps       = 1e-5
)

var (
	convKernel = [7]int{10, 3, 3, 3, 3, 2, 2}
	convStride = [7]int{5, 2, 2, 2, 2, 2, 2}
)

// linear is y = x W^T + b, W stored [out][in].
type linear struct {
	w, b    []float32
	in, out int
}

type norm struct{ g, b []float32 }

type layer struct {
	q, k, v, o linear
	ln         norm
	up, down   linear
	finalLN    norm
}

// Model holds the weights, widened to float32.
type Model struct {
	convW    [7][]float32 // [out][k*in+ci], laid out for time-major input
	gnorm    norm         // the first convolution's group norm (one group a channel)
	projNorm norm
	proj     linear
	posW     []float32 // [out][k*48+ci], after the weight norm
	posB     []float32
	encNorm  norm
	layers   [layers]layer
}

// Open reads the weights from a safetensors file (float16 on disk).
func Open(path string) (*Model, error) {
	st, err := tensors.Open(path)
	if err != nil {
		return nil, err
	}
	defer st.Close()

	var firstErr error
	get := func(name string, want ...int) []float32 {
		t, err := st.Get(name)
		if err != nil {
			if firstErr == nil {
				firstErr = err
			}
			return nil
		}
		if len(want) > 0 && !sameShape(t.Shape, want) {
			if firstErr == nil {
				firstErr = fmt.Errorf("%s has shape %v, want %v", name, t.Shape, want)
			}
			return nil
		}
		v, err := toFloat32(t)
		if err != nil && firstErr == nil {
			firstErr = fmt.Errorf("%s: %w", name, err)
		}
		return v
	}
	lin := func(prefix string, out, in int) linear {
		return linear{w: get(prefix+".weight", out, in), b: get(prefix+".bias", out), in: in, out: out}
	}
	ln := func(prefix string, n int) norm {
		return norm{g: get(prefix+".weight", n), b: get(prefix+".bias", n)}
	}

	m := &Model{}
	in := 1
	for i := 0; i < 7; i++ {
		w := get(fmt.Sprintf("wav2vec2.feature_extractor.conv_layers.%d.conv.weight", i), convDim, in, convKernel[i])
		if w != nil {
			// [out][ci][k] to [out][k*in+ci].
			m.convW[i] = make([]float32, len(w))
			k := convKernel[i]
			for o := 0; o < convDim; o++ {
				for ci := 0; ci < in; ci++ {
					for j := 0; j < k; j++ {
						m.convW[i][o*k*in+j*in+ci] = w[(o*in+ci)*k+j]
					}
				}
			}
		}
		in = convDim
	}
	m.gnorm = ln("wav2vec2.feature_extractor.conv_layers.0.layer_norm", convDim)
	m.projNorm = ln("wav2vec2.feature_projection.layer_norm", convDim)
	m.proj = lin("wav2vec2.feature_projection.projection", hidden, convDim)
	m.encNorm = ln("wav2vec2.encoder.layer_norm", hidden)

	// The positional convolution's weight is stored as g * v / |v|, the norm
	// taken per kernel position over the other two axes.
	per := hidden / posGroups
	g := get("wav2vec2.encoder.pos_conv_embed.conv.weight_g", 1, 1, posKernel)
	v := get("wav2vec2.encoder.pos_conv_embed.conv.weight_v", hidden, per, posKernel)
	m.posB = get("wav2vec2.encoder.pos_conv_embed.conv.bias", hidden)
	if g != nil && v != nil {
		norms := make([]float64, posKernel)
		for o := 0; o < hidden; o++ {
			for ci := 0; ci < per; ci++ {
				for j := 0; j < posKernel; j++ {
					x := float64(v[(o*per+ci)*posKernel+j])
					norms[j] += x * x
				}
			}
		}
		m.posW = make([]float32, len(v))
		for o := 0; o < hidden; o++ {
			for ci := 0; ci < per; ci++ {
				for j := 0; j < posKernel; j++ {
					s := float64(g[j]) / math.Sqrt(norms[j])
					m.posW[o*posKernel*per+j*per+ci] = float32(float64(v[(o*per+ci)*posKernel+j]) * s)
				}
			}
		}
	}

	for i := range m.layers {
		p := fmt.Sprintf("wav2vec2.encoder.layers.%d.", i)
		l := &m.layers[i]
		l.q = lin(p+"attention.q_proj", hidden, hidden)
		l.k = lin(p+"attention.k_proj", hidden, hidden)
		l.v = lin(p+"attention.v_proj", hidden, hidden)
		l.o = lin(p+"attention.out_proj", hidden, hidden)
		l.ln = ln(p+"layer_norm", hidden)
		l.up = lin(p+"feed_forward.intermediate_dense", ffnDim, hidden)
		l.down = lin(p+"feed_forward.output_dense", hidden, ffnDim)
		l.finalLN = ln(p+"final_layer_norm", hidden)
	}
	if firstErr != nil {
		return nil, firstErr
	}
	return m, nil
}

func sameShape(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// toFloat32 widens a tensor, float16 included (the tensors package reads only
// bfloat16 and float32).
func toFloat32(t tensors.Tensor) ([]float32, error) {
	if t.DType != "F16" {
		return t.F32()
	}
	out := make([]float32, t.Elems())
	for i := range out {
		out[i] = half(uint16(t.Raw[2*i]) | uint16(t.Raw[2*i+1])<<8)
	}
	return out, nil
}

// half converts an IEEE 754 binary16 to float32.
func half(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32(h>>10) & 0x1f
	frac := uint32(h) & 0x3ff
	switch {
	case exp == 0 && frac == 0:
		return math.Float32frombits(sign)
	case exp == 0: // subnormal: normalize
		e := uint32(127 - 15 + 1)
		for frac&0x400 == 0 {
			frac <<= 1
			e--
		}
		return math.Float32frombits(sign | e<<23 | (frac&0x3ff)<<13)
	case exp == 0x1f:
		return math.Float32frombits(sign | 0xff<<23 | frac<<13)
	}
	return math.Float32frombits(sign | (exp+127-15)<<23 | frac<<13)
}

// Features returns, for each of frames video frames, the outputs of the 12
// encoder layers concatenated (12*768 values, layer-major). pcm16k is the
// voice at 16 kHz, loudness-normalized by the caller.
func (m *Model) Features(pcm16k []float32, frames int) [][]float32 {
	conv, steps := m.convolve(pcm16k)
	x := interpolate(conv, convDim, steps, frames)
	states := m.encode(m.project(x, frames), frames)
	out := make([][]float32, frames)
	for t := range out {
		out[t] = make([]float32, layers*hidden)
		for l := 0; l < layers; l++ {
			copy(out[t][l*hidden:(l+1)*hidden], states[l+1][t*hidden:(t+1)*hidden])
		}
	}
	return out
}

// convolve runs the feature extractor. It returns [512][steps] (channel
// major, as the wrapper records it) and the number of steps.
func (m *Model) convolve(pcm []float32) ([]float32, int) {
	x := pcm // time-major [n][1]
	in, n := 1, len(pcm)
	for i := 0; i < 7; i++ {
		k, s := convKernel[i], convStride[i]
		steps := (n-k)/s + 1
		if steps < 1 {
			return nil, 0
		}
		y := make([]float32, steps*convDim)
		w := m.convW[i]
		span := k * in
		parallel(steps, func(lo, hi int) {
			for t := lo; t < hi; t++ {
				win := x[t*s*in : t*s*in+span]
				row := y[t*convDim : (t+1)*convDim]
				for o := range row {
					row[o] = dot(w[o*span:(o+1)*span], win)
				}
			}
		})
		if i == 0 {
			groupNorm(y, steps, m.gnorm)
		}
		parallel(len(y), func(lo, hi int) {
			for j := lo; j < hi; j++ {
				y[j] = gelu(y[j])
			}
		})
		x, in, n = y, convDim, steps
	}
	out := make([]float32, convDim*n)
	for t := 0; t < n; t++ {
		for c := 0; c < convDim; c++ {
			out[c*n+t] = x[t*convDim+c]
		}
	}
	return out, n
}

// groupNorm normalizes each channel of y ([steps][512]) over time, with one
// group per channel, then applies the scale and shift.
func groupNorm(y []float32, steps int, nm norm) {
	for c := 0; c < convDim; c++ {
		var sum float64
		for t := 0; t < steps; t++ {
			sum += float64(y[t*convDim+c])
		}
		mean := sum / float64(steps)
		var vs float64
		for t := 0; t < steps; t++ {
			d := float64(y[t*convDim+c]) - mean
			vs += d * d
		}
		inv := 1 / math.Sqrt(vs/float64(steps)+eps)
		for t := 0; t < steps; t++ {
			v := (float64(y[t*convDim+c]) - mean) * inv
			y[t*convDim+c] = float32(v*float64(nm.g[c]) + float64(nm.b[c]))
		}
	}
}

// interpolate resamples conv ([c][steps], channel major) linearly to n
// positions with the end points aligned, and returns it time-major [n][c].
func interpolate(conv []float32, c, steps, n int) []float32 {
	out := make([]float32, n*c)
	for i := 0; i < n; i++ {
		var pos float64
		if n > 1 {
			pos = float64(i) * float64(steps-1) / float64(n-1)
		}
		i0 := int(pos)
		i1 := min(i0+1, steps-1)
		f := float32(pos - float64(i0))
		for ch := 0; ch < c; ch++ {
			a, b := conv[ch*steps+i0], conv[ch*steps+i1]
			out[i*c+ch] = a + (b-a)*f
		}
	}
	return out
}

// project is the feature projection: a layer norm over the 512 channels, then
// a linear map to 768. x is [n][512].
func (m *Model) project(x []float32, n int) []float32 {
	y := make([]float32, len(x))
	copy(y, x)
	layerNorm(y, n, convDim, m.projNorm)
	return m.proj.apply(y, n)
}

// encode runs the encoder and returns its hidden states: the input after the
// positional convolution and layer norm, then each layer's output, each
// [n][768].
func (m *Model) encode(x []float32, n int) [][]float32 {
	h := make([]float32, len(x))
	copy(h, x)
	pos := m.posConv(x, n)
	for i := range h {
		h[i] += pos[i]
	}
	layerNorm(h, n, hidden, m.encNorm)
	states := [][]float32{h}
	for i := range m.layers {
		h = m.layers[i].forward(h, n)
		states = append(states, h)
	}
	return states
}

// posConv is the grouped positional convolution (kernel 128, 16 groups,
// padding 64, the extra output dropped) followed by GELU. x is [n][768].
func (m *Model) posConv(x []float32, n int) []float32 {
	const per = hidden / posGroups
	const pad = posKernel / 2
	out := make([]float32, n*hidden)
	for g := 0; g < posGroups; g++ {
		// The group's channels with pad zeros on each side, so each window
		// is a contiguous slice.
		p := make([]float32, (n+posKernel)*per)
		for t := 0; t < n; t++ {
			copy(p[(t+pad)*per:(t+pad+1)*per], x[t*hidden+g*per:t*hidden+(g+1)*per])
		}
		span := posKernel * per
		parallel(n, func(lo, hi int) {
			for t := lo; t < hi; t++ {
				win := p[t*per : t*per+span]
				for o := g * per; o < (g+1)*per; o++ {
					out[t*hidden+o] = gelu(dot(m.posW[o*span:(o+1)*span], win) + m.posB[o])
				}
			}
		})
	}
	return out
}

// forward is one post-norm encoder layer on h ([n][768]).
func (l *layer) forward(h []float32, n int) []float32 {
	q := l.q.apply(h, n)
	k := l.k.apply(h, n)
	v := l.v.apply(h, n)
	ctx := attention(q, k, v, n)
	a := l.o.apply(ctx, n)
	for i := range a {
		a[i] += h[i]
	}
	layerNorm(a, n, hidden, l.ln)

	f := l.up.apply(a, n)
	parallel(len(f), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			f[i] = gelu(f[i])
		}
	})
	f = l.down.apply(f, n)
	for i := range f {
		f[i] += a[i]
	}
	layerNorm(f, n, hidden, l.finalLN)
	return f
}

// attention is full multi-head self-attention without a mask.
func attention(q, k, v []float32, n int) []float32 {
	const hd = hidden / heads
	scale := float32(1 / math.Sqrt(hd))
	out := make([]float32, n*hidden)
	parallel(n*heads, func(lo, hi int) {
		scores := make([]float32, n)
		for idx := lo; idx < hi; idx++ {
			t, hh := idx/heads, idx%heads
			qv := q[t*hidden+hh*hd : t*hidden+(hh+1)*hd]
			maxv := float32(math.Inf(-1))
			for s := 0; s < n; s++ {
				sc := dot(qv, k[s*hidden+hh*hd:s*hidden+(hh+1)*hd]) * scale
				scores[s] = sc
				if sc > maxv {
					maxv = sc
				}
			}
			var sum float32
			for s := range scores {
				scores[s] = float32(math.Exp(float64(scores[s] - maxv)))
				sum += scores[s]
			}
			o := out[t*hidden+hh*hd : t*hidden+(hh+1)*hd]
			for s, p := range scores {
				p /= sum
				vv := v[s*hidden+hh*hd : s*hidden+(hh+1)*hd]
				for d := range o {
					o[d] += p * vv[d]
				}
			}
		}
	})
	return out
}

// apply computes x W^T + b for n rows of x.
func (l linear) apply(x []float32, n int) []float32 {
	y := make([]float32, n*l.out)
	parallel(n, func(lo, hi int) {
		for t := lo; t < hi; t++ {
			xr := x[t*l.in : (t+1)*l.in]
			yr := y[t*l.out : (t+1)*l.out]
			for o := range yr {
				yr[o] = dot(l.w[o*l.in:(o+1)*l.in], xr) + l.b[o]
			}
		}
	})
	return y
}

// layerNorm normalizes each of the n rows of x (width d) in place.
func layerNorm(x []float32, n, d int, nm norm) {
	parallel(n, func(lo, hi int) {
		for t := lo; t < hi; t++ {
			r := x[t*d : (t+1)*d]
			var sum float64
			for _, v := range r {
				sum += float64(v)
			}
			mean := sum / float64(d)
			var vs float64
			for _, v := range r {
				e := float64(v) - mean
				vs += e * e
			}
			inv := 1 / math.Sqrt(vs/float64(d)+eps)
			for i, v := range r {
				r[i] = float32((float64(v)-mean)*inv*float64(nm.g[i]) + float64(nm.b[i]))
			}
		}
	})
}

func gelu(x float32) float32 {
	return float32(0.5 * float64(x) * (1 + math.Erf(float64(x)/math.Sqrt2)))
}

// dot is the scalar product, with four accumulators so the adds overlap.
func dot(a, b []float32) float32 {
	b = b[:len(a)]
	var s0, s1, s2, s3 float32
	i := 0
	for ; i+4 <= len(a); i += 4 {
		s0 += a[i] * b[i]
		s1 += a[i+1] * b[i+1]
		s2 += a[i+2] * b[i+2]
		s3 += a[i+3] * b[i+3]
	}
	for ; i < len(a); i++ {
		s0 += a[i] * b[i]
	}
	return (s0 + s1) + (s2 + s3)
}

// parallel splits [0, n) into chunks run on all the cores.
func parallel(n int, fn func(lo, hi int)) {
	workers := min(runtime.GOMAXPROCS(0), n)
	if workers <= 1 {
		fn(0, n)
		return
	}
	chunk := (n + workers*4 - 1) / (workers * 4)
	var next int
	var mu sync.Mutex
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				mu.Lock()
				lo := next
				next += chunk
				mu.Unlock()
				if lo >= n {
					return
				}
				fn(lo, min(lo+chunk, n))
			}
		}()
	}
	wg.Wait()
}
