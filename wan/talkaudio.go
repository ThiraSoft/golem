package wan

// InfiniteTalk's audio side: the windows of wav2vec2 features the sampler
// loop cuts, and the projection that turns them into the 32 tokens per latent
// frame the DiT's audio attention reads. It follows ComfyUI-WanVideoWrapper's
// multitalk_loop.py and AudioProjModel.

import (
	_ "embed"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"runtime"
	"sync"

	"github.com/ThiraSoft/golem/tensors"
)

const (
	talkRow    = 12 * 768 // One frame's features: 12 layers of 768 channels.
	talkTokens = 32
	talkDim    = 768
	talkMid    = 512
)

//go:embed encoded_silence.safetensors
var encodedSilenceFile []byte

var (
	silenceOnce sync.Once
	silenceRows [][]float32
)

// encodedSilence returns the 90 rows of wav2vec2 features of silence the
// wrapper pads a voice with, each of talkRow values.
func encodedSilence() [][]float32 {
	silenceOnce.Do(func() {
		// The file holds one F16 tensor, audio_emb [90, 12, 768]: an 8-byte
		// header length, the JSON header, then the data.
		size := int(binary.LittleEndian.Uint64(encodedSilenceFile))
		var hdr struct {
			Emb struct {
				Shape   []int  `json:"shape"`
				Offsets [2]int `json:"data_offsets"`
			} `json:"audio_emb"`
		}
		if err := json.Unmarshal(encodedSilenceFile[8:8+size], &hdr); err != nil {
			panic(err)
		}
		raw := encodedSilenceFile[8+size+hdr.Emb.Offsets[0] : 8+size+hdr.Emb.Offsets[1]]
		flat := make([]float32, len(raw)/2)
		for i := range flat {
			flat[i] = halfToFloat32(binary.LittleEndian.Uint16(raw[2*i:]))
		}
		silenceRows = make([][]float32, len(flat)/talkRow)
		for i := range silenceRows {
			silenceRows[i] = flat[i*talkRow : (i+1)*talkRow]
		}
	})
	return silenceRows
}

// halfToFloat32 converts an IEEE 754 binary16.
func halfToFloat32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := int(h>>10) & 0x1f
	frac := uint32(h & 0x3ff)
	switch {
	case exp == 0 && frac == 0:
		return math.Float32frombits(sign)
	case exp == 0:
		v := float32(frac) / (1 << 24)
		if sign != 0 {
			v = -v
		}
		return v
	case exp == 31:
		return math.Float32frombits(sign | 0x7f800000 | frac<<13)
	}
	return math.Float32frombits(sign | uint32(exp+112)<<23 | frac<<13)
}

// audioWindow cuts the features of frames [start, start+frames): for each
// frame i, the rows i-2 ... i+2. A window that reaches the end of the voice is
// first padded as the wrapper pads it, with the last end-len+3 rows of
// encoded silence, and indices still past the end clamp to the last row. The
// rows are shared with emb, which is left as it is.
func audioWindow(emb [][]float32, start, frames int) [][5][]float32 {
	src := emb
	if end := start + frames; end >= len(emb) {
		miss := end - len(emb) + 3
		sil := encodedSilence()
		if miss > len(sil) {
			miss = len(sil)
		}
		src = append(append(make([][]float32, 0, len(emb)+miss), emb...), sil[len(sil)-miss:]...)
	}
	win := make([][5][]float32, frames)
	for i := range win {
		for k := range win[i] {
			idx := min(max(start+i+k-2, 0), len(src)-1)
			win[i][k] = src[idx]
		}
	}
	return win
}

// AudioProj is the InfiniteTalk audio projection, its weights in float32.
type AudioProj struct {
	proj1, proj1vf, proj2, proj3 dense
	normG, normB                 []float32
}

// dense is y = x W^T + b with W stored [out][in].
type dense struct {
	w, b    []float32
	in, out int
}

// OpenAudioProj reads the audio_proj.* tensors of an InfiniteTalk file.
func OpenAudioProj(path string) (*AudioProj, error) {
	st, err := tensors.Open(path)
	if err != nil {
		return nil, err
	}
	defer st.Close()
	var firstErr error
	get := func(name string, want ...int) []float32 {
		t, err := st.Get("audio_proj." + name)
		if err == nil && len(want) > 0 {
			if len(t.Shape) != len(want) {
				err = fmt.Errorf("audio_proj.%s has shape %v, want %v", name, t.Shape, want)
			}
			for i := 0; err == nil && i < len(want); i++ {
				if t.Shape[i] != want[i] {
					err = fmt.Errorf("audio_proj.%s has shape %v, want %v", name, t.Shape, want)
				}
			}
		}
		var v []float32
		if err == nil {
			v, err = t.F32()
		}
		if err != nil && firstErr == nil {
			firstErr = err
		}
		return v
	}
	lin := func(name string, out, in int) dense {
		return dense{w: get(name+".weight", out, in), b: get(name+".bias", out), in: in, out: out}
	}
	a := &AudioProj{
		proj1:   lin("proj1", talkMid, 5*talkRow),
		proj1vf: lin("proj1_vf", talkMid, 8*talkRow),
		proj2:   lin("proj2", talkMid, talkMid),
		proj3:   lin("proj3", talkTokens*talkDim, talkMid),
		normG:   get("norm.weight", talkDim),
		normB:   get("norm.bias", talkDim),
	}
	if firstErr != nil {
		return nil, firstErr
	}
	return a, nil
}

// Tokens projects a window of frames into [T, 32, 768] tokens, T = 1 +
// (frames-1)/4. Latent frame 0 reads the 5 rows around video frame 0. Each
// later latent frame groups 4 video frames and reads 8 rows: the first three
// of the group's first frame, the middle one of its two middle frames, and the
// last three of its last frame.
func (a *AudioProj) Tokens(win [][5][]float32) []float32 {
	n := 1 + (len(win)-1)/4
	x := make([]float32, 0, n*talkMid)
	first := make([]float32, 0, 5*talkRow)
	for _, r := range win[0] {
		first = append(first, r...)
	}
	x = append(x, a.proj1.apply(first, 1, true)...)
	if n > 1 {
		rest := make([]float32, 0, (n-1)*8*talkRow)
		for g := 1; g < n; g++ {
			f := win[4*g-3 : 4*g+1]
			for _, r := range f[0][:3] {
				rest = append(rest, r...)
			}
			rest = append(rest, f[1][2]...)
			rest = append(rest, f[2][2]...)
			for _, r := range f[3][2:] {
				rest = append(rest, r...)
			}
		}
		x = append(x, a.proj1vf.apply(rest, n-1, true)...)
	}
	x = a.proj2.apply(x, n, true)
	out := a.proj3.apply(x, n, false)
	talkLayerNorm(out, n*talkTokens, talkDim, a.normG, a.normB)
	return out
}

// apply computes x W^T + b for n rows, with a ReLU when relu is set.
func (l dense) apply(x []float32, n int, relu bool) []float32 {
	y := make([]float32, n*l.out)
	// Parallel over output columns, so one row still uses every core.
	talkParallel(l.out, func(lo, hi int) {
		for t := 0; t < n; t++ {
			xr := x[t*l.in : (t+1)*l.in]
			for o := lo; o < hi; o++ {
				v := talkDot(l.w[o*l.in:(o+1)*l.in], xr) + l.b[o]
				if relu && v < 0 {
					v = 0
				}
				y[t*l.out+o] = v
			}
		}
	})
	return y
}

// talkLayerNorm normalizes n rows of width d in place (epsilon 1e-5).
func talkLayerNorm(x []float32, n, d int, g, b []float32) {
	for t := 0; t < n; t++ {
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
		inv := 1 / math.Sqrt(vs/float64(d)+1e-5)
		for i, v := range r {
			r[i] = float32((float64(v)-mean)*inv*float64(g[i]) + float64(b[i]))
		}
	}
}

func talkDot(a, b []float32) float32 {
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
	return s0 + s1 + s2 + s3
}

func talkParallel(n int, fn func(lo, hi int)) {
	w := min(runtime.NumCPU(), n)
	var wg sync.WaitGroup
	for i := 0; i < w; i++ {
		lo, hi := n*i/w, n*(i+1)/w
		wg.Add(1)
		go func() { defer wg.Done(); fn(lo, hi) }()
	}
	wg.Wait()
}

// roundFP8 rounds the four weight matrices to fp8 e4m3 without a scale, as
// the wrapper's load_weights does with fp8 quantization (audio_proj is not
// among the parameters it keeps). The biases and the norm stay. For the
// tests that hold the loop to the wrapper's: the float32 weights are the
// ones stored, and what Talk uses.
func (a *AudioProj) roundFP8() {
	for _, l := range []*dense{&a.proj1, &a.proj1vf, &a.proj2, &a.proj3} {
		for i, v := range l.w {
			l.w[i] = e4m3(toE4M3(v))
		}
	}
}
