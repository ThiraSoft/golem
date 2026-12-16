package wan

// The Wan 2.1 VAE over video (comfy/ldm/wan/vae.py), encoder and decoder.
//
// It is causal in time: every 3 × 3 × 3 convolution reads the frame it is
// at and the two before it, zeros before the first. ComfyUI runs it a chunk
// of frames at a time with a cache of each convolution's last two input
// frames; this runs it a frame at a time with the same caches, which is the
// same arithmetic. Two things are not a plain causal convolution, and they
// are what its chunks make of the resamplers:
//
//   - the decoder's two upsamplers in time (upsample3d) pass their first
//     frame through without their time convolution, and their time
//     convolution's history starts at zeros after it: the first frame is
//     not in it. Every later frame comes out as two.
//   - the encoder's two downsamplers in time (downsample3d) pass their first
//     frame through, then answer once every two frames from the frame two
//     back, one back and the current one.
//
// A convolution over three frames is three convolutions over one, added in
// place. Its history lives in side buffers on the card, two frames each,
// staged into the arena when it runs: at 640 × 640 the decoder's histories
// are near four gigabytes, which the arena's four could not hold beside the
// frame being worked on.

import (
	"fmt"
	"math"
	"os"
	"strings"
	"time"

	"github.com/ThiraSoft/golem/vk"
)

const vaeZ = 16

type vconv struct {
	name            string
	w               [3]int
	depth           int // 3 for a causal convolution in time, else 1
	taps, outs, ins uint32
	row             uint32
	bias            uint32
	side            *vk.Buffer // the history of a causal one: two frames of its input
	plane           uint32     // pixels of its input frame
	// fast is for inputs of a multiple of 32: one set of weights, every
	// frame's taps tap-major (vk.K2WanConv), in w[0].
	fast bool
}

// oldConv keeps every convolution on krea2_conv.comp, to compare.
var oldConv = os.Getenv("GOLEM_WAN_OLDCONV") != ""

type vres struct {
	g0, g3    uint32
	c2, c6    *vconv
	shortcut  *vconv
	ins, outs uint32
}

type vattn struct {
	gamma     uint32
	qkv, proj *vconv
}

// VAE is the Wan 2.1 VAE on the card.
type VAE struct {
	k  *vk.K2
	ck *checkpoint
	h  int // the frame size it was opened for, in pixels
	w  int

	convs []*vconv

	// The decoder.
	dConv2, dConv1 *vconv
	dMid0, dMid2   vres
	dAttn          vattn
	dUps           [15]any // vres or *vconv (a resampler's spatial convolution)
	dTime3, dTime7 *vconv  // the upsamplers' time convolutions
	dHeadGamma     uint32
	dHead          *vconv

	// The encoder.
	eConv1         *vconv
	eDowns         [11]any // vres or *vconv
	eTime5, eTime8 *vconv
	eMid0, eMid2   vres
	eAttn          vattn
	eHeadGamma     uint32
	eHead, eOut    *vconv

	bufs       [3]uint32 // working frames
	stage      [2]uint32 // a causal convolution's two frames of history
	outA, outB uint32    // the upsamplers' two frames
	inE        uint32    // an input frame
	hand       [3]uint32 // frames handed between the encoder's levels
	attn       uint32    // the attention's q, k, v and answer
	// work is the arena's size in bytes, what the VAE takes on the card
	// beside its weights once it runs.
	work     uint64
	programs map[string]*vk.Program
	// times, in the profile tests, gets each program's wall time by name.
	times    map[string]time.Duration
	timeline *vk.Timeline
}

// OpenVAE reads the VAE for frames of up to height × width pixels, both
// multiples of 16.
func OpenVAE(d *vk.Device, path string, height, width int) (*VAE, error) {
	if height%16 != 0 || width%16 != 0 || height <= 0 || width <= 0 {
		return nil, fmt.Errorf("wan: a VAE for %d × %d, not multiples of 16", width, height)
	}
	ck, err := openCheckpoint(path)
	if err != nil {
		return nil, err
	}
	v := &VAE{ck: ck, h: height, w: width, programs: map[string]*vk.Program{}}
	fail := func(err error) (*VAE, error) {
		v.Close()
		return nil, err
	}
	var par params
	gamma := func(name string, n int) uint32 {
		if err != nil {
			return 0
		}
		var g []float32
		if g, err = ck.floats(name, n); err != nil {
			return 0
		}
		return par.add(g)
	}
	P := height * width
	// conv declares a convolution whose input frames are plane pixels.
	conv := func(name string, outs, ins, taps, depth, plane int) *vconv {
		c := &vconv{name: name, outs: uint32(outs), ins: uint32(ins), taps: uint32(taps), depth: depth,
			row: uint32((ins*taps + 31) / 32 * 32), plane: uint32(plane), fast: ins%32 == 0 && !oldConv}
		if c.fast {
			c.row = uint32(depth * taps * ins)
		}
		if err != nil {
			return c
		}
		t, e := ck.get(name+".weight", "")
		if e != nil {
			err = e
			return c
		}
		if t.Shape[0] != outs || t.Shape[1] != ins || t.Elems() != outs*ins*depth*taps {
			err = fmt.Errorf("wan: %s: %s has shape %v, want %d × %d × %d × %d taps", ck.path, name, t.Shape, outs, ins, depth, taps)
			return c
		}
		c.bias = gamma(name+".bias", outs)
		v.convs = append(v.convs, c)
		return c
	}
	res := func(pre string, ins, outs, plane int) vres {
		r := vres{ins: uint32(ins), outs: uint32(outs)}
		r.g0 = gamma(pre+".residual.0.gamma", ins)
		r.c2 = conv(pre+".residual.2", outs, ins, 9, 3, plane)
		r.g3 = gamma(pre+".residual.3.gamma", outs)
		r.c6 = conv(pre+".residual.6", outs, outs, 9, 3, plane)
		if ins != outs {
			r.shortcut = conv(pre+".shortcut", outs, ins, 1, 1, plane)
		}
		return r
	}
	attn := func(pre string, plane int) vattn {
		return vattn{gamma: gamma(pre+".norm.gamma", 384),
			qkv:  conv(pre+".to_qkv", 3*384, 384, 1, 1, plane),
			proj: conv(pre+".proj", 384, 384, 1, 1, plane)}
	}

	// The decoder, from the latent (P/64 pixels) up.
	L := P / 64
	v.dConv2 = conv("conv2", vaeZ, vaeZ, 1, 1, L)
	v.dConv1 = conv("decoder.conv1", 384, vaeZ, 9, 3, L)
	v.dMid0 = res("decoder.middle.0", 384, 384, L)
	v.dAttn = attn("decoder.middle.1", L)
	v.dMid2 = res("decoder.middle.2", 384, 384, L)
	for i := 0; i < 3; i++ {
		v.dUps[i] = res(fmt.Sprintf("decoder.upsamples.%d", i), 384, 384, L)
	}
	v.dTime3 = conv("decoder.upsamples.3.time_conv", 768, 384, 1, 3, L)
	v.dUps[3] = conv("decoder.upsamples.3.resample.1", 192, 384, 9, 1, 4*L)
	v.dUps[4] = res("decoder.upsamples.4", 192, 384, 4*L)
	v.dUps[5] = res("decoder.upsamples.5", 384, 384, 4*L)
	v.dUps[6] = res("decoder.upsamples.6", 384, 384, 4*L)
	v.dTime7 = conv("decoder.upsamples.7.time_conv", 768, 384, 1, 3, 4*L)
	v.dUps[7] = conv("decoder.upsamples.7.resample.1", 192, 384, 9, 1, 16*L)
	for i := 8; i < 11; i++ {
		v.dUps[i] = res(fmt.Sprintf("decoder.upsamples.%d", i), 192, 192, 16*L)
	}
	v.dUps[11] = conv("decoder.upsamples.11.resample.1", 96, 192, 9, 1, P)
	for i := 12; i < 15; i++ {
		v.dUps[i] = res(fmt.Sprintf("decoder.upsamples.%d", i), 96, 96, P)
	}
	v.dHeadGamma = gamma("decoder.head.0.gamma", 96)
	v.dHead = conv("decoder.head.2", 3, 96, 9, 3, P)

	// The encoder, from the frame down.
	v.eConv1 = conv("encoder.conv1", 96, 3, 9, 3, P)
	v.eDowns[0] = res("encoder.downsamples.0", 96, 96, P)
	v.eDowns[1] = res("encoder.downsamples.1", 96, 96, P)
	v.eDowns[2] = conv("encoder.downsamples.2.resample.1", 96, 96, 9, 1, P)
	v.eDowns[3] = res("encoder.downsamples.3", 96, 192, P/4)
	v.eDowns[4] = res("encoder.downsamples.4", 192, 192, P/4)
	v.eDowns[5] = conv("encoder.downsamples.5.resample.1", 192, 192, 9, 1, P/4)
	v.eTime5 = conv("encoder.downsamples.5.time_conv", 192, 192, 1, 3, P/16)
	v.eDowns[6] = res("encoder.downsamples.6", 192, 384, P/16)
	v.eDowns[7] = res("encoder.downsamples.7", 384, 384, P/16)
	v.eDowns[8] = conv("encoder.downsamples.8.resample.1", 384, 384, 9, 1, P/16)
	v.eTime8 = conv("encoder.downsamples.8.time_conv", 384, 384, 1, 3, L)
	v.eDowns[9] = res("encoder.downsamples.9", 384, 384, L)
	v.eDowns[10] = res("encoder.downsamples.10", 384, 384, L)
	v.eMid0 = res("encoder.middle.0", 384, 384, L)
	v.eAttn = attn("encoder.middle.1", L)
	v.eMid2 = res("encoder.middle.2", 384, 384, L)
	v.eHeadGamma = gamma("encoder.head.0.gamma", 384)
	v.eHead = conv("encoder.head.2", 2*vaeZ, 384, 9, 3, L)
	v.eOut = conv("conv1", 2*vaeZ, 2*vaeZ, 1, 1, L)
	if err != nil {
		return fail(err)
	}

	var a arena
	big := 96 * P
	for i := range v.bufs {
		v.bufs[i] = a.take(big)
	}
	for i := range v.stage {
		v.stage[i] = a.take(big)
	}
	v.outA = a.take(2 * 384 * L)
	v.outB = a.take(2 * 384 * 4 * L)
	v.inE = a.take(3 * P)
	for i := range v.hand {
		v.hand[i] = a.take(192 * P / 4)
	}
	v.attn = a.take(4 * 384 * L)
	if uint64(a.n)*4 >= 1<<32 {
		return fail(fmt.Errorf("wan: a VAE arena for %d × %d is %d bytes, past the 4 GiB one storage buffer holds", width, height, uint64(a.n)*4))
	}
	v.work = uint64(a.n) * 4
	if v.k, err = vk.NewK2(d, a.n, par.data); err != nil {
		return fail(err)
	}
	for _, c := range v.convs {
		if err := v.upload(c); err != nil {
			return fail(err)
		}
	}
	return v, nil
}

// upload sends a convolution's fp16 rows to the card, one set a time tap.
func (v *VAE) upload(c *vconv) error {
	t, err := v.ck.get(c.name+".weight", "")
	if err != nil {
		return err
	}
	w, err := floats(t)
	if err != nil {
		return err
	}
	outs, ins, taps, row := int(c.outs), int(c.ins), int(c.taps), int(c.row)
	if c.fast {
		half := make([]byte, 2*outs*row)
		for o := 0; o < outs; o++ {
			for i := 0; i < ins; i++ {
				for d := 0; d < c.depth; d++ {
					for tap := 0; tap < taps; tap++ {
						h := floatToHalf(w[((o*ins+i)*c.depth+d)*taps+tap])
						at := o*row + (d*taps+tap)*ins + i
						half[2*at] = byte(h)
						half[2*at+1] = byte(h >> 8)
					}
				}
			}
		}
		c.w[0], err = v.k.AddWeights(half)
		return err
	}
	for d := 0; d < c.depth; d++ {
		half := make([]byte, 2*outs*row)
		for o := 0; o < outs; o++ {
			for i := 0; i < ins; i++ {
				for tap := 0; tap < taps; tap++ {
					src := ((o*ins+i)*c.depth+d)*taps + tap
					h := floatToHalf(w[src])
					half[2*(o*row+i*taps+tap)] = byte(h)
					half[2*(o*row+i*taps+tap)+1] = byte(h >> 8)
				}
			}
		}
		if c.w[d], err = v.k.AddWeights(half); err != nil {
			return err
		}
	}
	return nil
}

// sideBytes is what history keeps on the card for convs: two input frames
// of each causal convolution.
func sideBytes(convs []*vconv) uint64 {
	var n uint64
	for _, c := range convs {
		if c.depth == 3 {
			n += 2 * uint64(c.ins) * uint64(c.plane) * 4
		}
	}
	return n
}

// Peak is the most the VAE takes on the card beside its weights when it is
// trimmed after each encode and each decode: its arena and the larger of the
// two networks' histories (which otherwise both stay until Trim). At 640 ×
// 640 that is 1.1 GB and 3.7 GB, the encoder's 2.2 GB.
func (v *VAE) Peak() uint64 {
	return v.work + max(sideBytes(v.encoderConvs()), sideBytes(v.decoderConvs()))
}

// history makes (or clears) the side buffers of the causal convolutions of
// a network: a new video starts from zeros.
func (v *VAE) history(convs ...*vconv) error {
	for _, c := range convs {
		if c.depth != 3 {
			continue
		}
		n := 2 * int(c.ins) * int(c.plane) * 4
		if c.side == nil {
			b, err := v.k.NewSide(n)
			if err != nil {
				return err
			}
			c.side = b
			continue
		}
		p, err := v.k.Device().Compile(func(r *vk.Recorder) { v.k.ZeroSide(r, c.side) })
		if err != nil {
			return err
		}
		err = p.Run()
		p.Close()
		if err != nil {
			return err
		}
	}
	return nil
}

func (v *VAE) conv2d(r *vk.Recorder, c *vconv, w int, h, wd, x, y, residual, bias uint32, up, down bool) {
	var u, dn uint32
	if up {
		u = 1
	}
	if down {
		dn = 1
	}
	if c.fast {
		if w != 0 || c.depth != 1 {
			panic("wan: a fast convolution is run whole")
		}
		v.k.WanConv(r, c.w[0], vk.K2WanConv{Outputs: c.outs, Inputs: c.ins, H: h, W: wd, Taps: c.taps, Depth: 1, KStride: c.row,
			X0: x, Y: y, Bias: bias, Residual: residual, Up: u, Down: dn})
		v.timeline.Stamp(r, fmt.Sprintf("conv %d>%d %dx%d", c.ins, c.outs, h, wd))
		return
	}
	v.k.Conv(r, c.w[w], vk.K2Conv{Outputs: c.outs, Inputs: c.ins, H: h, W: wd, Taps: c.taps, KStride: c.row,
		X: x, Y: y, Bias: bias, Residual: residual, Up: u, Down: dn})
	v.timeline.Stamp(r, fmt.Sprintf("conv %d>%d %dx%d", c.ins, c.outs, h, wd))
}

// causal records a convolution at one frame: in is its input frame, out its
// answer, skip a frame added to it (vk.K2None for none). A causal one reads
// its two frames of history and then keeps in as its newest.
func (v *VAE) causal(r *vk.Recorder, c *vconv, h, w, in, out, skip uint32) {
	if c.depth == 1 {
		v.conv2d(r, c, 0, h, w, in, out, skip, c.bias, false, false)
		return
	}
	n := c.ins * c.plane
	v.k.FromSide(r, c.side, 0, v.stage[0], n)
	v.k.FromSide(r, c.side, n, v.stage[1], n)
	v.k.SideToSide(r, c.side, 0, c.side, n, n)
	v.k.ToSide(r, c.side, n, in, n)
	v.timeline.Stamp(r, "history copies")
	if c.fast {
		v.k.WanConv(r, c.w[0], vk.K2WanConv{Outputs: c.outs, Inputs: c.ins, H: h, W: w, Taps: c.taps, Depth: 3, KStride: c.row,
			X0: v.stage[0], X1: v.stage[1], X2: in, Y: out, Bias: c.bias, Residual: skip})
		v.timeline.Stamp(r, fmt.Sprintf("conv %d>%d %dx%d", c.ins, c.outs, h, w))
		return
	}
	v.conv2d(r, c, 0, h, w, v.stage[0], out, skip, vk.K2None, false, false)
	v.conv2d(r, c, 1, h, w, v.stage[1], out, out, vk.K2None, false, false)
	v.conv2d(r, c, 2, h, w, in, out, out, c.bias, false, false)
}

// keep records only the history's update, for a time convolution that does
// not answer at this frame.
func (v *VAE) keep(r *vk.Recorder, c *vconv, in uint32) {
	n := c.ins * c.plane
	v.k.SideToSide(r, c.side, 0, c.side, n, n)
	v.k.ToSide(r, c.side, n, in, n)
}

func (v *VAE) norm(r *vk.Recorder, src, dst, c, h, w, gamma uint32, silu bool) {
	var s uint32
	if silu {
		s = 1
	}
	v.k.Pix(r, vk.K2Pix{Src: src, Dst: dst, C: c, H: h, W: w, Gamma: gamma, SiLU: s, Op: vk.K2ChanNorm})
	v.timeline.Stamp(r, "norm")
}

// residual records a residual block on the frame in b[0]; the returned order
// says which buffer holds its answer.
func (v *VAE) residual(r *vk.Recorder, b [3]uint32, rb vres, h, w uint32) [3]uint32 {
	x, t, u := b[0], b[1], b[2]
	v.norm(r, x, t, rb.ins, h, w, rb.g0, true)
	v.causal(r, rb.c2, h, w, t, u, vk.K2None)
	v.norm(r, u, u, rb.outs, h, w, rb.g3, true)
	if rb.shortcut == nil {
		v.causal(r, rb.c6, h, w, u, x, x)
		return b
	}
	v.causal(r, rb.shortcut, h, w, x, t, vk.K2None)
	v.causal(r, rb.c6, h, w, u, t, t)
	return [3]uint32{t, x, u}
}

// attention records the middle's attention over one frame, in b[0].
func (v *VAE) attention(r *vk.Recorder, b [3]uint32, at vattn, h, w uint32) {
	x, t, u := b[0], b[1], b[2]
	P := h * w
	v.norm(r, x, t, 384, h, w, at.gamma, false)
	v.conv2d(r, at.qkv, 0, h, w, t, u, vk.K2None, at.qkv.bias, false, false)
	q, k, val, o := v.attn, v.attn+384*P, v.attn+2*384*P, v.attn+3*384*P
	for i, dst := range []uint32{q, k, val} {
		v.k.Pix(r, vk.K2Pix{Src: u + uint32(i)*384*P, Dst: dst, C: 384, H: h, W: w, Op: vk.K2ToTokens})
	}
	v.k.Attn(r, vk.K2Attn{Q: q, QStride: 384, K: k, KStride: 384, V: val, VStride: 384, O: o, OStride: 384,
		Queries: P, Keys: P, Group: 1, Scale: float32(1 / math.Sqrt(384)), Heads: 1, Seqs: 1, HeadDim: 384})
	v.k.Pix(r, vk.K2Pix{Src: o, Dst: u, C: 384, H: h, W: w, Op: vk.K2ToPlanes, Residual: vk.K2None})
	v.conv2d(r, at.proj, 0, h, w, u, x, x, at.proj.bias, false, false)
}

func (v *VAE) program(key string, record func(r *vk.Recorder)) (*vk.Program, error) {
	if p, ok := v.programs[key]; ok {
		return p, nil
	}
	start := time.Now()
	p, err := v.k.Compile(record)
	if err != nil {
		return nil, err
	}
	if v.times != nil {
		v.times["compile"] += time.Since(start)
	}
	v.programs[key] = p
	return p, nil
}

func (v *VAE) run(key string, record func(r *vk.Recorder)) error {
	p, err := v.program(key, record)
	if err != nil {
		return err
	}
	start := time.Now()
	err = p.Run()
	if v.times != nil {
		v.times[strings.TrimRight(key, "0123456789x/")] += time.Since(start)
	}
	return err
}

func (v *VAE) decoderConvs() []*vconv {
	var cs []*vconv
	add := func(x any) {
		switch x := x.(type) {
		case vres:
			cs = append(cs, x.c2, x.c6)
		case *vconv:
			cs = append(cs, x)
		}
	}
	add(v.dConv1)
	add(v.dMid0)
	add(v.dMid2)
	for _, u := range v.dUps {
		add(u)
	}
	add(v.dTime3)
	add(v.dTime7)
	add(v.dHead)
	return cs
}

func (v *VAE) encoderConvs() []*vconv {
	var cs []*vconv
	add := func(x any) {
		switch x := x.(type) {
		case vres:
			cs = append(cs, x.c2, x.c6)
		case *vconv:
			cs = append(cs, x)
		}
	}
	add(v.eConv1)
	for _, d := range v.eDowns {
		add(d)
	}
	add(v.eTime5)
	add(v.eTime8)
	add(v.eMid0)
	add(v.eMid2)
	add(v.eHead)
	return cs
}

// Decode turns a latent of 16 × T × h × w (raw, process_latent_out applied)
// into 1 + 4(T - 1) frames of 8h × 8w, RGB in [0, 1], three floats a pixel,
// each frame handed to emit as it is made.
func (v *VAE) Decode(latent []float32, T, h, w int, emit func(i int, rgb []float32) error) error {
	return v.decode(latent, T, h, w, true, emit)
}

// decode is Decode, the frames left unclamped when clamp is false, as the
// wrapper's VAE leaves them (InfiniteTalk encodes them again as they are).
func (v *VAE) decode(latent []float32, T, h, w int, clamp bool, emit func(i int, rgb []float32) error) error {
	if 64*h*w > v.h*v.w {
		return fmt.Errorf("wan: a latent of %d × %d is past the frames the VAE was opened for", w, h)
	}
	if len(latent) != vaeZ*T*h*w {
		return fmt.Errorf("wan: %d values for a latent of 16 × %d × %d × %d", len(latent), T, h, w)
	}
	if err := v.history(v.decoderConvs()...); err != nil {
		return err
	}
	H, W := uint32(h), uint32(w)
	L := H * W
	size := fmt.Sprintf("%dx%d", h, w)
	frame := make([]float32, vaeZ*h*w)
	n := 0
	out := func(src uint32) error {
		P := 64 * h * w
		planes, err := v.k.Read(int(src), 3*P)
		if err != nil {
			return err
		}
		rgb := make([]float32, 3*P)
		for i := 0; i < P; i++ {
			for c := 0; c < 3; c++ {
				x := (planes[c*P+i] + 1) / 2
				if clamp {
					x = min(max(x, 0), 1)
				}
				rgb[3*i+c] = x
			}
		}
		err = emit(n, rgb)
		n++
		return err
	}
	// The top two levels, from one of the second upsampler's frames, into
	// topOut.
	levelCD := func(r *vk.Recorder, src uint32) {
		b := v.bufs
		h, w := 4*H, 4*W
		v.conv2d(r, v.dUps[7].(*vconv), 0, h, w, src, b[0], vk.K2None, v.dUps[7].(*vconv).bias, true, false)
		for i := 8; i < 11; i++ {
			b = v.residual(r, b, v.dUps[i].(vres), h, w)
		}
		h, w = 8*H, 8*W
		v.conv2d(r, v.dUps[11].(*vconv), 0, h, w, b[0], b[1], vk.K2None, v.dUps[11].(*vconv).bias, true, false)
		b = [3]uint32{b[1], b[0], b[2]}
		for i := 12; i < 15; i++ {
			b = v.residual(r, b, v.dUps[i].(vres), h, w)
		}
		v.norm(r, b[0], b[1], 96, h, w, v.dHeadGamma, true)
		v.causal(r, v.dHead, h, w, b[1], b[2], vk.K2None)
	}
	// The second level, from one of the first upsampler's frames, into outB.
	levelB := func(r *vk.Recorder, src uint32, first bool) {
		b := v.bufs
		h, w := 2*H, 2*W
		v.conv2d(r, v.dUps[3].(*vconv), 0, h, w, src, b[0], vk.K2None, v.dUps[3].(*vconv).bias, true, false)
		for i := 4; i < 7; i++ {
			b = v.residual(r, b, v.dUps[i].(vres), h, w)
		}
		if first {
			v.k.CopyStrided(r, v.outB, 0, b[0], 0, 384*h*w, 1)
			return
		}
		v.causal(r, v.dTime7, h, w, b[0], v.outB, vk.K2None)
	}
	for t := 0; t < T; t++ {
		for c := 0; c < vaeZ; c++ {
			copy(frame[c*h*w:(c+1)*h*w], latent[(c*T+t)*h*w:(c*T+t+1)*h*w])
		}
		if err := v.k.Write(int(v.bufs[0]), frame); err != nil {
			return err
		}
		first := t == 0
		key := "dA" + size
		if first {
			key += "first"
		}
		if err := v.run(key, func(r *vk.Recorder) {
			b := v.bufs
			v.conv2d(r, v.dConv2, 0, H, W, b[0], b[1], vk.K2None, v.dConv2.bias, false, false)
			v.causal(r, v.dConv1, H, W, b[1], b[0], vk.K2None)
			b = v.residual(r, b, v.dMid0, H, W)
			v.attention(r, b, v.dAttn, H, W)
			b = v.residual(r, b, v.dMid2, H, W)
			for i := 0; i < 3; i++ {
				b = v.residual(r, b, v.dUps[i].(vres), H, W)
			}
			if first {
				v.k.CopyStrided(r, v.outA, 0, b[0], 0, 384*L, 1)
				return
			}
			v.causal(r, v.dTime3, H, W, b[0], v.outA, vk.K2None)
		}); err != nil {
			return err
		}
		framesA := 2
		if first {
			framesA = 1
		}
		for a := 0; a < framesA; a++ {
			srcA := v.outA + uint32(a)*384*L
			keyB := fmt.Sprintf("dB%s/%d", size, a)
			if first {
				keyB += "first"
			}
			if err := v.run(keyB, func(r *vk.Recorder) { levelB(r, srcA, first) }); err != nil {
				return err
			}
			framesB := 2
			if first {
				framesB = 1
			}
			for b := 0; b < framesB; b++ {
				srcB := v.outB + uint32(b)*384*4*L
				keyCD := fmt.Sprintf("dCD%s/%d", size, b)
				if err := v.run(keyCD, func(r *vk.Recorder) { levelCD(r, srcB) }); err != nil {
					return err
				}
				if err := out(v.topOut()); err != nil {
					return err
				}
			}
		}
	}
	return nil
}

// topOut is the buffer the decoder's last level leaves its frame in: the
// residual blocks' buffer turns are fixed, so a dry walk finds it.
func (v *VAE) topOut() uint32 {
	b := v.bufs
	turn := func(rb vres) {
		if rb.shortcut != nil {
			b = [3]uint32{b[1], b[0], b[2]}
		}
	}
	for i := 8; i < 11; i++ {
		turn(v.dUps[i].(vres))
	}
	b = [3]uint32{b[1], b[0], b[2]}
	for i := 12; i < 15; i++ {
		turn(v.dUps[i].(vres))
	}
	return b[2]
}

// Encode turns frames of height × width, RGB in [0, 1] three floats a pixel
// (1 + 4k of them), into the latent's raw mean: 16 × (1 + k) × height/8 ×
// width/8, channel-major.
func (v *VAE) Encode(frames [][]float32, height, width int) ([]float32, error) {
	F := len(frames)
	if F == 0 || (F-1)%4 != 0 {
		return nil, fmt.Errorf("wan: %d frames to encode, want 1 + 4k", F)
	}
	if height*width > v.h*v.w || height%16 != 0 || width%16 != 0 {
		return nil, fmt.Errorf("wan: frames of %d × %d, not what the VAE was opened for", width, height)
	}
	if err := v.history(v.encoderConvs()...); err != nil {
		return nil, err
	}
	H, W := uint32(height), uint32(width)
	P := H * W
	size := fmt.Sprintf("%dx%d", height, width)
	T := 1 + (F-1)/4
	lh, lw := height/8, width/8
	latent := make([]float32, vaeZ*T*lh*lw)
	planes := make([]float32, 3*P)
	n2, n3, nOut := 0, 0, 0 // frames seen by the two time downsamplers, latents made
	// The last level: two residual blocks, the middle and the head, into a
	// latent frame.
	levelE4 := func(r *vk.Recorder, src uint32) {
		b := v.bufs
		h, w := H/8, W/8
		v.k.CopyStrided(r, b[0], 0, src, 0, 384*h*w, 1)
		b = v.residual(r, b, v.eDowns[9].(vres), h, w)
		b = v.residual(r, b, v.eDowns[10].(vres), h, w)
		b = v.residual(r, b, v.eMid0, h, w)
		v.attention(r, b, v.eAttn, h, w)
		b = v.residual(r, b, v.eMid2, h, w)
		v.norm(r, b[0], b[1], 384, h, w, v.eHeadGamma, true)
		v.causal(r, v.eHead, h, w, b[1], b[2], vk.K2None)
		v.conv2d(r, v.eOut, 0, h, w, b[2], v.hand[2], vk.K2None, v.eOut.bias, false, false)
	}
	emit := func() error {
		if err := v.run("e4"+size, func(r *vk.Recorder) { levelE4(r, v.hand[1]) }); err != nil {
			return err
		}
		L := lh * lw
		mu, err := v.k.Read(int(v.hand[2]), vaeZ*L)
		if err != nil {
			return err
		}
		for c := 0; c < vaeZ; c++ {
			copy(latent[(c*T+nOut)*L:(c*T+nOut+1)*L], mu[c*L:(c+1)*L])
		}
		nOut++
		return nil
	}
	same := 0 // frames in a row equal to the one before
	for f := 0; f < F; f++ {
		if f > 0 && sameFrame(frames[f], frames[f-1]) {
			same++
		} else {
			same = 0
		}
		// Full size to a quarter, and the first downsampler in time.
		mode := "emit"
		switch {
		case n2 == 0:
			mode = "first"
		case n2%2 == 1:
			mode = "keep"
		}
		n2++
		// The first two levels look back a bounded number of frames: past
		// steadyFrames equal ones, every one of their histories holds what
		// this frame would put there and their answer is the one already
		// handed on, to the bit. A conditioning video is one frame then
		// grey ones.
		steady := same >= steadyFrames && !noSteady
		if !steady {
			for i := 0; i < int(P); i++ {
				for c := 0; c < 3; c++ {
					planes[c*int(P)+i] = 2*frames[f][3*i+c] - 1
				}
			}
			if err := v.k.Write(int(v.inE), planes); err != nil {
				return nil, err
			}
		}
		if steady {
			// Nothing to run.
		} else if err := v.run("e12"+size+mode, func(r *vk.Recorder) {
			b := v.bufs
			v.causal(r, v.eConv1, H, W, v.inE, b[0], vk.K2None)
			b = v.residual(r, b, v.eDowns[0].(vres), H, W)
			b = v.residual(r, b, v.eDowns[1].(vres), H, W)
			h, w := H/2, W/2
			v.conv2d(r, v.eDowns[2].(*vconv), 0, h, w, b[0], b[1], vk.K2None, v.eDowns[2].(*vconv).bias, false, true)
			b = [3]uint32{b[1], b[0], b[2]}
			b = v.residual(r, b, v.eDowns[3].(vres), h, w)
			b = v.residual(r, b, v.eDowns[4].(vres), h, w)
			h, w = H/4, W/4
			v.conv2d(r, v.eDowns[5].(*vconv), 0, h, w, b[0], b[1], vk.K2None, v.eDowns[5].(*vconv).bias, false, true)
			switch mode {
			case "first":
				v.keep(r, v.eTime5, b[1])
				v.k.CopyStrided(r, v.hand[0], 0, b[1], 0, 192*h*w, 1)
			case "keep":
				v.keep(r, v.eTime5, b[1])
			default:
				v.causal(r, v.eTime5, h, w, b[1], v.hand[0], vk.K2None)
			}
		}); err != nil {
			return nil, err
		}
		if mode == "keep" {
			continue
		}
		// A quarter to an eighth, and the second downsampler in time.
		mode3 := "emit"
		switch {
		case n3 == 0:
			mode3 = "first"
		case n3%2 == 1:
			mode3 = "keep"
		}
		n3++
		if err := v.run("e3"+size+mode3, func(r *vk.Recorder) {
			b := v.bufs
			h, w := H/4, W/4
			v.k.CopyStrided(r, b[0], 0, v.hand[0], 0, 192*h*w, 1)
			b = v.residual(r, b, v.eDowns[6].(vres), h, w)
			b = v.residual(r, b, v.eDowns[7].(vres), h, w)
			h, w = H/8, W/8
			v.conv2d(r, v.eDowns[8].(*vconv), 0, h, w, b[0], b[1], vk.K2None, v.eDowns[8].(*vconv).bias, false, true)
			switch mode3 {
			case "first":
				v.keep(r, v.eTime8, b[1])
				v.k.CopyStrided(r, v.hand[1], 0, b[1], 0, 384*h*w, 1)
			case "keep":
				v.keep(r, v.eTime8, b[1])
			default:
				v.causal(r, v.eTime8, h, w, b[1], v.hand[1], vk.K2None)
			}
		}); err != nil {
			return nil, err
		}
		if mode3 == "keep" {
			continue
		}
		if err := emit(); err != nil {
			return nil, err
		}
	}
	if nOut != T {
		return nil, fmt.Errorf("wan: encoded %d latent frames, want %d", nOut, T)
	}
	return latent, nil
}

// steadyFrames is how many equal frames in a row the encoder's first two
// levels need before their answer stops changing. Counting their causal
// convolutions (nine, two frames back each) and the time downsampler's two
// gives 21, and 21 is not enough: TestVAESteadyFramesExact finds the latent
// changed at 21 and the same to the bit from 24. The count misses something;
// 26 leaves room.
const steadyFrames = 26

// noSteady turns the skipping off, for the test that it changes nothing.
var noSteady bool

// sameFrame says whether two frames hold the same values.
func sameFrame(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	if len(a) > 0 && &a[0] == &b[0] {
		return true
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// Trim gives the VAE's working memory and histories back to the card.
func (v *VAE) Trim() {
	for _, p := range v.programs {
		p.Close()
	}
	v.programs = map[string]*vk.Program{}
	for _, c := range v.convs {
		if c.side != nil {
			c.side.Close()
			c.side = nil
		}
	}
	if v.k != nil {
		v.k.FreeArena()
	}
}

// Close frees the card and the checkpoint.
func (v *VAE) Close() {
	if v.k != nil {
		v.Trim()
		v.k.Close()
		v.k = nil
	}
	if v.ck != nil {
		v.ck.close()
		v.ck = nil
	}
}
