package qwen3tts

// The heavy end of the decoder on the card: the convolution from the
// upsampler's 1024 channels to 1536, the four blocks that climb from 50 Hz to
// 24 kHz through SnakeBeta, and the last convolution. It is nine tenths of the
// decoder's arithmetic — two billion multiply-adds a frame — and on eight
// cores it alone was slower than speech.
//
// It runs on the Krea 2 machine the way yue2's Oobleck decoder does, whose
// blocks these are, but causal: every convolution padded on the left only and
// every transposed one cut on the right. Rather than keep every layer's state
// on the card, each call decodes the frames it was given behind the last
// receptiveSteps steps of the latent it already saw, and keeps only the new
// samples: the stack's receptive field is nineteen steps of the latent, so
// with twenty-four of context the new samples are what one long decode would
// have given, up to the fp16 of the weights.

import (
	"fmt"
	"math"
	"unsafe"

	"github.com/ThiraSoft/golem/nn"
	"github.com/ThiraSoft/golem/vk"
)

// receptiveSteps is the context each call decodes behind its new steps, in
// steps of the 50 Hz latent.
const receptiveSteps = 24

// maxCardSteps bounds one call: context plus new steps.
const maxCardSteps = receptiveSteps + 4*16

type cardConv struct {
	w               int
	outputs, inputs uint32
	bias            uint32
}

type cardRes struct {
	dil                uint32
	s1a, s1b, s2a, s2b uint32
	conv7, conv1       cardConv
}

type cardBlock struct {
	in, out, rate uint32
	sa, sb        uint32
	up            cardConv // rows oc*K + k of in halves
	res           [3]cardRes
}

// cardDecoder is the stack on one device.
type cardDecoder struct {
	d      *vk.Device
	k      *vk.K2
	inConv cardConv
	blocks [4]cardBlock
	fa, fb uint32
	out    cardConv
	// The arena: the latent, two rooms the stages take turns in, the
	// products' fp16 operand.
	in, a, b, x uint32
	progs       map[int]*vk.Program
}

func narrow(f float32) uint16 { return nn.FloatToHalf(f) }

func cardLengths(steps int) [5]int {
	l := [5]int{steps}
	for i, r := range decRates {
		l[i+1] = l[i] * r
	}
	return l
}

func newCardDecoder(dec *Decoder) (*cardDecoder, error) {
	d, err := vk.Open()
	if err != nil {
		return nil, err
	}
	c := &cardDecoder{d: d, progs: map[int]*vk.Program{}}
	fail := func(err error) (*cardDecoder, error) {
		c.Close()
		return nil, fmt.Errorf("qwen3tts: the decoder on the card: %w", err)
	}
	// The rooms, for the longest call.
	l := cardLengths(maxCardSteps)
	rooms := [2]int{decLatent * l[0], 0}
	x := decLatent * 7 * l[0] / 2
	for i := range dec.blocks {
		b := &dec.blocks[i]
		src, dst := i%2, 1-i%2
		col := l[i] * b.out * 2 * b.rate
		next := b.out * l[i+1]
		rooms[src] = max(rooms[src], col, next, b.in*l[i])
		rooms[dst] = max(rooms[dst], next)
		x = max(x, (b.in*l[i]+1)/2, 7*next/2)
	}
	rooms[1] = max(rooms[1], l[4]) // the audio, in b after the last block wrote a
	at := 0
	room := func(n int) uint32 {
		o := at
		at += (n + 63) / 64 * 64
		return uint32(o)
	}
	c.in, c.a, c.b, c.x = room(decLatent*l[0]), room(rooms[0]), room(rooms[1]), room(x)

	var params []float32
	param := func(p []float32) uint32 {
		o := uint32(len(params))
		params = append(params, p...)
		return o
	}
	c.inConv.bias = param(dec.inConv.Bias)
	for i := range dec.blocks {
		b, cb := &dec.blocks[i], &c.blocks[i]
		cb.in, cb.out, cb.rate = uint32(b.in), uint32(b.out), uint32(b.rate)
		cb.sa, cb.sb = param(b.act.alpha), param(b.act.invBeta)
		cb.up.bias = param(b.up.Bias)
		for r := range b.res {
			ru, cr := &b.res[r], &cb.res[r]
			cr.dil = uint32(ru.conv1.Dilation)
			cr.s1a, cr.s1b = param(ru.act1.alpha), param(ru.act1.invBeta)
			cr.s2a, cr.s2b = param(ru.act2.alpha), param(ru.act2.invBeta)
			cr.conv7.bias = param(ru.conv1.Bias)
			cr.conv1.bias = param(ru.conv2.Bias)
		}
	}
	c.fa, c.fb = param(dec.outAct.alpha), param(dec.outAct.invBeta)
	c.out.bias = param(dec.outConv.Bias)

	if c.k, err = vk.NewK2(d, at, params); err != nil {
		return fail(err)
	}
	upload := func(cc *cardConv, rows, inputs int, value func(row, i int) float32) error {
		cc.outputs, cc.inputs = uint32(rows), uint32(inputs)
		cc.w, err = c.k.AddWeightRows(rows, 2*inputs, func(dst []byte, first, n int) {
			out := unsafe.Slice((*uint16)(unsafe.Pointer(&dst[0])), len(dst)/2)
			nn.InParallel(n, n*inputs, func(lo, hi int) {
				for r := lo; r < hi; r++ {
					row := out[r*inputs : (r+1)*inputs]
					for i := range row {
						row[i] = narrow(value(first+r, i))
					}
				}
			})
		})
		return err
	}
	// A convolution's [oc][ic][k] is already rows of ic*K + k, the operand's
	// order.
	plain := func(cc *cardConv, w []float32, oc int) error {
		n := len(w) / oc
		return upload(cc, oc, n, func(r, i int) float32 { return w[r*n+i] })
	}
	if err := plain(&c.inConv, dec.inConv.Weights, decDim); err != nil {
		return fail(err)
	}
	for i := range dec.blocks {
		b, cb := &dec.blocks[i], &c.blocks[i]
		ic, okk := b.in, b.out*2*b.rate
		// A transposed convolution's [ic][oc][k]: row oc*K + k of the product
		// is column ic's oc*K + k.
		w := b.up.Weights
		if err := upload(&cb.up, okk, ic, func(r, i int) float32 { return w[i*okk+r] }); err != nil {
			return fail(err)
		}
		for r := range b.res {
			if err := plain(&cb.res[r].conv7, b.res[r].conv1.Weights, b.out); err != nil {
				return fail(err)
			}
			if err := plain(&cb.res[r].conv1, b.res[r].conv2.Weights, b.out); err != nil {
				return fail(err)
			}
		}
	}
	if err := plain(&c.out, dec.outConv.Weights, 1); err != nil {
		return fail(err)
	}
	return c, nil
}

// conv records a causal convolution of cc over src, [t][ic], into dst,
// [t][oc], through the snake (sa, sb) unless sa is vk.K2None.
func (c *cardDecoder) conv(r *vk.Recorder, cc cardConv, src, dst, t, taps, dil, sa, sb, mode uint32) {
	ic := cc.inputs / taps
	c.k.Yue2Im2Col(r, vk.K2Yue2Im2Col{Src: src, Dst: 2 * c.x, DstStride: cc.inputs, T: t, IC: ic,
		K: taps, Dil: dil, Pad: (taps - 1) * dil, SnakeA: sa, SnakeB: sb, Halves: 1})
	c.k.MM(r, cc.w, false, vk.K2MM{Outputs: cc.outputs, Inputs: cc.inputs, Cols: t,
		X: 2 * c.x, XStride: cc.inputs, Y: dst, YStride: cc.outputs, Bias: cc.bias, Scale: 1,
		Mode: mode, XHalves: 1})
}

// record is the stack over steps of latent at c.in, [t][1024], to the
// samples at c.b.
func (c *cardDecoder) record(r *vk.Recorder, steps int) { c.recordTo(r, steps, 5) }

// recordTo stops after `blocks` blocks (0 to 4), or goes to the samples at 5.
// Block i writes b for even i, a for odd: the last one writes a.
func (c *cardDecoder) recordTo(r *vk.Recorder, steps, blocks int) {
	l := cardLengths(steps)
	c.conv(r, c.inConv, c.in, c.a, uint32(steps), 7, 1, vk.K2None, vk.K2None, vk.K2Store)
	rooms := [2]uint32{c.a, c.b}
	for i := range c.blocks[:min(blocks, 4)] {
		b := &c.blocks[i]
		src, dst := rooms[i%2], rooms[1-i%2]
		tin, tout := uint32(l[i]), uint32(l[i+1])
		// The snake alone, then the product into the input's room, which the
		// snake has finished with, then the gather, cut on the right.
		c.k.Yue2Im2Col(r, vk.K2Yue2Im2Col{Src: src, Dst: 2 * c.x, DstStride: b.in, T: tin, IC: b.in,
			K: 1, Dil: 1, SnakeA: b.sa, SnakeB: b.sb, Halves: 1})
		c.k.MM(r, b.up.w, false, vk.K2MM{Outputs: b.up.outputs, Inputs: b.in, Cols: tin,
			X: 2 * c.x, XStride: b.in, Y: src, YStride: b.up.outputs, Bias: vk.K2None, Scale: 1,
			Mode: vk.K2Store, XHalves: 1})
		c.k.Yue2Col2Im(r, vk.K2Yue2Col2Im{Col: src, Dst: dst, TIn: tin, TOut: tout, OC: b.out,
			K: 2 * b.rate, Stride: b.rate, Pad: 0, Bias: b.up.bias})
		for j := range b.res {
			ru := &b.res[j]
			c.conv(r, ru.conv7, dst, src, tout, 7, ru.dil, ru.s1a, ru.s1b, vk.K2Store)
			c.conv(r, ru.conv1, src, dst, tout, 1, 1, ru.s2a, ru.s2b, vk.K2Add)
		}
	}
	if blocks < 5 {
		return
	}
	// The last block wrote a; the snake and the last convolution to b.
	c.conv(r, c.out, c.a, c.b, uint32(l[4]), 7, 1, c.fa, c.fb, vk.K2Store)
}

// run decodes steps of latent, time-major, and returns their samples,
// unclamped.
func (c *cardDecoder) run(latent []float32, steps int) ([]float32, error) {
	if steps > maxCardSteps {
		return nil, fmt.Errorf("qwen3tts: %d steps on a card decoder built for %d", steps, maxCardSteps)
	}
	p, ok := c.progs[steps]
	if !ok {
		var err error
		if p, err = c.k.Compile(func(r *vk.Recorder) { c.record(r, steps) }); err != nil {
			return nil, err
		}
		c.progs[steps] = p
	}
	if err := c.k.Write(int(c.in), latent[:decLatent*steps]); err != nil {
		return nil, err
	}
	if err := p.Run(); err != nil {
		return nil, err
	}
	return c.k.Read(int(c.b), cardLengths(steps)[4])
}

func (c *cardDecoder) Close() {
	for s, p := range c.progs {
		p.Close()
		delete(c.progs, s)
	}
	if c.k != nil {
		c.k.Close()
		c.k = nil
	}
	if c.d != nil {
		c.d.Close()
		c.d = nil
	}
}

var _ = math.Abs
