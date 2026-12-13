package krea2

// The VAE's encoder, for a single frame: what ComfyUI's VAEEncode does with
// a picture (comfy/ldm/wan/vae.py, Encoder3d, then conv1 and the mean).
//
// As in the decoder, one frame makes it a 2D network: each causal 3D
// convolution sees only its kernel's last slice in time, and the two
// downsamplers in time pass a first frame through without their time
// convolution, which is all a picture is. What is left is the decoder's
// pieces again and three convolutions of stride two.
//
// It runs in the decoder's three buffers. Its weights, near a hundred
// megabytes, go to the card the first time a picture is encoded, so that a
// pipeline that only draws from text does not hold them.

import (
	"fmt"

	"github.com/ThiraSoft/golem/vk"
)

type vaeEncoder struct {
	conv1     vaeConv
	downs     []any // vaeRes or *vaeConv (a downsampler's convolution)
	middle    [2]vaeRes
	attnGamma uint32
	qkv, proj vaeConv
	headGamma uint32
	head, out vaeConv
}

// declareEncoder checks the encoder's shapes and gathers its norms and
// biases, with OpenVAE's helpers.
func (v *VAE) declareEncoder(conv func(pre string, outs, ins, taps int) vaeConv,
	res func(pre string, ins, outs int) vaeRes, gamma func(name string, n int) uint32) {
	e := &v.enc
	e.conv1 = conv("encoder.conv1", vaeDim, 3, 9)
	// Three stages of two residual blocks, each followed by a convolution
	// of stride two, then two blocks at the latent's size.
	plan := []struct {
		res       bool
		ins, outs int
	}{
		{true, 96, 96}, {true, 96, 96}, {false, 96, 96},
		{true, 96, 192}, {true, 192, 192}, {false, 192, 192},
		{true, 192, 384}, {true, 384, 384}, {false, 384, 384},
		{true, 384, 384}, {true, 384, 384},
	}
	for i, d := range plan {
		pre := fmt.Sprintf("encoder.downsamples.%d", i)
		if d.res {
			e.downs = append(e.downs, res(pre, d.ins, d.outs))
		} else {
			c := conv(pre+".resample.1", d.outs, d.ins, 9)
			e.downs = append(e.downs, &c)
		}
	}
	e.middle[0] = res("encoder.middle.0", 384, 384)
	e.attnGamma = gamma("encoder.middle.1.norm.gamma", 384)
	e.qkv = conv("encoder.middle.1.to_qkv", 3*384, 384, 1)
	e.proj = conv("encoder.middle.1.proj", 384, 384, 1)
	e.middle[1] = res("encoder.middle.2", 384, 384)
	e.headGamma = gamma("encoder.head.0.gamma", 384)
	e.head = conv("encoder.head.2", 2*16, 384, 9)
	e.out = conv("conv1", 2*16, 2*16, 1)
}

func (v *VAE) uploadEncoder() error {
	if v.encUploaded {
		return nil
	}
	e := &v.enc
	res := func(r *vaeRes) error {
		for _, c := range []*vaeConv{&r.c2, &r.c6, r.shortcut} {
			if c == nil {
				continue
			}
			if err := v.uploadConv(c, c.name); err != nil {
				return err
			}
		}
		return nil
	}
	for _, c := range []*vaeConv{&e.conv1, &e.qkv, &e.proj, &e.head, &e.out} {
		if err := v.uploadConv(c, c.name); err != nil {
			return err
		}
	}
	for i := range e.middle {
		if err := res(&e.middle[i]); err != nil {
			return err
		}
	}
	for i, d := range e.downs {
		switch d := d.(type) {
		case vaeRes:
			if err := res(&d); err != nil {
				return err
			}
			e.downs[i] = d
		case *vaeConv:
			if err := v.uploadConv(d, d.name); err != nil {
				return err
			}
		}
	}
	v.encUploaded = true
	return nil
}

// encodeProgram records an encode to a latent of h × w; the picture's three
// planes go in bufs[0].
func (v *VAE) encodeProgram(h, w int) (vaeProgram, error) {
	key := [2]int{h, w}
	if p, ok := v.encPrograms[key]; ok {
		return p, nil
	}
	e := &v.enc
	var out uint32
	H, W := uint32(8*h), uint32(8*w)
	p, err := v.k.Compile(func(r *vk.Recorder) {
		b := v.bufs
		v.conv(r, e.conv1, H, W, b[0], b[1], vk.K2None, false)
		b = [3]uint32{b[1], b[0], b[2]}
		for _, d := range e.downs {
			switch d := d.(type) {
			case vaeRes:
				b = v.residual(r, b, d, H, W)
			case *vaeConv:
				H, W = H/2, W/2
				v.convDown(r, *d, H, W, b[0], b[1])
				b = [3]uint32{b[1], b[0], b[2]}
			}
		}
		b = v.residual(r, b, e.middle[0], H, W)
		v.attention(r, b, e.attnGamma, e.qkv, e.proj, H, W)
		b = v.residual(r, b, e.middle[1], H, W)
		v.norm(r, b[0], b[1], 384, H, W, e.headGamma, true)
		v.conv(r, e.head, H, W, b[1], b[2], vk.K2None, false)
		v.conv(r, e.out, H, W, b[2], b[0], vk.K2None, false)
		out = b[0]
	})
	if err != nil {
		return vaeProgram{}, err
	}
	v.encPrograms[key] = vaeProgram{p, out}
	return v.encPrograms[key], nil
}

// Encode is ComfyUI's VAEEncode of a picture of 8h × 8w, RGB in [0, 1] three
// floats a pixel row by row: the latent's mean, 16 × h × w channel-major, as
// the encoder gives it (process_latent_in not applied).
func (v *VAE) Encode(rgb []float32, h, w int) ([]float32, error) {
	px := 64 * h * w
	if len(rgb) != 3*px {
		return nil, fmt.Errorf("krea2: a picture of %d floats for %d × %d", len(rgb), 8*w, 8*h)
	}
	if h*w > v.maxLatentPix {
		return nil, fmt.Errorf("krea2: a picture of %d × %d is past the %d latent pixels the VAE was opened for", 8*w, 8*h, v.maxLatentPix)
	}
	if h%2 != 0 || w%2 != 0 {
		return nil, fmt.Errorf("krea2: a picture of %d × %d: the encoder takes sides of multiples of 16", 8*w, 8*h)
	}
	if v.encErr != nil {
		return nil, v.encErr
	}
	if err := v.uploadEncoder(); err != nil {
		return nil, err
	}
	p, err := v.encodeProgram(h, w)
	if err != nil {
		return nil, err
	}
	// process_input: [0, 1] to [-1, 1], planes.
	planes := make([]float32, 3*px)
	for i := 0; i < px; i++ {
		for c := 0; c < 3; c++ {
			planes[c*px+i] = 2*rgb[3*i+c] - 1
		}
	}
	if err := v.k.Write(int(v.bufs[0]), planes); err != nil {
		return nil, err
	}
	if err := p.p.Run(); err != nil {
		return nil, err
	}
	// The mean is the first sixteen of the thirty-two channels.
	return v.k.Read(int(p.out), 16*h*w)
}
