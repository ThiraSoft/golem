package face

import (
	"fmt"
	"image"
	"image/color"

	"github.com/ThiraSoft/golem/tha3"
)

// THA3Options are how a THA3 poser finishes its frames.
type THA3Options struct {
	Vulkan bool
	// Scale makes the frames this many times larger than THA3 draws them,
	// from the larger picture when one is given, else from the picture
	// resized (1 to 4).
	Scale      int
	Sharpen    float32 // tha3.Poser.SetSharpen
	EyeTone    float32 // tha3.Poser.SetEyeTone
	EyeUpscale float32 // tha3.Poser.SetEyeUpscale, when the upscaler's weights are there
	Background color.RGBA
}

// FrameView is the part of the 512x512 picture the frames show. On the THA3
// template the head sits in the box from (192, 64) to (320, 192) and a
// character drawn for it ends at the shoulders around y 256, so the view
// closes on that line: the character rises from the bottom edge instead of
// floating mid-frame.
var FrameView = image.Rect(144, 32, 368, 256)

// THA3Poser is a Poser on the THA3 networks.
type THA3Poser struct {
	p     *tha3.Poser
	scale int
}

// OpenTHA3 opens the networks in dir for one session.
func OpenTHA3(dir string, o THA3Options) (*THA3Poser, error) {
	p, err := tha3.Open(dir)
	if err != nil {
		return nil, err
	}
	scale := min(max(o.Scale, 1), 4)
	setup := []func() error{
		func() error { return p.SetView(FrameView) },
		func() error { return p.SetScale(scale) },
		func() error { return p.SetSharpen(o.Sharpen) },
		func() error { return p.SetEyeTone(o.EyeTone) },
		func() error {
			if o.EyeUpscale > 0 && scale > 1 && tha3.HasEyeUpscaler(dir) {
				return p.SetEyeUpscale(o.EyeUpscale)
			}
			return nil
		},
		func() error { return p.SetBackground(o.Background) },
		func() error {
			if o.Vulkan {
				return p.UseVulkan()
			}
			return nil
		},
	}
	for _, f := range setup {
		if err := f(); err != nil {
			p.Close()
			return nil, err
		}
	}
	return &THA3Poser{p: p, scale: scale}, nil
}

// SetPicture sets the character, the larger picture brought to the frames'
// size.
func (t *THA3Poser) SetPicture(img, high *image.NRGBA) error {
	var hi tha3.Tensor
	if high != nil && t.scale > 1 {
		var err error
		if hi, err = shrink(high, tha3.Size*t.scale); err != nil {
			return err
		}
	}
	return t.p.SetImageHigh(tha3.FromNRGBA(img), hi)
}

// Pose renders pose p framed by v.
func (t *THA3Poser) Pose(p [tha3.NumParams]float32, v View) (*image.RGBA, error) {
	return t.p.PoseRGBA(p, tha3.Zoom(v))
}

// Close frees the networks.
func (t *THA3Poser) Close() error { return t.p.Close() }

// shrink brings a larger picture to n on a side. Its side must be n times a
// whole number: each block of pixels becomes one, its colour weighed by
// alpha, so that the black of the transparent pixels does not darken the
// edges.
func shrink(img *image.NRGBA, n int) (tha3.Tensor, error) {
	b := img.Bounds()
	if b.Dx() != b.Dy() || b.Dx()%n != 0 {
		return tha3.Tensor{}, pictureError{fmt.Sprintf("the larger picture is %dx%d, not a square of a multiple of %d", b.Dx(), b.Dy(), n)}
	}
	src := tha3.FromNRGBA(img)
	k := b.Dx() / n
	if k == 1 {
		return src, nil
	}
	out := tha3.NewTensor(4, n, n)
	alpha := src.Plane(3)
	for y := range n {
		for x := range n {
			var sum [3]float32
			var weight float32
			for dy := range k {
				for dx := range k {
					p := (y*k+dy)*src.W + x*k + dx
					a := (alpha[p] + 1) / 2
					weight += a
					for c := range 3 {
						sum[c] += (src.Plane(c)[p] + 1) / 2 * a
					}
				}
			}
			p := y*n + x
			if weight == 0 {
				for c := range 4 {
					out.Plane(c)[p] = -1
				}
				continue
			}
			for c := range 3 {
				out.Plane(c)[p] = sum[c]/weight*2 - 1
			}
			out.Plane(3)[p] = weight/float32(k*k)*2 - 1
		}
	}
	return out, nil
}
