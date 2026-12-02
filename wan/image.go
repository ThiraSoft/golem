package wan

import (
	"image"
	"image/color"
	"math"
)

// StartFrame is what WanImageToVideo makes of the start image: comfy's
// common_upscale with "bilinear" and "center", the picture cropped to the
// video's aspect around its middle, then torch's bilinear interpolation
// (align_corners off, no antialiasing) to width × height. RGB in [0, 1],
// three floats a pixel, row by row.
func StartFrame(img image.Image, width, height int) []float32 {
	b := img.Bounds()
	ow, oh := b.Dx(), b.Dy()
	src := make([]float32, 3*ow*oh)
	for y := 0; y < oh; y++ {
		for x := 0; x < ow; x++ {
			c := color.NRGBAModel.Convert(img.At(b.Min.X+x, b.Min.Y+y)).(color.NRGBA)
			i := 3 * (y*ow + x)
			// What PIL's convert("RGB") then / 255 gives for an opaque picture.
			src[i], src[i+1], src[i+2] = float32(c.R)/255, float32(c.G)/255, float32(c.B)/255
		}
	}
	// The crop, with Python's round (half to even).
	x0, y0 := 0, 0
	oldAspect := float64(ow) / float64(oh)
	newAspect := float64(width) / float64(height)
	if oldAspect > newAspect {
		x0 = int(math.RoundToEven((float64(ow) - float64(ow)*(newAspect/oldAspect)) / 2))
	} else if oldAspect < newAspect {
		y0 = int(math.RoundToEven((float64(oh) - float64(oh)*(oldAspect/newAspect)) / 2))
	}
	cw, ch := ow-2*x0, oh-2*y0
	out := make([]float32, 3*width*height)
	sy := float32(ch) / float32(height)
	sx := float32(cw) / float32(width)
	coord := func(o int, scale float32, n int) (int, int, float32) {
		s := scale*(float32(o)+0.5) - 0.5
		if s < 0 {
			s = 0
		}
		i0 := int(s)
		if i0 > n-1 {
			i0 = n - 1
		}
		i1 := i0 + 1
		if i1 > n-1 {
			i1 = n - 1
		}
		return i0, i1, s - float32(i0)
	}
	for y := 0; y < height; y++ {
		ya, yb, ly := coord(y, sy, ch)
		for x := 0; x < width; x++ {
			xa, xb, lx := coord(x, sx, cw)
			for c := 0; c < 3; c++ {
				at := func(yy, xx int) float32 { return src[3*((yy+y0)*ow+xx+x0)+c] }
				top := (1-lx)*at(ya, xa) + lx*at(ya, xb)
				bot := (1-lx)*at(yb, xa) + lx*at(yb, xb)
				out[3*(y*width+x)+c] = (1-ly)*top + ly*bot
			}
		}
	}
	return out
}

// Frame is what ComfyUI saves of a decoded frame: each value times 255,
// truncated to a byte.
func Frame(rgb []float32, width, height int) *image.NRGBA {
	img := image.NewNRGBA(image.Rect(0, 0, width, height))
	for i := 0; i < width*height; i++ {
		img.Pix[4*i] = byte(255 * rgb[3*i])
		img.Pix[4*i+1] = byte(255 * rgb[3*i+1])
		img.Pix[4*i+2] = byte(255 * rgb[3*i+2])
		img.Pix[4*i+3] = 255
	}
	return img
}
