package krea2

// A picture from a picture: ComfyUI's VAEEncode, then KSampler with a
// denoise under 1, which runs the tail of a longer schedule from the
// encoded latent with noise mixed in at that tail's first sigma.

import (
	"image"
	"image/color"
	"math"
)

// fullDenoise is where KSampler stops counting a denoise as partial
// (comfy/samplers.py, KSampler.set_steps).
const fullDenoise = 0.9999

// Partial says whether a denoise asks for less than the whole schedule; 0
// is the default, the whole of it.
func Partial(denoise float64) bool { return denoise > 0 && denoise <= fullDenoise }

// SigmasDenoise is the schedule KSampler hands its sampler for steps at a
// denoise: the last steps + 1 sigmas of the simple schedule over
// int(steps / denoise) steps, or the whole of Sigmas(steps) at a denoise of
// 1 (or 0, which is 1 here). steps / denoise is held to the table's 10000
// steps, past which the schedule repeats itself (Check refuses it).
func SigmasDenoise(steps int, denoise float64) []float32 {
	if !Partial(denoise) {
		return Sigmas(steps)
	}
	all := Sigmas(int(min(float64(steps)/denoise, flowTimesteps)))
	return all[len(all)-(steps+1):]
}

// LatentIn is process_latent_in on a 16 × plane latent, in place: what the
// sampler is handed of an encoded picture.
func LatentIn(latent []float32) {
	plane := len(latent) / 16
	for c := 0; c < 16; c++ {
		for i := c * plane; i < (c+1)*plane; i++ {
			latent[i] = (latent[i] - latentMean[c]) / latentStd[c]
		}
	}
}

// NoiseScaling is the flow model's noise_scaling, in place on noise: sigma
// times the noise plus 1 - sigma times the picture's latent, in float32 as
// torch does it (the conversions keep Go from fusing the products).
func NoiseScaling(noise, latent []float32, sigma float32) {
	keep := 1 - sigma
	for i := range noise {
		noise[i] = float32(sigma*noise[i]) + float32(keep*latent[i])
	}
}

// StartSize is the size a picture is drawn at from img when none is asked
// for: the image's own, scaled down to maxPixels if it is larger, keeping
// its aspect, each side then cut to a multiple of 16.
func StartSize(img image.Image, maxPixels int) (width, height int) {
	b := img.Bounds()
	w, h := float64(b.Dx()), float64(b.Dy())
	if maxPixels > 0 && w*h > float64(maxPixels) {
		s := math.Sqrt(float64(maxPixels) / (w * h))
		w, h = w*s, h*s
	}
	width, height = int(w)/16*16, int(h)/16*16
	return max(width, 64), max(height, 64)
}

// StartPixels is the picture the sampler starts from at width × height. One
// that is that size once cut to multiples of 16 is cropped around its
// middle, as VAEEncode crops to multiples of 8 (offset (d % 8) / 2), and not
// resampled; any other is ScaleImage's.
func StartPixels(img image.Image, width, height int) []float32 {
	b := img.Bounds()
	ow, oh := b.Dx(), b.Dy()
	if ow/16*16 != width || oh/16*16 != height || (ow == width && oh == height) {
		return ScaleImage(img, width, height)
	}
	x0, y0 := (ow-width)/2, (oh-height)/2
	return ScaleImage(cropped{img, image.Rect(b.Min.X+x0, b.Min.Y+y0, b.Min.X+x0+width, b.Min.Y+y0+height)}, width, height)
}

// cropped is an image seen through a rectangle of it.
type cropped struct {
	image.Image
	r image.Rectangle
}

func (c cropped) Bounds() image.Rectangle { return c.r }

// ScaleImage is what comfy's common_upscale makes of a picture with
// "bilinear" and "center": cropped to width × height's aspect around its
// middle, then torch's bilinear interpolation (align_corners off, no
// antialiasing) to width × height. RGB in [0, 1], three floats a pixel, row
// by row, as LoadImage reads a picture: an image already of that size comes
// back as its bytes over 255.
func ScaleImage(img image.Image, width, height int) []float32 {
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
	if ow == width && oh == height {
		return src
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
