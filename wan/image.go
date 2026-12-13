package wan

import (
	"image"

	"github.com/ThiraSoft/golem/krea2"
)

// StartFrame is what WanImageToVideo makes of the start image: comfy's
// common_upscale with "bilinear" and "center", which krea2.ScaleImage is.
// RGB in [0, 1], three floats a pixel, row by row.
func StartFrame(img image.Image, width, height int) []float32 {
	return krea2.ScaleImage(img, width, height)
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
