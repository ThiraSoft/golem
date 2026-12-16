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

// conditionFrames is the video WanImageToVideo encodes as the condition: the
// known frames first, grey (0.5) after them, and with an end frame,
// WanFirstLastFrameToVideo's way, that frame last.
func conditionFrames(known [][]float32, end []float32, frames int) [][]float32 {
	grey := make([]float32, len(known[0]))
	for i := range grey {
		grey[i] = 0.5
	}
	out := make([][]float32, frames)
	copy(out, known)
	for i := len(known); i < frames; i++ {
		out[i] = grey
	}
	if end != nil {
		out[frames-1] = end
	}
	return out
}

// markKnown sets the condition's mask (channels 16 to 19, a latent frame's
// four frames each) to 1 where the frames are known. ComfyUI marks frames 0
// to known + 3, which with 1 + 4k known frames is the k + 1 first latent
// frames whole; an end frame is mask frame 4T - 1 alone, the last of the
// four of the last latent frame.
func markKnown(cond []float32, known int, end bool, T, h, w int) {
	plane := T * h * w
	knownT := (known-1)/4 + 1
	for c := 0; c < 4; c++ {
		for i := 0; i < knownT*h*w; i++ {
			cond[(16+c)*plane+i] = 1
		}
	}
	if end {
		last := (16+3)*plane + (T-1)*h*w
		for i := 0; i < h*w; i++ {
			cond[last+i] = 1
		}
	}
}
