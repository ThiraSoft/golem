package imageio

import (
	"math"

	"github.com/ThiraSoft/golem/nn"
)

// bicubicBits is the fraction Pillow keeps its weights in: 32 bits less a
// pixel's eight and two of headroom.
const bicubicBits = 22

// ResizeBicubic is Pillow's bicubic, which llama.cpp's img_tool::resize_pillow
// transcribes and Qwen's image processor uses: a filter widened when the image
// shrinks, one pass across then one down, whole numbers throughout and the
// pixels rounded to bytes between the two.
func (im *Image) ResizeBicubic(w, h int) *Image {
	w, h = max(w, 1), max(h, 1)
	out := &Image{W: im.W, H: im.H, Pix: append([]uint8(nil), im.Pix...)}
	if w != out.W {
		from, weights := bicubicWeights(out.W, w)
		next := &Image{W: w, H: out.H, Pix: make([]uint8, w*out.H*3)}
		nn.InParallel(out.H, w*out.H*3*8, func(first, last int) {
			for y := first; y < last; y++ {
				row, into := out.Pix[y*out.W*3:(y+1)*out.W*3], next.Pix[y*w*3:(y+1)*w*3]
				for x, ks := range weights {
					for c := 0; c < 3; c++ {
						sum := int32(1) << (bicubicBits - 1)
						for i, k := range ks {
							sum += int32(row[(from[x]+i)*3+c]) * k
						}
						into[x*3+c] = clipByte(sum >> bicubicBits)
					}
				}
			}
		})
		out = next
	}
	if h != out.H {
		from, weights := bicubicWeights(out.H, h)
		next := &Image{W: w, H: h, Pix: make([]uint8, w*h*3)}
		nn.InParallel(h, w*h*3*8, func(first, last int) {
			sums := make([]int32, w*3)
			for y := first; y < last; y++ {
				for i := range sums {
					sums[i] = 1 << (bicubicBits - 1)
				}
				for j, k := range weights[y] {
					row := out.Pix[(from[y]+j)*w*3 : (from[y]+j+1)*w*3]
					for i, v := range row {
						sums[i] += int32(v) * k
					}
				}
				for i, v := range sums {
					next.Pix[y*w*3+i] = clipByte(v >> bicubicBits)
				}
			}
		})
		out = next
	}
	return out
}

// bicubicWeights is, for each output pixel of one direction, the first input
// pixel it reads and the weight of each from there.
func bicubicWeights(in, out int) (from []int, weights [][]int32) {
	scale := float64(in) / float64(out)
	wide := max(scale, 1)
	support := 2 * wide
	from, weights = make([]int, out), make([][]int32, out)
	for i := range weights {
		center := (float64(i) + 0.5) * scale
		first := max(int(center-support+0.5), 0)
		last := min(int(center+support+0.5), in)
		ws := make([]float64, last-first)
		sum := 0.0
		for j := range ws {
			ws[j] = cubic((float64(j+first) - center + 0.5) * (1 / wide))
			sum += ws[j]
		}
		ks := make([]int32, len(ws))
		for j, v := range ws {
			if sum != 0 {
				v /= sum
			}
			ks[j] = int32(v*(1<<bicubicBits) + math.Copysign(0.5, v))
		}
		from[i], weights[i] = first, ks
	}
	return from, weights
}

// cubic is Keys' kernel with a at -0.5.
func cubic(x float64) float64 {
	const a = -0.5
	x = math.Abs(x)
	switch {
	case x < 1:
		return ((a+2)*x-(a+3))*x*x + 1
	case x < 2:
		return (((x-5)*x+8)*x - 4) * a
	}
	return 0
}

func clipByte(v int32) uint8 { return uint8(min(max(v, 0), 255)) }
