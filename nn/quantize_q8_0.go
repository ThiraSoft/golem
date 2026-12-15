package nn

import (
	"encoding/binary"
	"math"
)

// QuantizeQ8_0BF16 converts a row-major bfloat16 matrix into Q8_0: 34 bytes to
// a block of thirty-two, a half-precision scale then one signed byte a weight.
// It is llama.cpp's layout, which the products here and the Vulkan shaders
// both read. stt and qwen3tts both ship bfloat16 checkpoints and put them on a
// card whose kernels read no bfloat16.
func QuantizeQ8_0BF16(bf16 []byte, rows, cols int) []byte {
	if cols%QuantBlock != 0 {
		panic("nn: a Q8_0 row must be a whole number of blocks")
	}
	blocks := cols / QuantBlock
	const blockBytes = 34
	out := make([]byte, rows*blocks*blockBytes)
	at := func(i int) float32 {
		return math.Float32frombits(uint32(binary.LittleEndian.Uint16(bf16[i*2:])) << 16)
	}
	InParallel(rows, rows*cols, func(start, end int) {
		for r := start; r < end; r++ {
			for b := 0; b < blocks; b++ {
				var amax float32
				first := r*cols + b*QuantBlock
				for i := 0; i < QuantBlock; i++ {
					if a := float32(math.Abs(float64(at(first + i)))); a > amax {
						amax = a
					}
				}
				// The grid runs from -128 to 127 and is symmetric about zero;
				// dividing by 127 rather than by 128 keeps it that way, which
				// is what llama.cpp does and what its shaders expect back.
				scale := amax / 127
				var inverse float32
				if scale != 0 {
					inverse = 1 / scale
				}
				block := out[(r*blocks+b)*blockBytes:]
				binary.LittleEndian.PutUint16(block, FloatToHalf(scale))
				for i := 0; i < QuantBlock; i++ {
					q := int(math.Round(float64(at(first+i) * inverse)))
					block[2+i] = byte(int8(max(-128, min(127, q))))
				}
			}
		}
	})
	return out
}
