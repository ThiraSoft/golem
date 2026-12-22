//go:build !amd64

package nn

// q4_kInIntegers: the integer kernel is written for AVX2 alone, and in plain
// Go it would be slower than the vectorized float product.
const q4_kInIntegers = false

func dotQ4_K(w []byte, q []int8, bsums []int16, scales []float32, n int) float32 {
	return dotQ4_KGo(w, q, bsums, scales, n)
}

func dotQ4_Kx4(w []byte, q []int8, bsums []int16, scales []float32, n, width int, out *[4]float32) {
	for c := range out {
		out[c] = dotQ4_KGo(w, q[c*width:], bsums[c*width/16:], scales[c*width/SuperBlock:], n)
	}
}
