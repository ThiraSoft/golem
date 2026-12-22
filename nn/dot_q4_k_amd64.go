//go:build amd64

package nn

//go:noescape
func dotQ4_KAVX2(w *byte, q *int8, bsums *int16, scales *float32, n int) float32

//go:noescape
func dotQ4_Kx4AVX2(w *byte, q *int8, bsums *int16, scales *float32, n, width int, out *float32)

// q4_kInIntegers says a Q4_K product reads the Q8_K form of its activation.
var q4_kInIntegers = avx2

func dotQ4_K(w []byte, q []int8, bsums []int16, scales []float32, n int) float32 {
	return dotQ4_KAVX2(&w[0], &q[0], &bsums[0], &scales[0], n)
}

// dotQ4_Kx4 is the same product for four activations laid end to end, width
// apart, unpacking the row once.
func dotQ4_Kx4(w []byte, q []int8, bsums []int16, scales []float32, n, width int, out *[4]float32) {
	dotQ4_Kx4AVX2(&w[0], &q[0], &bsums[0], &scales[0], n, width, &out[0])
}
