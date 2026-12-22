package nn

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"
)

func randomQ4K(r *rand.Rand, rows, cols int) []byte {
	w := make([]byte, rows*cols/SuperBlock*q4_kBlockBytes)
	r.Read(w)
	for i := 0; i < len(w); i += q4_kBlockBytes {
		binary.LittleEndian.PutUint16(w[i:], floatToHalf(0.001+0.01*r.Float32()))
		binary.LittleEndian.PutUint16(w[i+2:], floatToHalf(0.001+0.01*r.Float32()))
	}
	return w
}

func randomBatch(r *rand.Rand, cols, size int) *Batch {
	b := NewBatch(cols, size)
	for c := range b.F {
		for i := range b.F[c] {
			b.F[c][i] = float32(r.NormFloat64())
		}
	}
	b.QuantizeK()
	return b
}

// The integer product against the definition of the format: the weights turned
// into floats, against the activation turned back from its Q8_K form.
func TestDotQ4_K(t *testing.T) {
	r := rand.New(rand.NewSource(3))
	const rows, cols = 7, 1280
	w := randomQ4K(r, rows, cols)
	for size := 1; size <= 6; size++ {
		b := randomBatch(r, cols, size)
		ys := make([][]float32, size)
		for c := range ys {
			ys[c] = make([]float32, rows)
		}
		Matrix{Data: w, Quant: Q4_K, Rows: rows, Cols: cols}.MatVecBatch(b, ys)
		weights := make([]float32, cols)
		stride := cols / SuperBlock * q4_kBlockBytes
		for row := 0; row < rows; row++ {
			raw := w[row*stride : (row+1)*stride]
			DequantizeQ4_K(raw, cols, weights)
			for c := 0; c < size; c++ {
				var want, size1 float64
				for i, v := range weights {
					x := float64(b.QK[c*cols+i]) * float64(b.KScales[c*cols/SuperBlock+i/SuperBlock])
					want += float64(v) * x
					size1 += math.Abs(float64(v) * x)
				}
				scalar := dotQ4_KGo(raw, b.QK[c*cols:], b.BSums[c*cols/16:], b.KScales[c*cols/SuperBlock:], cols)
				if math.Abs(float64(scalar)-want) > 1e-6*size1 {
					t.Fatalf("row %d column %d of %d: the portable form gives %g, the format %g", row, c, size, scalar, want)
				}
				if q4_kInIntegers && math.Abs(float64(ys[c][row])-want) > 1e-6*size1 {
					t.Fatalf("row %d column %d of %d: the kernel gives %g, the format %g", row, c, size, ys[c][row], want)
				}
			}
		}
	}
}

func BenchmarkQ4_K(bench *testing.B) {
	r := rand.New(rand.NewSource(3))
	const rows, cols = 9216, 3072
	m := Matrix{Data: randomQ4K(r, rows, cols), Quant: Q4_K, Rows: rows, Cols: cols}
	for _, size := range []int{1, 4} {
		b := randomBatch(r, cols, size)
		ys := make([][]float32, size)
		for c := range ys {
			ys[c] = make([]float32, rows)
		}
		bench.Run(string(rune('0'+size)), func(bench *testing.B) {
			bench.SetBytes(int64(len(m.Data)))
			for i := 0; i < bench.N; i++ {
				m.MatVecBatch(b, ys)
			}
		})
	}
}
