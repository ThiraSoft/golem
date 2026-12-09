package vk

import (
	"encoding/binary"
	"math"
	"math/rand"
	"os"
	"testing"

	"github.com/ThiraSoft/golem/nn"
)

// Exercise all four GGUF formats, then evict the only slot and reload it.
// Compare to decoded rows so the CPU and GPU products use the same float input.
func TestQwen4ExpertStream(t *testing.T) {
	if os.Getenv("GOLEM_TEST_QWEN4_VULKAN") == "" {
		t.Skip("set GOLEM_TEST_QWEN4_VULKAN to run on the device")
	}
	d, err := Open()
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()
	stream, err := NewQwen4Experts(d)
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()
	stream.capacity = 1
	rng := rand.New(rand.NewSource(11))
	matrix := func(q nn.Quant, cols, rows, blockBytes int) nn.Matrix {
		m := nn.Matrix{Rows: rows, Cols: cols, Quant: q}
		m.Data = make([]byte, rows*m.RowBytes())
		rng.Read(m.Data)
		for off := 0; off < len(m.Data); off += blockBytes {
			// Use small finite half scales and otherwise random packed weights.
			if q == nn.Q6_K {
				binary.LittleEndian.PutUint16(m.Data[off+208:], 0x0800)
			} else {
				binary.LittleEndian.PutUint16(m.Data[off:], 0x0800)
				if q != nn.IQ4_XS {
					binary.LittleEndian.PutUint16(m.Data[off+2:], 0x0800)
				}
			}
		}
		return m
	}
	gate := matrix(nn.IQ4_XS, 2048, 512, 136)
	up := matrix(nn.Q4_K, 2048, 512, 144)
	downs := []nn.Matrix{matrix(nn.Q5_K, 512, 2048, 176), matrix(nn.Q6_K, 512, 2048, 210)}
	product := func(m nn.Matrix, x []float32) []float32 {
		row := make([]float32, m.Cols)
		out := make([]float32, m.Rows)
		for i := range out {
			m.Row(i, row)
			out[i] = nn.DotF32(row, x)
		}
		return out
	}
	x := make([]float32, 2048)
	for i := range x {
		x[i] = rng.Float32() - 0.5
	}
	a := product(gate, x)
	nn.SwiGLURange(a, product(up, x), 0, len(a))
	for _, id := range []int{0, 0, 1, 0} {
		want := product(downs[id], a)
		got := make([]float32, len(want))
		if err := stream.Forward(id, gate, up, downs[id], x, got); err != nil {
			t.Fatal(err)
		}
		for i, v := range want {
			if delta := math.Abs(float64(v - got[i])); !(delta <= 2e-5*(1+math.Abs(float64(v)))) {
				t.Fatalf("expert %d row %d: GPU %g CPU %g", id, i, got[i], v)
			}
		}
	}
}
