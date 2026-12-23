package qwen4

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/ThiraSoft/golem/nn"
)

// A prefix of 513 complete pools must drop four cells. Use four identical
// query heads and one anti-aligned pool so the dropped cells are unambiguous.
func TestIndexRetainsSelectedPoolsAndTail(t *testing.T) {
	matrix := func(rows int) nn.Matrix {
		data := make([]byte, rows*32*4)
		for i := 0; i < rows; i += 128 {
			binary.LittleEndian.PutUint32(data[i*32*4:], math.Float32bits(1))
		}
		return nn.Matrix{Data: data, Cols: 32, Rows: rows, Quant: nn.F32}
	}
	gain := make([]float32, 128)
	for i := range gain {
		gain[i] = 1
	}
	b := block{indexK: matrix(128), indexQ: matrix(512), indexQNorm: gain, indexKNorm: gain}
	x := make([]float32, 32)
	x[0] = 1
	var rope nn.RoPETable
	pos := 2053
	q := make([]float32, 128)
	q[0] = 1
	rope.Prepare(64, pos, 1e7, nil)
	rope.Apply(q[:64])
	c := indexCache{pooled: make([][]float32, 513)}
	for i := range c.pooled {
		c.pooled[i] = append([]float32(nil), q...)
	}
	for i := range c.pooled[21] {
		c.pooled[21][i] *= -1
	}
	sel := b.selectPositions(&c, x, pos, [4]int{pos, pos, pos, 0}, 1e-6, &rope, 1e7, nn.Sections{11, 11, 10, 0})
	if len(sel) != 2050 {
		t.Fatalf("selected %d positions", len(sel))
	}
	for i, v := range sel {
		want := i
		if i >= 84 {
			want += 4
		}
		if v != want {
			t.Fatalf("position %d = %d, want %d", i, v, want)
		}
	}
}
