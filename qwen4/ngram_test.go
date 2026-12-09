package qwen4

import (
	"encoding/binary"
	"math"
	"slices"
	"testing"

	"github.com/ThiraSoft/golem/nn"
)

// A one-column table storing its own row numbers makes the selected hashes
// observable without allocating the checkpoint's 160-million-row table.
func TestNGramHistory(t *testing.T) {
	data := make([]byte, 4*24)
	for i := 0; i < 24; i++ {
		binary.LittleEndian.PutUint32(data[i*4:], math.Float32bits(float32(i)))
	}
	emb := NGramEmbedding{table: nn.Matrix{Rows: 24, Cols: 1, Quant: nn.F32, Data: data}, scale: 2, eos: 9, perOrder: 1, multipliers: []uint64{3, 5, 7}, offsets: []uint32{0, 11}, sizes: []uint32{11, 13}}
	for _, tc := range []struct {
		token       int32
		history     []int32
		prev, older int32
	}{
		{2, nil, 9, 9}, {2, []int32{3}, 3, 9}, {2, []int32{4, 3}, 3, 4}, {2, []int32{4, 9}, 9, 9}, {9, []int32{4, 3}, 3, 4}, {2, []int32{1, 4, 3}, 3, 4},
	} {
		mixed := tc.token*3 ^ tc.prev*5
		want := []float32{2 * float32(mixed%11), 2 * float32(11+(mixed^tc.older*7)%13)}
		got := make([]float32, emb.Width())
		emb.Lookup(tc.token, tc.history, got)
		if !slices.Equal(got, want) {
			t.Fatalf("token %d history %v: got %v want %v", tc.token, tc.history, got, want)
		}
	}
}
