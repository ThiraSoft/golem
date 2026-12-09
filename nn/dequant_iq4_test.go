package nn

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math"
	"testing"
)

// Digests of the little-endian float rows emitted by llama.cpp v1.1.1's
// dequantize_row_iq4_nl and dequantize_row_iq4_xs for these two-block inputs.
func TestIQ4Reference(t *testing.T) {
	for _, tc := range []struct {
		kind   Quant
		width  int
		digest string
	}{
		{IQ4_NL, 64, "420bc0f40971d688d2ad914771af1e4117406170c06574cf88cc607a194b6b62"},
		{IQ4_XS, 512, "35e3e0f77dc7f657f047b581c11d30494cccd3a5b458cb88d19264d4dd1f1e71"},
	} {
		t.Run(tc.kind.String(), func(t *testing.T) {
			m := Matrix{Rows: 1, Cols: tc.width, Quant: tc.kind}
			m.Data = make([]byte, m.RowBytes())
			for i := range m.Data {
				m.Data[i] = byte(i*37 + 11)
			}
			binary.LittleEndian.PutUint16(m.Data, 0x3800)
			binary.LittleEndian.PutUint16(m.Data[len(m.Data)/2:], 0xb000)
			row := make([]float32, m.Cols)
			m.Row(0, row)
			var encoded []byte
			for _, v := range row {
				encoded = binary.LittleEndian.AppendUint32(encoded, math.Float32bits(v))
			}
			if got := fmt.Sprintf("%x", sha256.Sum256(encoded)); got != tc.digest {
				t.Fatalf("row digest %s, want %s", got, tc.digest)
			}
		})
	}
}
