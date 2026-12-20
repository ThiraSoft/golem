package pockettts

import (
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/ThiraSoft/golem/tensors"
)

// safetensorsWith writes a file holding one BF16 tensor of the given bytes.
func safetensorsWith(t *testing.T, name string, raw []byte) *tensors.Model {
	t.Helper()
	head, _ := json.Marshal(map[string]any{name: map[string]any{
		"dtype": "BF16", "shape": []int{len(raw) / 2}, "data_offsets": []int{0, len(raw)}}})
	var n [8]byte
	binary.LittleEndian.PutUint64(n[:], uint64(len(head)))
	p := filepath.Join(t.TempDir(), "m.safetensors")
	if err := os.WriteFile(p, append(append(n[:], head...), raw...), 0o644); err != nil {
		t.Fatal(err)
	}
	m, err := tensors.Open(p)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.Close() })
	return m
}

// Kyutai's build without voice cloning keeps the Mimi encoder's tensors and
// zeroes them: their presence says nothing, their values do.
func TestEncoderShippedSeesZeroedWeights(t *testing.T) {
	const name = "mimi.encoder.model.0.conv.weight"
	if encoderShipped(safetensorsWith(t, name, make([]byte, 16))) {
		t.Error("an all-zero encoder taken for a real one")
	}
	raw := make([]byte, 16)
	raw[7] = 0x3f
	if !encoderShipped(safetensorsWith(t, name, raw)) {
		t.Error("a real encoder taken for a zeroed one")
	}
	if encoderShipped(safetensorsWith(t, "other", raw)) {
		t.Error("no encoder at all taken for one")
	}
}
