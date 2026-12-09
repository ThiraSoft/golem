package tensors

import (
	"path/filepath"
	"testing"
)

func TestGGUFSplitModel(t *testing.T) {
	dir := t.TempDir()
	first := filepath.Join(dir, "model-00001-of-00002.gguf")
	second := filepath.Join(dir, "model-00002-of-00002.gguf")
	write := func(path, name string, no uint16) {
		t.Helper()
		err := WriteGGUF(path, map[string]any{"split.count": uint16(2), "split.no": no, "split.tensors.count": int32(2)}, []OutTensor{{Name: name, Shape: []int{1}, DType: "F32", Data: []byte{byte(no), 0, 0, 0}}})
		if err != nil {
			t.Fatal(err)
		}
	}
	write(first, "a", 0)
	rejects := func() {
		t.Helper()
		if g, err := OpenGGUFModel(first); err == nil {
			g.Close()
			t.Fatal("accepted invalid shard set")
		}
	}
	rejects()
	write(second, "a", 1)
	rejects()
	write(second, "b", 0)
	rejects()
	write(second, "b", 1)
	g, err := OpenGGUFModel(first)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	if len(g.Tensors) != 2 || g.Tensors["b"].Raw[0] != 1 {
		t.Fatal("missing second shard data")
	}
}
