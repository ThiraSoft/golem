//go:build !linux

package wan

import "github.com/ThiraSoft/golem/tensors"

// The checkpoint already maps each tensor on platforms without Linux direct I/O.
type directReader struct{}

func newDirectReader(*tensors.Model) (*directReader, error) { return &directReader{}, nil }

func (*directReader) read(t tensors.Tensor) ([]byte, error) { return t.Raw, nil }

func (*directReader) close() {}

// Reading ahead is for Linux's direct I/O: elsewhere the checkpoint is mapped.
type fileImage struct {
	path string
	have int64
}

func (*Pipeline) tryNext(string) {}
func memAvailable() uint64       { return 0 }

func readImage(string) *fileImage            { return nil }
func (*fileImage) free()                     {}
func (*fileImage) bytes(off, n int64) []byte { return nil }
func newDirectReaderFrom(m *tensors.Model, _ *fileImage) (*directReader, error) {
	return newDirectReader(m)
}
