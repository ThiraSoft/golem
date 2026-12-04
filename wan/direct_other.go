//go:build !linux

package wan

import "github.com/ThiraSoft/golem/tensors"

// The checkpoint already maps each tensor on platforms without Linux direct I/O.
type directReader struct{}

func newDirectReader(*tensors.Model) (*directReader, error) { return &directReader{}, nil }

func (*directReader) read(t tensors.Tensor) ([]byte, error) { return t.Raw, nil }

func (*directReader) close() {}
