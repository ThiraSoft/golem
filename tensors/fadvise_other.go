//go:build !linux

package tensors

import "os"

func fadviseDontNeed(f *os.File, off, n int64) {}

func dontNeed(b []byte) {}
