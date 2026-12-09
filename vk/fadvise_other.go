//go:build !linux

package vk

import "io"

func adviseRange(r io.ReaderAt, off, n int64, willNeed bool) {}

// memAvailable is unknown here: the page cache is left to its hints.
func memAvailable() int64 { return 0 }
