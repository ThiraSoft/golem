//go:build !linux

package vk

import "io"

func adviseRange(r io.ReaderAt, off, n int64, willNeed bool) {}
