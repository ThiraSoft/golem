package vk

import (
	"io"
	"syscall"
)

// adviseRange tells the kernel a file range will be read soon, or not for a
// long while. A reader that is not a file is left alone.
func adviseRange(r io.ReaderAt, off, n int64, willNeed bool) {
	f, ok := r.(interface{ Fd() uintptr })
	if !ok {
		return
	}
	advice := uintptr(4) // POSIX_FADV_DONTNEED
	if willNeed {
		advice = 3 // POSIX_FADV_WILLNEED
	}
	syscall.Syscall6(syscall.SYS_FADVISE64, f.Fd(), uintptr(off), uintptr(n), advice, 0, 0)
}
