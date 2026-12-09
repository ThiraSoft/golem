package tensors

import (
	"os"
	"syscall"
)

// fadviseDontNeed drops a file range from the page cache.
func fadviseDontNeed(f *os.File, off, n int64) {
	const dontNeed = 4 // POSIX_FADV_DONTNEED
	syscall.Syscall6(syscall.SYS_FADVISE64, f.Fd(), uintptr(off), uintptr(n), dontNeed, 0, 0)
}

// dontNeed drops a mapped range's pages from this process.
func dontNeed(b []byte) { syscall.Madvise(b, syscall.MADV_DONTNEED) }
