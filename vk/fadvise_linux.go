package vk

import (
	"io"
	"os"
	"strconv"
	"strings"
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

// memAvailable is MemAvailable from /proc/meminfo in bytes, or 0 when it
// cannot be read.
func memAvailable() int64 {
	b, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return 0
	}
	for _, l := range strings.Split(string(b), "\n") {
		if rest, ok := strings.CutPrefix(l, "MemAvailable:"); ok {
			f := strings.Fields(rest)
			if len(f) > 0 {
				kb, _ := strconv.ParseInt(f[0], 10, 64)
				return kb << 10
			}
		}
	}
	return 0
}
