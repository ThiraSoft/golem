package studio

import (
	"os"
	"syscall"
)

// dropPages lets the kernel forget the pages of a file nothing maps any more.
// It is a hint: a file that is gone or still in use is left as it is.
var dropPages = func(path string) {
	f, err := os.Open(path)
	if err != nil {
		return
	}
	defer f.Close()
	const dontNeed = 4 // POSIX_FADV_DONTNEED
	syscall.Syscall6(syscall.SYS_FADVISE64, f.Fd(), 0, 0, dontNeed, 0, 0)
}
