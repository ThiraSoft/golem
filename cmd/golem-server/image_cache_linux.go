package main

import (
	"os"
	"syscall"
	"unsafe"
)

// Sample a page in each of 16 regions without faulting it in. A false
// positive merely leaves the normal mmap loader to fetch missing pages.
func imageModelCached(f *os.File, size int64) bool {
	const samples = 16
	page := os.Getpagesize()
	if size < int64(samples*page) {
		return true
	}
	for i := range samples {
		off := int64(i) * (size / int64(page) / samples) * int64(page)
		b, err := syscall.Mmap(int(f.Fd()), off, page, syscall.PROT_READ, syscall.MAP_PRIVATE)
		if err != nil {
			return false
		}
		var resident byte
		_, _, errno := syscall.Syscall(syscall.SYS_MINCORE, uintptr(unsafe.Pointer(&b[0])), uintptr(page), uintptr(unsafe.Pointer(&resident)))
		syscall.Munmap(b)
		if errno != 0 || resident&1 == 0 {
			return false
		}
	}
	return true
}
