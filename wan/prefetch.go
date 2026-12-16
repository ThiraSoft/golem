//go:build linux

package wan

// An expert read ahead into system memory while the card is busy with
// something else: the prompt and the start image while the high-noise
// expert reads, the high-noise steps while the low-noise one reads, and the
// low-noise steps and the decoder while the next clip's high-noise one
// reads. The disk then never holds the card up: an expert goes onto the
// card from memory in a few seconds where it took twelve from the disk.

import (
	"bufio"
	"fmt"
	"os"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
)

const prefetchChunk = 8 << 20

// fileImage is the start of a file being read, or read, into memory with
// O_DIRECT: as much of it as the system has room for, the rest left to the
// disk.
type fileImage struct {
	path string
	buf  []byte
	size int64 // the file's
	have int64 // the bytes read ahead, from the start
	done chan struct{}
	stop atomic.Bool
	err  error
}

// prefetchMargin is the memory left to everything else past an image: the
// streamed blocks' pinned copies when the expert goes on the card, and the
// system's own.
const prefetchMargin = 3 << 30

// prefetchMin is the least worth reading ahead.
const prefetchMin = 1 << 30

// readImage starts reading path, as much of it as the system has room for,
// or returns nil when the file is not there or the room is too little.
func readImage(path string) *fileImage {
	st, err := os.Stat(path)
	if err != nil {
		return nil
	}
	size := st.Size()
	have := size
	if avail := int64(memAvailable()); avail > 0 {
		have = min(have, avail-prefetchMargin)
	}
	if have < prefetchMin {
		return nil
	}
	f, err := os.OpenFile(path, os.O_RDONLY|syscall.O_DIRECT, 0)
	if err != nil {
		return nil
	}
	end := (have + directAlign - 1) &^ (directAlign - 1)
	if have == size {
		have = end // the file's end is read with the last block
	} else {
		have &^= directAlign - 1
		end = have
	}
	buf, err := syscall.Mmap(-1, 0, int(end), syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
	if err != nil {
		f.Close()
		return nil
	}
	img := &fileImage{path: path, buf: buf, size: size, have: have, done: make(chan struct{})}
	go func() {
		defer close(img.done)
		defer f.Close()
		var wg sync.WaitGroup
		var mu sync.Mutex
		next := make(chan int64)
		for j := 0; j < directJobs; j++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for at := range next {
					if img.stop.Load() {
						continue
					}
					n := min(int64(prefetchChunk), end-at)
					got, err := f.ReadAt(buf[at:at+n], at)
					if err != nil && at+int64(got) >= size {
						err = nil // the file's end is not aligned
					}
					if err == nil && at+int64(got) < min(at+n, size) {
						err = fmt.Errorf("short read")
					}
					if err != nil {
						mu.Lock()
						if img.err == nil {
							img.err = fmt.Errorf("wan: reading %s ahead: %w", path, err)
						}
						mu.Unlock()
					}
				}
			}()
		}
		for at := int64(0); at < end; at += prefetchChunk {
			next <- at
		}
		close(next)
		wg.Wait()
		if img.stop.Load() && img.err == nil {
			img.err = fmt.Errorf("wan: reading %s ahead: stopped", path)
		}
	}()
	return img
}

// wait waits for the whole file.
func (img *fileImage) wait() error {
	<-img.done
	return img.err
}

// free stops the reading and gives the memory back.
func (img *fileImage) free() {
	if img == nil {
		return
	}
	img.stop.Store(true)
	<-img.done
	if img.buf != nil {
		syscall.Munmap(img.buf)
		img.buf = nil
	}
}

// bytes is the file's bytes from off, n of them, or nil when they were not
// read ahead.
func (img *fileImage) bytes(off, n int64) []byte {
	if off+n > img.have || off+n > img.size {
		return nil
	}
	return img.buf[off : off+n]
}

// release gives back the pages wholly inside [off, off+n), which were read
// and will not be again: an expert going on the card from its image hands
// the system back what it takes for its streamed blocks' pinned copies.
func (img *fileImage) release(off, n int64) {
	start := (off + directAlign - 1) &^ (directAlign - 1)
	end := min(off+n, img.have) &^ (directAlign - 1)
	if end > start {
		syscall.Madvise(img.buf[start:end], syscall.MADV_DONTNEED)
	}
}

// memAvailable is MemAvailable from /proc/meminfo, in bytes; 0 when unknown.
func memAvailable() uint64 {
	f, err := os.Open("/proc/meminfo")
	if err != nil {
		return 0
	}
	defer f.Close()
	s := bufio.NewScanner(f)
	for s.Scan() {
		line := s.Text()
		if rest, ok := strings.CutPrefix(line, "MemAvailable:"); ok {
			kb, err := strconv.ParseUint(strings.TrimSuffix(strings.TrimSpace(rest), " kB"), 10, 64)
			if err != nil {
				return 0
			}
			return kb << 10
		}
	}
	return 0
}
