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
	path   string
	buf    []byte
	size   int64 // the file's
	have   int64 // the bytes read ahead, from the start
	done   chan struct{}
	stop   atomic.Bool
	chunks []prefetchResult
}

// Each worker publishes a chunk independently. A failed chunk makes the
// reader fall back to direct I/O for the entire tensor.
type prefetchResult struct {
	ready chan struct{}
	ok    bool
}

// prefetchMargin is the memory left to everything else past an image: the
// streamed blocks' pinned copies when the expert goes on the card, and the
// system's own.
const prefetchMargin = 3 << 30

// prefetchMin is the least worth reading ahead.
const prefetchMin = 1 << 30

// tryNext requires space for the whole next expert, plus the normal
// margin for streamed blocks and reserve for the next expert's LoRAs.
// Otherwise readLoRAs will start it after the first expert is loaded.
func (p *Pipeline) tryNext(path string, reserve int64) {
	st, err := os.Stat(path)
	if err == nil && int64(memAvailable()) >= st.Size()+prefetchMargin+reserve {
		p.readAhead(path, reserve)
	}
}

// aheadRoom is how much of a file of size bytes to hold in memory when avail
// bytes are free and reserve of them are wanted for something else; 0 when
// that is not worth it. An avail of 0 is unknown, and takes the whole file.
func aheadRoom(size, avail, reserve int64) int64 {
	have := size
	if avail > 0 {
		have = min(have, avail-prefetchMargin-reserve)
	}
	if have < prefetchMin {
		return 0
	}
	return have
}

// readImage starts reading path, as much of it as the system has room for,
// less reserve, or returns nil when the file is not there or the room is too
// little.
func readImage(path string, reserve int64) *fileImage {
	st, err := os.Stat(path)
	if err != nil {
		return nil
	}
	size := st.Size()
	have := aheadRoom(size, int64(memAvailable()), reserve)
	if have == 0 {
		return nil
	}
	return startRead(path, size, have)
}

func startRead(path string, size, have int64) *fileImage {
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
	img.chunks = make([]prefetchResult, (end+prefetchChunk-1)/prefetchChunk)
	for i := range img.chunks {
		img.chunks[i].ready = make(chan struct{})
	}
	go func() {
		defer close(img.done)
		defer f.Close()
		var wg sync.WaitGroup
		next := make(chan int64)
		for j := 0; j < directJobs; j++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for at := range next {
					chunk := &img.chunks[at/prefetchChunk]
					if img.stop.Load() {
						close(chunk.ready)
						continue
					}
					n := min(int64(prefetchChunk), end-at)
					got, _ := f.ReadAt(buf[at:at+n], at)
					chunk.ok = int64(got) >= min(n, size-at)
					close(chunk.ready)
				}
			}()
		}
		// The small projections uploaded first live at the end of Wan's
		// safetensors. Read that tail first, then stream the blocks in file order.
		tail := 0
		if have >= size {
			tail = max(0, len(img.chunks)-(256<<20)/prefetchChunk)
		}
		for i := range img.chunks {
			next <- int64((tail+i)%len(img.chunks)) * prefetchChunk
		}
		close(next)
		wg.Wait()
	}()
	return img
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

// trim keeps the image's first have bytes and gives the rest back, which is
// then read from the disk.
func (img *fileImage) trim(have int64) {
	have = max(have, 0) &^ (directAlign - 1)
	if have >= img.have {
		return
	}
	<-img.done
	img.have = have
	syscall.Madvise(img.buf[have:], syscall.MADV_DONTNEED)
}

// bytes is the file's bytes from off, n of them, or nil when they were not
// read ahead.
func (img *fileImage) bytes(off, n int64) []byte {
	if off < 0 || n <= 0 || off > min(img.have, img.size)-n {
		return nil
	}
	for i := off / prefetchChunk; i*prefetchChunk < off+n; i++ {
		c := &img.chunks[i]
		<-c.ready
		if !c.ok {
			return nil
		}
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
