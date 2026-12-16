//go:build linux

package wan

// Reading a checkpoint's large tensors around the page cache. On this
// machine the models sit on an NTFS volume (ntfs3), where a buffered read
// of an expert goes at a hundred megabytes a second and direct reads, eight
// at a time, at sixteen hundred: an expert is 22 seconds through the mmap
// and 9 this way. The page cache could not keep both experts anyway.

import (
	"fmt"
	"os"
	"sync"
	"syscall"

	"github.com/ThiraSoft/golem/tensors"
)

const (
	directAlign = 4096
	directChunk = 2 << 20
	directJobs  = 8
)

// directReader reads tensors of one file with O_DIRECT into a buffer it
// keeps, page-aligned, growing it as tensors ask.
type directReader struct {
	m   *tensors.Model
	f   *os.File
	buf []byte
	img *fileImage // the file's start, read ahead; nil to read from the disk
	// lent is the image's last bytes handed out, given back at the next read.
	lentAt, lentN int64
}

func newDirectReader(m *tensors.Model) (*directReader, error) {
	f, err := os.OpenFile(m.Path(), os.O_RDONLY|syscall.O_DIRECT, 0)
	if err != nil {
		return nil, err
	}
	return &directReader{m: m, f: f}, nil
}

// newDirectReaderFrom reads from img, the file read ahead, when it is not nil.
func newDirectReaderFrom(m *tensors.Model, img *fileImage) (*directReader, error) {
	if img == nil {
		return newDirectReader(m)
	}
	r, err := newDirectReader(m)
	if err != nil {
		return nil, err
	}
	if img.wait() == nil {
		r.img = img
	}
	return r, nil
}

// read returns t's bytes, valid until the next read.
func (r *directReader) read(t tensors.Tensor) ([]byte, error) {
	off := r.m.Offset(t)
	n := int64(len(t.Raw))
	if r.img != nil {
		r.img.release(r.lentAt, r.lentN)
		r.lentN = 0
		if b := r.img.bytes(off, n); b != nil {
			r.lentAt, r.lentN = off, n
			return b, nil
		}
	}
	start := off &^ (directAlign - 1)
	end := (off + n + directAlign - 1) &^ (directAlign - 1)
	size := int(end - start)
	if len(r.buf) < size {
		if r.buf != nil {
			syscall.Munmap(r.buf)
		}
		b, err := syscall.Mmap(-1, 0, size, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
		if err != nil {
			return nil, err
		}
		r.buf = b
	}
	var wg sync.WaitGroup
	var mu sync.Mutex
	var first error
	next := make(chan int64)
	for j := 0; j < directJobs; j++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for at := range next {
				len := min(int64(directChunk), end-at)
				got, err := r.f.ReadAt(r.buf[at-start:at-start+len], at)
				if err == nil && int64(got) != len {
					err = fmt.Errorf("short read")
				}
				if err != nil {
					// The file's end is not aligned: the last read is short.
					if at+int64(got) >= off+n {
						continue
					}
					mu.Lock()
					if first == nil {
						first = err
					}
					mu.Unlock()
				}
			}
		}()
	}
	for at := start; at < end; at += directChunk {
		next <- at
	}
	close(next)
	wg.Wait()
	if first != nil {
		return nil, fmt.Errorf("wan: reading %s: %w", t.Name, first)
	}
	return r.buf[off-start : off-start+n], nil
}

func (r *directReader) close() {
	if r.img != nil {
		r.img.release(r.lentAt, r.lentN)
	}
	if r.buf != nil {
		syscall.Munmap(r.buf)
		r.buf = nil
	}
	if r.f != nil {
		r.f.Close()
	}
}
