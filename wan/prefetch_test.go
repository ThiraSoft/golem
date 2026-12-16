//go:build linux

package wan

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestPrefetchChunks(t *testing.T) {
	img := &fileImage{buf: make([]byte, prefetchChunk+2), size: prefetchChunk + 2, have: prefetchChunk + 2, chunks: make([]prefetchResult, 2)}
	for i := range img.chunks {
		img.chunks[i].ready = make(chan struct{})
	}
	img.chunks[0].ok = true
	close(img.chunks[0].ready)
	img.buf[prefetchChunk-1] = 7
	if b := img.bytes(prefetchChunk-1, 1); len(b) != 1 || b[0] != 7 {
		t.Fatal("ready prefix unavailable")
	}
	result := make(chan []byte, 1)
	go func() { result <- img.bytes(prefetchChunk-1, 2) }()
	select {
	case <-result:
		t.Fatal("returned before second chunk")
	case <-time.After(10 * time.Millisecond):
	}
	img.buf[prefetchChunk] = 9
	img.chunks[1].ok = true
	close(img.chunks[1].ready)
	if !bytes.Equal(<-result, []byte{7, 9}) {
		t.Fatal("wrong cross-chunk bytes")
	}
	img.have = prefetchChunk
	if img.bytes(prefetchChunk-1, 2) != nil {
		t.Fatal("partial prefetch must fall back")
	}
}

func TestPrefetchFailedChunk(t *testing.T) {
	ready := make(chan struct{})
	close(ready)
	img := &fileImage{size: 1, have: 1, chunks: []prefetchResult{{ready: ready}}}
	if img.bytes(0, 1) != nil {
		t.Fatal("failed chunk must fall back")
	}
}

func TestPrefetchDirect(t *testing.T) {
	path := filepath.Join(t.TempDir(), "weights")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	const size = 2*prefetchChunk + 123
	if err = f.Truncate(size); err != nil {
		t.Fatal(err)
	}
	if _, err = f.WriteAt([]byte("end"), size-3); err != nil {
		t.Fatal(err)
	}
	img := startRead(path, size, size)
	if img == nil {
		t.Skip("direct reads unavailable")
	}
	defer img.free()

	if string(img.bytes(size-3, 3)) != "end" {
		t.Fatal("unaligned tail")
	}
	if len(img.bytes(0, 1)) != 1 {
		t.Fatal("missing first chunk")
	}
}
