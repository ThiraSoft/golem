//go:build linux

package wan

import (
	"bytes"
	"os"
	"path/filepath"
	"reflect"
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

func TestAheadRoom(t *testing.T) {
	const g = 1 << 30
	for _, c := range []struct{ size, avail, reserve, want int64 }{
		{14 * g, 30 * g, 7 * g, 14 * g}, // all of it fits
		{14 * g, 20 * g, 7 * g, 10 * g}, // the LoRAs' room and the margin come first
		{14 * g, 10 * g, 7 * g, 0},
		{14 * g, 0, 7 * g, 14 * g}, // unknown
	} {
		if got := aheadRoom(c.size, c.avail, c.reserve); got != c.want {
			t.Errorf("aheadRoom(%d, %d, %d) = %d, want %d", c.size/g, c.avail/g, c.reserve/g, got, c.want)
		}
	}
}

func TestPrefetchTrim(t *testing.T) {
	path := filepath.Join(t.TempDir(), "weights")
	const size = 2*prefetchChunk + 123
	data := bytes.Repeat([]byte{5}, size)
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	img := startRead(path, size, size)
	if img == nil {
		t.Skip("direct reads unavailable")
	}
	defer img.free()
	img.trim(prefetchChunk + 10)
	if b := img.bytes(prefetchChunk-4, 4); !bytes.Equal(b, []byte{5, 5, 5, 5}) {
		t.Fatalf("what is kept reads %v", b)
	}
	if img.bytes(prefetchChunk-1, 2) != nil || img.bytes(size-3, 3) != nil {
		t.Fatal("what was given back must come from the disk")
	}
	if img.buf[prefetchChunk] != 0 {
		t.Fatal("the tail's pages are still held")
	}
	img.trim(size) // never grows
	if img.have != prefetchChunk {
		t.Fatal("trim grew the image")
	}
}

func TestCombineTakes(t *testing.T) {
	mk := func() []*LoRA {
		var ls []*LoRA
		for i := float32(1); i < 3; i++ {
			ls = append(ls, &LoRA{deltas: map[string]*loraDelta{"x": {out: 2, in: 1, rank: 1, a: []float32{i}, b: []float32{i, 2 * i}, alpha: 1}}})
		}
		return ls
	}
	kept, taken := mk(), mk()
	want, err := Combine(kept, []float32{1, 0.5})
	if err != nil {
		t.Fatal(err)
	}
	got, err := combine(taken, []float32{1, 0.5}, true)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(want.deltas, got.deltas) {
		t.Fatal("taking the parts changes the whole")
	}
	if len(kept[0].deltas) != 1 || len(taken[0].deltas)+len(taken[1].deltas) != 0 {
		t.Fatal("the parts are not given up, or Combine gave them up")
	}
}
