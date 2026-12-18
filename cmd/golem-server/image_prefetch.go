package main

import (
	"io"
	"os"
	"sync"
)

// Warm the page cache for the DiT while the text encoder and VAE open.
// The real loader still validates the checkpoint and handles all errors.
// Independent ranges give the SSD several requests in flight without
// retaining a second model in RAM.
func prefetchDiT(path string) {
	f, err := os.Open(path)
	if err != nil {
		return
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil || !st.Mode().IsRegular() || imageModelCached(f, st.Size()) {
		return
	}
	warmRanges(f, st.Size())
}

func warmRanges(f io.ReaderAt, size int64) {
	const chunk = 2 << 20
	const lanes = 4
	span := ((size + lanes*chunk - 1) / (lanes * chunk)) * chunk
	var wg sync.WaitGroup
	for start := int64(0); start < size; start += span {
		wg.Add(1)
		go func() {
			defer wg.Done()
			buf := make([]byte, chunk)
			for at := start; at < min(start+span, size); at += chunk {
				if _, err := f.ReadAt(buf[:min(chunk, size-at)], at); err != nil {
					return
				}
			}
		}()
	}
	wg.Wait()
}
