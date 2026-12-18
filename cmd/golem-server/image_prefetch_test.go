package main

import (
	"sort"
	"sync"
	"testing"
)

type rangeLog struct {
	sync.Mutex
	spans [][2]int64
}

func (l *rangeLog) ReadAt(buf []byte, at int64) (int, error) {
	l.Lock()
	defer l.Unlock()
	l.spans = append(l.spans, [2]int64{at, int64(len(buf))})
	return len(buf), nil
}

func TestWarmRanges(t *testing.T) {
	for _, size := range []int64{0, 31, 8 << 20, 19<<20 + 77} {
		var log rangeLog
		warmRanges(&log, size)
		spans := log.spans
		sort.Slice(spans, func(i, j int) bool { return spans[i][0] < spans[j][0] })
		var end int64
		for _, s := range spans {
			if s[0] != end || s[1] <= 0 {
				t.Fatalf("size %d: unexpected range %v after %d bytes", size, s, end)
			}
			end += s[1]
		}
		if end != size {
			t.Fatalf("read %d bytes for size %d", end, size)
		}
	}
}
