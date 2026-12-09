package vk

// Reading the cached blocks' experts into the page cache at load.
//
// A block whose stacks are not on the card serves its cache's misses from the
// file, and the first prompts after a start find the file on the disk: a
// miss is then a read of a megabyte at random, and the first prefill ran at
// a third of its warm speed (80 against 290 tokens a second on Qwen4-35B-A3B,
// 2026-12-09). When the page cache can hold every cached stack (planPages),
// the stacks are read once, whole and in order, in the background: the model
// answers at once, and its misses turn from disk reads into memory copies as
// the reading goes. Where the memory cannot hold them, reading them would
// only push out what the misses read last, so nothing is read.
//
// The reading gives way to the model: while a pass runs only one reader goes
// on, because four of them beside a prompt's own misses made that prompt's
// prefill half again slower (16 s against 24 on promptA, cold).

import (
	"io"
	"sync"
	"sync/atomic"
	"time"
)

// preloadChunk is one read: large enough that the disk streams.
const preloadChunk = 8 << 20

// preloadReaders is how many stacks are read at once.
const preloadReaders = 4

type preload struct {
	stop          atomic.Bool
	busy          atomic.Int32 // passes running
	done          chan struct{}
	bytes         atomic.Int64
	started, took time.Time
}

// PreloadQwen4 starts reading every cached block's stacks into the page
// cache, unless the plan found the memory too small for them or
// GOLEM_QWEN4_PRELOAD=0. It returns at once; WaitQwen4Preload waits.
func (p *QwenPipeline) PreloadQwen4() {
	q := p.q4
	if q == nil || !q.keepPages || q.preload != nil {
		return
	}
	if v, ok := envSet("GOLEM_QWEN4_PRELOAD"); ok && v == 0 {
		return
	}
	type job struct {
		r      io.ReaderAt
		off, n int64
	}
	var jobs []job
	for _, b := range q.ffn {
		if b == nil || b.resident {
			continue
		}
		for _, src := range b.src {
			if src.file.File != nil {
				jobs = append(jobs, job{src.file.File, src.file.Offset, int64(len(src.data))})
			}
		}
	}
	if len(jobs) == 0 {
		return
	}
	pl := &preload{done: make(chan struct{}), started: time.Now()}
	q.preload = pl
	next := atomic.Int64{}
	var wg sync.WaitGroup
	for reader := range min(preloadReaders, len(jobs)) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			buf := make([]byte, preloadChunk)
			for {
				i := int(next.Add(1) - 1)
				if i >= len(jobs) {
					return
				}
				j := jobs[i]
				for at := int64(0); at < j.n; at += preloadChunk {
					for reader > 0 && pl.busy.Load() > 0 && !pl.stop.Load() {
						time.Sleep(5 * time.Millisecond)
					}
					if pl.stop.Load() {
						return
					}
					n, _ := j.r.ReadAt(buf[:min(preloadChunk, j.n-at)], j.off+at)
					pl.bytes.Add(int64(n))
				}
			}
		}()
	}
	go func() {
		wg.Wait()
		pl.took = time.Now()
		close(pl.done)
	}()
}

// WaitQwen4Preload waits for the reading PreloadQwen4 started, and answers
// how much it read and how long it took; nothing when none was started.
func (p *QwenPipeline) WaitQwen4Preload() (bytes int64, took time.Duration) {
	if p.q4 == nil || p.q4.preload == nil {
		return 0, 0
	}
	pl := p.q4.preload
	<-pl.done
	return pl.bytes.Load(), pl.took.Sub(pl.started)
}

// enter and leave bracket a pass, for the readers to give way.
func (pl *preload) enter() {
	if pl != nil {
		pl.busy.Add(1)
	}
}

func (pl *preload) leave() {
	if pl != nil {
		pl.busy.Add(-1)
	}
}

func (pl *preload) close() {
	if pl == nil {
		return
	}
	pl.stop.Store(true)
	<-pl.done
}
