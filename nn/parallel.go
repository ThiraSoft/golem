package nn

// The workers, and why they spin.
//
// A token is three hundred parallel sections long, each a few hundred
// microseconds apart, and each ends with every core waiting on the slowest.
// Handing those sections to fresh goroutines makes the runtime park and wake
// its threads three hundred times a token, and a wake-up costs tens of
// microseconds — measured on this engine, more than a tenth of the time a token
// takes.
//
// So the workers are made once and kept. Between sections they spin on a
// counter for a few hundred microseconds, which is longer than the gap between
// two sections during generation and short enough that an idle process settles
// down on its own: after that they block on a channel, and the next section
// pays the wake-up it would have paid anyway.
//
// Spinning is only ever right when there is a core to spin on. A worker that
// spins while another goroutine wants the same processor does not wait faster,
// it stops the work from happening: with GOMAXPROCS at one and eight workers
// spinning, a frame of the audio decoder took ten times longer than it does with
// no parallelism at all. So the pool asks the runtime how many processors it may
// use, splits the work that many ways, and lets the workers it did not use park
// at once rather than spin.

import (
	"os"
	"runtime"
	"sync"
	"sync/atomic"
	"time"
)

// spinDefault reads GOLEM_SPIN_US, for measuring; otherwise it is half a
// millisecond. Measured 2026-12-09, gemma-4-E2B Q4_0, 128 tokens, medians of
// four interleaved runs: on the processor 12.56 t/s at the old 56 ms, 12.61
// at 500 us, 12.64 at 100 us, 12.61 at none; on the card, 1024 tokens, 147
// t/s throughout and 9 s of processor time against 5.
func spinDefault() time.Duration {
	if v, err := time.ParseDuration(os.Getenv("GOLEM_SPIN_US") + "us"); err == nil && v >= 0 {
		return v
	}
	return 500 * time.Microsecond
}

// spinFor is how long a worker waits on the counter before blocking: longer
// than the gap between two sections of a token on the processor, and short
// enough that a process whose sections are far apart (a model on the card,
// whose host work comes between two dispatches) does not hold every core
// through the card's turn.
//
// It used to be two hundred thousand turns, meant as a few milliseconds. A
// turn is eight PAUSE instructions, which on an i7-9700K is some 140 cycles
// each: the two hundred thousand turns were 56 ms, so a worker spun through
// any wait shorter than that, and a card-bound model kept seven cores busy
// doing nothing. A time is what the comment meant and what the machine cannot
// stretch.
var spinFor = spinDefault()

// yieldEvery is how many turns of a wait go by between two visits to the
// scheduler.
//
// Asynchronous preemption was meant to be what lets the runtime stop a
// spinning worker, and it almost never can: a turn is eight PAUSE
// instructions in assembly, which is no place to stop a goroutine, and the
// few Go instructions around it are a hundredth of the loop. So a signal
// nearly always lands where it cannot act, and the runtime tries again a
// tenth of a millisecond later. The garbage collector stops the world at
// the start and the end of every cycle, and with seven workers spinning that
// stop took fifty milliseconds, every cycle: laya's short pass ran at a
// quarter of its speed, all of it waiting for the world to stop. Gosched is a
// place the runtime can act at once, and when nothing else wants the core
// it hands it straight back. Sixty-four turns are some fifteen microseconds
// on an i7-9700K.
const yieldEvery = 64

type workers struct {
	count int

	// The section being run. Published by the sequence number: a worker that
	// sees a new sequence sees the fields written before it.
	work      func(start, end int)
	n         int
	chunks    int
	floor     int
	cursor    atomic.Int64
	sequence  atomic.Uint64
	remaining atomic.Int64

	wake     []chan struct{}
	sleeping []atomic.Bool
	// spin says whether a worker that finds nothing to do should wait on the
	// counter or block. It is false whenever the last section used fewer
	// workers than the pool holds, which is exactly when spinning would take a
	// processor from someone who needs it.
	spin atomic.Bool
}

var pool = newWorkers()

func newWorkers() *workers {
	count := runtime.NumCPU()
	w := &workers{
		count:    count,
		wake:     make([]chan struct{}, count),
		sleeping: make([]atomic.Bool, count),
	}
	for i := 1; i < count; i++ {
		w.wake[i] = make(chan struct{}, 1)
		go w.serve(i)
	}
	return w
}

// serve is one worker's whole life: wait for a sequence it has not run, run its
// share of it, and wait again.
func (w *workers) serve(index int) {
	last := uint64(0)
	for {
		spins := 0
		since := time.Now()
		for w.sequence.Load() == last {
			spins++
			if !w.spin.Load() || (spins%yieldEvery == 0 && time.Since(since) > spinFor) {
				w.sleeping[index].Store(true)
				// The section may have been published between the test and the
				// flag; look again before actually blocking.
				if w.sequence.Load() != last {
					w.sleeping[index].Store(false)
					break
				}
				<-w.wake[index]
				w.sleeping[index].Store(false)
				spins = 0
				since = time.Now()
			}
			// A bare spin, not a yield, most of the time: the workers are as
			// many as the cores. But not only a spin: see yieldEvery.
			spinPause()
			if spins%yieldEvery == 0 {
				runtime.Gosched()
			}
		}
		last = w.sequence.Load()

		w.consume()
		w.remaining.Add(-1)
	}
}

// consume takes ranges of tasks until there are none left.
//
// The ranges are handed out rather than divided in advance: rows of a matrix
// are not all equally expensive — some are already in cache, some are not — and
// a core that finished early is worth more taking the next range than waiting
// at the barrier for one that did not.
//
// They also shrink as the work runs out. A fixed range makes the barrier wait
// for one whole range past the moment the fastest core ran dry, which on a chip
// whose cores are not the same speed — an Apple part has performance cores and
// efficiency cores differing by two or three times — is a range taken by the
// slowest core in the room. So each take is a share of what is left rather than
// a constant: large while there is plenty, down to `floor` at the end, where a
// straggler holds up only a few rows. The cost is a compare-and-swap instead of
// a fetch-and-add, paid a few dozen times per section.
func (w *workers) consume() {
	for {
		start := w.cursor.Load()
		if int(start) >= w.n {
			return
		}
		size := int64(w.take(w.n - int(start)))
		if !w.cursor.CompareAndSwap(start, start+size) {
			continue
		}
		w.work(int(start), min(int(start)+int(size), w.n))
	}
}

// take is how many tasks to claim with `left` of them remaining: a share of
// what is left, never below the floor. Dividing by the number of chunks — the
// number of cores the section is meant to fill — leaves each core roughly one
// range per round and ends in a tail of floor-sized ones.
func (w *workers) take(left int) int {
	size := left / w.chunks
	if size < w.floor {
		size = w.floor
	}
	if size > left {
		size = left
	}
	return size
}

// run spreads n tasks over `chunks` chunks and returns when all are done. The
// caller runs the first chunk itself, which is both one fewer hand-off and the
// whole of the work when chunks is one.
func (w *workers) run(n, chunks int, work func(start, end int)) {
	if chunks <= 1 {
		work(0, n)
		return
	}
	// The floor bounds how many times the shared counter is touched: a share of
	// what is left is taken each time, so a floor of a sixteenth of a core's even
	// portion gives a few dozen takes for the whole section.
	floor := n / (chunks * 16)
	if floor < 1 {
		floor = 1
	}
	w.work, w.n, w.chunks, w.floor = work, n, chunks, floor
	w.cursor.Store(0)
	w.spin.Store(chunks >= w.count)
	w.remaining.Store(int64(w.count - 1))
	w.sequence.Add(1)
	for i := 1; i < w.count; i++ {
		if w.sleeping[i].Load() {
			select {
			case w.wake[i] <- struct{}{}:
			default:
			}
		}
	}

	w.consume()

	for spins := 1; w.remaining.Load() != 0; spins++ {
		if w.spin.Load() && spins%yieldEvery != 0 {
			spinPause()
			continue
		}
		runtime.Gosched()
	}
	w.work = nil
}

// parallelMutex serializes the sections: one is in flight at a time, because
// the pool is one.
var parallelMutex sync.Mutex

// InParallel spreads `n` independent tasks over the available cores, provided
// the total work justifies it. It is offered to the packages that have
// splittable work to hand off.
//
// The sections are not reentrant: the work function must not itself call
// InParallel, which nothing in this engine does — the split always happens at
// the outermost loop of a product.
func InParallel(n, totalWork int, work func(start, end int)) {
	// However many workers the pool holds, the runtime decides how many
	// processors this program may use, and that number can change while it
	// runs. Splitting the work more ways than there are processors makes every
	// piece wait for the others through the same core.
	chunks := min(pool.count, runtime.GOMAXPROCS(0))
	if chunks > n {
		chunks = n
	}
	if totalWork < parallelThreshold {
		chunks = 1
	}
	if chunks <= 1 {
		work(0, n)
		return
	}
	parallelMutex.Lock()
	pool.run(n, chunks, work)
	parallelMutex.Unlock()
}
