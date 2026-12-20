package main

import (
	"context"
	"sync"
)

// activity is the work in flight that /busy reports and /busy/cancel ends:
// a synthesis, a live transcription. Unlike a song it lives no longer than
// its request, but a live transcription can last minutes, and a supervisor
// waiting to swap models should be able to say so and offer to end it.
type activity struct {
	mu      sync.Mutex
	next    int
	running map[int]activityEntry
}

type activityEntry struct {
	why    string
	cancel context.CancelFunc
}

// begin records work and returns the call that forgets it.
func (a *activity) begin(why string, cancel context.CancelFunc) (end func()) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.running == nil {
		a.running = map[int]activityEntry{}
	}
	id := a.next
	a.next++
	a.running[id] = activityEntry{why, cancel}
	return func() {
		a.mu.Lock()
		delete(a.running, id)
		a.mu.Unlock()
	}
}

// why names the oldest work running, or "" when none is.
func (a *activity) why() string {
	a.mu.Lock()
	defer a.mu.Unlock()
	best, why := -1, ""
	for id, e := range a.running {
		if best < 0 || id < best {
			best, why = id, e.why
		}
	}
	return why
}

// cancel ends every work running.
func (a *activity) cancel() {
	a.mu.Lock()
	defer a.mu.Unlock()
	for _, e := range a.running {
		e.cancel()
	}
}
