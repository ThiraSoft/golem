package studio

import (
	"encoding/json"
	"net/http"
	"sync"
)

// Event is one message to the page: kind "child", "download" or "catalog".
type Event struct {
	Kind string `json:"kind"`
	Data any    `json:"data"`
}

// Hub fans events out to the pages listening, as server-sent events.
type Hub struct {
	mu       sync.Mutex
	subs     map[chan []byte]struct{}
	snapshot func() []Event
	closed   chan struct{}
	once     sync.Once
}

func NewHub() *Hub { return &Hub{subs: map[chan []byte]struct{}{}, closed: make(chan struct{})} }

// Close ends every stream, at shutdown.
func (h *Hub) Close() { h.once.Do(func() { close(h.closed) }) }

// SetSnapshot sets what a new listener gets first: the state as it is now.
func (h *Hub) SetSnapshot(f func() []Event) {
	h.mu.Lock()
	h.snapshot = f
	h.mu.Unlock()
}

// Publish never blocks: a listener that does not keep up loses events, not
// the publisher its time. The next event or a reload brings it level.
func (h *Hub) Publish(e Event) {
	b, err := json.Marshal(e)
	if err != nil {
		return
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	for c := range h.subs {
		select {
		case c <- b:
		default:
		}
	}
}

func (h *Hub) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	flusher, _ := w.(http.Flusher)
	c := make(chan []byte, 64)
	h.mu.Lock()
	h.subs[c] = struct{}{}
	snapshot := h.snapshot
	h.mu.Unlock()
	defer func() {
		h.mu.Lock()
		delete(h.subs, c)
		h.mu.Unlock()
	}()

	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.WriteHeader(http.StatusOK)
	send := func(b []byte) bool {
		if _, err := w.Write(append(append([]byte("data: "), b...), '\n', '\n')); err != nil {
			return false
		}
		if flusher != nil {
			flusher.Flush()
		}
		return true
	}
	if snapshot != nil {
		for _, e := range snapshot() {
			if b, err := json.Marshal(e); err == nil && !send(b) {
				return
			}
		}
	}
	if flusher != nil {
		flusher.Flush()
	}
	for {
		select {
		case <-r.Context().Done():
			return
		case <-h.closed:
			return
		case b := <-c:
			if !send(b) {
				return
			}
		}
	}
}
