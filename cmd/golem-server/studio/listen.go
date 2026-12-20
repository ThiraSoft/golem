package studio

// The listen bridge. A browser cannot send a request body as a stream over
// HTTP/1.1 (Chrome refuses it), so the page cannot feed the live
// transcription route itself. It opens a session here instead, posts the
// microphone in pieces, and reads the child's lines as server-sent events;
// the studio holds the one streaming request to the child.

import (
	"bufio"
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"
)

// maxChunk bounds one piece of audio: 200 ms is 9600 bytes.
const maxChunk = 1 << 20

// Listen runs one live transcription session at a time.
type Listen struct {
	r *Router
	// idle ends a session no piece has reached for that long: a page closed
	// mid-sentence would otherwise hold the card.
	idle time.Duration

	mu   sync.Mutex
	sess *listenSession
}

type listenSession struct {
	id    string
	pw    *io.PipeWriter
	timer *time.Timer
	once  sync.Once

	mu    sync.Mutex
	lines []string
	done  bool
	more  chan struct{} // closed and replaced when a line arrives or the stream ends
}

func NewListen(r *Router) *Listen { return &Listen{r: r, idle: 10 * time.Second} }

// Mount adds the routes to mux.
func (l *Listen) Mount(mux *http.ServeMux) {
	mux.HandleFunc("POST /studio/api/listen", l.open)
	mux.HandleFunc("POST /studio/api/listen/{id}/audio", l.audio)
	mux.HandleFunc("GET /studio/api/listen/{id}/events", l.events)
	mux.HandleFunc("POST /studio/api/listen/{id}/end", l.end)
	mux.HandleFunc("GET /studio/api/listen/{id}", l.state)
}

// state says whether a session still runs, for a page coming back to one.
func (l *Listen) state(w http.ResponseWriter, req *http.Request) {
	if l.session(req.PathValue("id")) == nil {
		refuse(w, http.StatusNotFound, "no such transcription")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"id": req.PathValue("id"), "running": true})
}

var liveClient = &http.Client{}

func (l *Listen) open(w http.ResponseWriter, req *http.Request) {
	l.mu.Lock()
	busy := l.sess != nil
	l.mu.Unlock()
	if busy {
		refuse(w, http.StatusConflict, "another transcription is running")
		return
	}
	e, err := l.r.resolve(liveRoute, req.URL.Query().Get("model"))
	var wrong *ErrWrongFamily
	if errors.As(err, &wrong) {
		refuse(w, http.StatusBadRequest, err.Error())
		return
	}
	if err != nil {
		refuse(w, http.StatusNotFound, err.Error())
		return
	}
	addr, release, status, err := l.r.ensure(req.Context(), e)
	if err != nil {
		if status != 0 {
			refuse(w, status, err.Error())
		}
		return
	}
	pr, pw := io.Pipe()
	ctx, cancel := context.WithCancel(context.Background())
	out, _ := http.NewRequestWithContext(ctx, http.MethodPost, "http://"+addr+liveRoute, pr)
	out.Header.Set("Content-Type", "application/octet-stream")
	resp, err := liveClient.Do(out)
	if err != nil {
		cancel()
		pw.Close()
		release()
		refuse(w, http.StatusBadGateway, fmt.Sprintf("%s: %v", e.ID, err))
		return
	}
	if resp.StatusCode != http.StatusOK {
		// The child's refusal (another stream, no model) as it wrote it.
		w.Header().Set("Content-Type", resp.Header.Get("Content-Type"))
		w.WriteHeader(resp.StatusCode)
		io.Copy(w, io.LimitReader(resp.Body, 4096))
		resp.Body.Close()
		cancel()
		pw.Close()
		release()
		return
	}

	var b [8]byte
	rand.Read(b[:])
	s := &listenSession{id: hex.EncodeToString(b[:]), pw: pw, more: make(chan struct{})}
	l.mu.Lock()
	if l.sess != nil {
		// Another page opened one while this one waited for the card.
		l.mu.Unlock()
		resp.Body.Close()
		cancel()
		pw.Close()
		release()
		refuse(w, http.StatusConflict, "another transcription is running")
		return
	}
	l.sess = s
	s.timer = time.AfterFunc(l.idle, s.finish)
	l.mu.Unlock()

	go func() {
		defer func() {
			resp.Body.Close()
			cancel()
			release()
			s.finish()
			s.timer.Stop()
			s.push("", true)
			l.mu.Lock()
			if l.sess == s {
				l.sess = nil
			}
			l.mu.Unlock()
		}()
		sc := bufio.NewScanner(resp.Body)
		for sc.Scan() {
			s.push(sc.Text(), false)
		}
	}()
	writeJSON(w, http.StatusOK, map[string]string{"id": s.id})
}

// finish tells the child the speech has ended.
func (s *listenSession) finish() { s.once.Do(func() { s.pw.Close() }) }

func (s *listenSession) push(line string, done bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.done {
		return
	}
	if line != "" {
		s.lines = append(s.lines, line)
	}
	s.done = done
	close(s.more)
	s.more = make(chan struct{})
}

func (l *Listen) session(id string) *listenSession {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.sess != nil && l.sess.id == id {
		return l.sess
	}
	return nil
}

func (l *Listen) audio(w http.ResponseWriter, req *http.Request) {
	s := l.session(req.PathValue("id"))
	if s == nil {
		refuse(w, http.StatusNotFound, "no such transcription")
		return
	}
	b, err := io.ReadAll(http.MaxBytesReader(w, req.Body, maxChunk))
	if err != nil {
		var tooBig *http.MaxBytesError
		if errors.As(err, &tooBig) {
			refuse(w, http.StatusRequestEntityTooLarge, fmt.Sprintf("a piece of audio is at most %d bytes", maxChunk))
			return
		}
		refuse(w, http.StatusBadRequest, err.Error())
		return
	}
	// The idle clock stops while the piece is written: a child still
	// working through what came before is not silence.
	s.timer.Stop()
	_, err = s.pw.Write(b)
	s.timer.Reset(l.idle)
	if err != nil {
		refuse(w, http.StatusGone, "the transcription has ended")
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (l *Listen) end(w http.ResponseWriter, req *http.Request) {
	if s := l.session(req.PathValue("id")); s != nil {
		s.finish()
	}
	w.WriteHeader(http.StatusNoContent)
}

// events relays the child's lines as server-sent events, from the first,
// and ends with the stream.
func (l *Listen) events(w http.ResponseWriter, req *http.Request) {
	s := l.session(req.PathValue("id"))
	if s == nil {
		refuse(w, http.StatusNotFound, "no such transcription")
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.WriteHeader(http.StatusOK)
	flusher, _ := w.(http.Flusher)
	// Each line carries its number: an EventSource that reconnects says the
	// last it saw, and gets what came after rather than the whole again.
	sent := 0
	if n, err := strconv.Atoi(req.Header.Get("Last-Event-ID")); err == nil && n > 0 {
		sent = n
	}
	for {
		s.mu.Lock()
		lines, done, more := s.lines[min(sent, len(s.lines)):], s.done, s.more
		s.mu.Unlock()
		for _, line := range lines {
			sent++
			fmt.Fprintf(w, "id: %d\ndata: %s\n\n", sent, strings.TrimSpace(line))
		}
		if flusher != nil {
			flusher.Flush()
		}
		if done {
			return
		}
		select {
		case <-more:
		case <-req.Context().Done():
			return
		}
	}
}
