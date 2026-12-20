package studio

import (
	"bufio"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func readEvent(t *testing.T, r *bufio.Reader) string {
	t.Helper()
	for {
		line, err := r.ReadString('\n')
		if err != nil {
			t.Fatal(err)
		}
		if strings.HasPrefix(line, "data: ") {
			return strings.TrimSpace(strings.TrimPrefix(line, "data: "))
		}
	}
}

func TestHubDeliversSnapshotThenEvents(t *testing.T) {
	h := NewHub()
	h.SetSnapshot(func() []Event { return []Event{{Kind: "child", Data: "snap"}} })
	srv := httptest.NewServer(h)
	defer srv.Close()
	resp, err := http.Get(srv.URL)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if ct := resp.Header.Get("Content-Type"); ct != "text/event-stream" {
		t.Fatalf("content type %q", ct)
	}
	r := bufio.NewReader(resp.Body)
	if got := readEvent(t, r); got != `{"kind":"child","data":"snap"}` {
		t.Fatalf("snapshot %s", got)
	}
	// The subscriber is registered before the snapshot is written.
	h.Publish(Event{Kind: "download", Data: 1})
	if got := readEvent(t, r); got != `{"kind":"download","data":1}` {
		t.Fatalf("event %s", got)
	}
}

func TestHubSlowSubscriberDoesNotBlock(t *testing.T) {
	h := NewHub()
	srv := httptest.NewServer(h)
	defer srv.Close()
	resp, err := http.Get(srv.URL) // never read
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	start := time.Now()
	for i := 0; i < 1000; i++ {
		h.Publish(Event{Kind: "download", Data: strings.Repeat("x", 1000)})
	}
	if d := time.Since(start); d > 100*time.Millisecond {
		t.Fatalf("1000 publishes took %v", d)
	}
}

// Close ends every stream, so that a shutdown does not wait on open pages.
func TestHubCloseEndsStreams(t *testing.T) {
	h := NewHub()
	srv := httptest.NewServer(h)
	defer srv.Close()
	resp, err := http.Get(srv.URL)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	h.Close()
	done := make(chan struct{})
	go func() { io.Copy(io.Discard, resp.Body); close(done) }()
	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatal("stream still open after Close")
	}
}
