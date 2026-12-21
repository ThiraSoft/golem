package studio

import (
	"bytes"
	"context"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

// listenHub collects the hub's events as their JSON.
func listenHub(h *Hub) chan []byte {
	c := make(chan []byte, 256)
	h.mu.Lock()
	h.subs[c] = struct{}{}
	h.mu.Unlock()
	return c
}

func sawIdle(c chan []byte) bool {
	for {
		select {
		case b := <-c:
			if bytes.Contains(b, []byte(`"kind":"idle"`)) {
				return true
			}
		default:
			return false
		}
	}
}

func startIdle(t *testing.T, r *Router, d time.Duration) {
	t.Helper()
	r.idleEvery = 20 * time.Millisecond
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	go r.idleLoop(ctx, d)
}

func TestIdleReleases(t *testing.T) {
	f := newRouterFixture(t, time.Minute)
	events := listenHub(f.r.hub)
	call(t, f.r, "/v1/chat/completions", `{"model":"a"}`)
	pid := pidOf(t, f.a)
	startIdle(t, f.r, 100*time.Millisecond)
	time.Sleep(500 * time.Millisecond)
	if st := f.s.State(); st.State != "stopped" || alive(pid) {
		t.Fatalf("not released: %+v, alive %v", st, alive(pid))
	}
	if !sawIdle(events) {
		t.Fatal("no idle event")
	}
}

func TestIdleNotDuringRequest(t *testing.T) {
	f := newRouterFixture(t, time.Minute)
	call(t, f.r, "/v1/chat/completions", `{"model":"a"}`)
	srv := httptest.NewServer(f.r)
	defer srv.Close()
	done := make(chan struct{})
	go func() {
		defer close(done)
		resp, err := http.Post(srv.URL+"/slow?ms=600&model=a", "application/json", bytes.NewReader([]byte(`{"model":"a"}`)))
		if err == nil {
			resp.Body.Close()
		}
	}()
	time.Sleep(50 * time.Millisecond)
	startIdle(t, f.r, 100*time.Millisecond)
	time.Sleep(400 * time.Millisecond)
	if st := f.s.State(); st.State != "ready" {
		t.Fatalf("released during a request: %+v", st)
	}
	<-done
	time.Sleep(400 * time.Millisecond)
	if st := f.s.State(); st.State != "stopped" {
		t.Fatalf("not released after the request: %+v", st)
	}
}

func TestIdleNotWhileBusy(t *testing.T) {
	f := newRouterFixtureArgs(t, time.Minute, []string{"-fake-busy", "10s"}, nil)
	call(t, f.r, "/v1/chat/completions", `{"model":"a"}`)
	startIdle(t, f.r, 100*time.Millisecond)
	time.Sleep(500 * time.Millisecond)
	if st := f.s.State(); st.State != "ready" {
		t.Fatalf("released while busy: %+v", st)
	}
}

func TestIdleNotWithQueuedChange(t *testing.T) {
	f := newRouterFixtureArgs(t, time.Minute, []string{"-fake-busy", "600ms"}, nil)
	events := listenHub(f.r.hub)
	call(t, f.r, "/v1/chat/completions", `{"model":"a"}`)
	srv := httptest.NewServer(f.r)
	defer srv.Close()
	startIdle(t, f.r, 50*time.Millisecond)
	got := postAsync(srv.URL+"/v1/images/generations", `{"model":"b"}`)
	resp := <-got
	if resp == nil || resp.Header.Get("X-Fake-Entry") != "b" {
		t.Fatalf("b: %v", resp)
	}
	if sawIdle(events) {
		t.Fatal("a was idle-released with a change queued")
	}
}

func TestRequestAsIdleFiresReloads(t *testing.T) {
	f := newRouterFixture(t, time.Minute)
	call(t, f.r, "/v1/chat/completions", `{"model":"a"}`)
	time.Sleep(30 * time.Millisecond)
	if !f.s.StopIdle(10 * time.Millisecond) {
		t.Fatalf("not stopped: %+v", f.s.State())
	}
	if rec := call(t, f.r, "/v1/chat/completions", `{"model":"a"}`); rec.Code != http.StatusOK {
		t.Fatalf("%d %s", rec.Code, rec.Body)
	}
}

func TestStopIdleKeepsARecentChild(t *testing.T) {
	f := newRouterFixture(t, time.Minute)
	call(t, f.r, "/v1/chat/completions", `{"model":"a"}`)
	if f.s.StopIdle(time.Hour) {
		t.Fatal("stopped a child used just now")
	}
	_, release, _ := f.s.Acquire()
	time.Sleep(30 * time.Millisecond)
	if f.s.StopIdle(10 * time.Millisecond) {
		t.Fatal("stopped a child with a request in flight")
	}
	release()
}

func TestIdleZeroNever(t *testing.T) {
	f := newRouterFixture(t, time.Minute)
	call(t, f.r, "/v1/chat/completions", `{"model":"a"}`)
	f.r.idleEvery = 20 * time.Millisecond
	done := make(chan struct{})
	go func() { f.r.idleLoop(context.Background(), 0); close(done) }()
	select {
	case <-done:
	case <-time.After(300 * time.Millisecond):
		t.Fatal("-idle 0 runs a loop")
	}
	if st := f.s.State(); st.State != "ready" {
		t.Fatalf("%+v", st)
	}
}
