package studio

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/coder/websocket"
)

// TestHelperChild is not a test: run with GOLEM_STUDIO_FAKE_CHILD set, the
// test binary plays a child golem-server. Its flags come after "--":
//
//	-fake-entry ID       answer every request with X-Fake-Entry: ID
//	-fake-delay D        wait D before listening
//	-fake-ignore-term    ignore SIGTERM
//	-fake-fail           print "cannot open the model" and exit 1
//	-fake-exit-after D   print "boom" and exit D after listening
//	-fake-pidfile PATH   write the pid there
//	-fake-busy-500       answer /busy with a 500
//	-fake-busy D         report "1 song running" on /busy for D after
//	                     listening, or until POST /busy/cancel
//	-addr ADDR           as golem-server's
//
// It serves /busy, /busy/cancel, /v1/models, /health, /slow?ms=N (answers after N ms),
// /stream (five chunks 100 ms apart) and /v1/face/live (a WebSocket of
// frames, one every 30 ms).
func TestHelperChild(t *testing.T) {
	if os.Getenv("GOLEM_STUDIO_FAKE_CHILD") == "" {
		t.Skip("the fake child, run by the supervisor tests")
	}
	args := os.Args
	for i, a := range args {
		if a == "--" {
			args = args[i+1:]
			break
		}
	}
	var entry, pidfile, addr string
	var delay, exitAfter, busyFor time.Duration
	ignoreTerm, busy500 := false, false
	for i := 0; i < len(args); i++ {
		switch args[i] {
		case "-fake-entry":
			// A group passes one per member: the child answers as all of them.
			i++
			if entry != "" {
				entry += "+"
			}
			entry += args[i]
		case "-fake-delay":
			i++
			delay, _ = time.ParseDuration(args[i])
		case "-fake-ignore-term":
			ignoreTerm = true
		case "-fake-fail":
			fmt.Fprintln(os.Stderr, "cannot open the model")
			os.Exit(1)
		case "-fake-exit-after":
			i++
			exitAfter, _ = time.ParseDuration(args[i])
		case "-fake-busy-500":
			busy500 = true
		case "-fake-busy":
			i++
			busyFor, _ = time.ParseDuration(args[i])
		case "-fake-pidfile":
			i++
			pidfile = args[i]
		case "-addr":
			i++
			addr = args[i]
		}
	}
	if ignoreTerm {
		signal.Ignore(syscall.SIGTERM)
	}
	if pidfile != "" {
		os.WriteFile(pidfile, []byte(strconv.Itoa(os.Getpid())), 0o644)
	}
	fmt.Fprintln(os.Stderr, "fake child starting")
	time.Sleep(delay)
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	fmt.Fprintf(os.Stderr, "listening on http://%s/v1 - fake\n", ln.Addr())
	if exitAfter > 0 {
		go func() {
			time.Sleep(exitAfter)
			fmt.Fprintln(os.Stderr, "boom")
			os.Exit(3)
		}()
	}
	var busyMu sync.Mutex
	var liveCancel context.CancelFunc
	liveRunning := false
	busyUntil := time.Now().Add(busyFor)
	busy := func(w http.ResponseWriter) {
		busyMu.Lock()
		b := time.Now().Before(busyUntil)
		live := liveRunning
		busyMu.Unlock()
		why := ""
		if b {
			why = "1 song running"
		} else if live {
			b, why = true, "transcribing"
		}
		fmt.Fprintf(w, `{"busy":%t,"why":%q}`, b, why)
	}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /busy", func(w http.ResponseWriter, r *http.Request) {
		if busy500 {
			http.Error(w, "boom", http.StatusInternalServerError)
			return
		}
		busy(w)
	})
	mux.HandleFunc("POST /busy/cancel", func(w http.ResponseWriter, r *http.Request) {
		busyMu.Lock()
		busyUntil = time.Time{}
		if liveCancel != nil {
			liveCancel()
		}
		busyMu.Unlock()
		busy(w)
	})
	// A live transcription: full duplex, a line per read of the body, busy
	// ("transcribing") while it runs, ended by /busy/cancel.
	mux.HandleFunc("POST /v1/audio/transcriptions/stream", func(w http.ResponseWriter, r *http.Request) {
		ctx, cancel := context.WithCancel(r.Context())
		defer cancel()
		busyMu.Lock()
		liveCancel = cancel
		liveRunning = true
		busyMu.Unlock()
		defer func() {
			busyMu.Lock()
			liveRunning = false
			busyMu.Unlock()
		}()
		rc := http.NewResponseController(w)
		rc.EnableFullDuplex()
		w.Header().Set("X-Fake-Entry", entry)
		w.WriteHeader(http.StatusOK)
		rc.Flush()
		read := make(chan []byte)
		go func() {
			defer close(read)
			buf := make([]byte, 4096)
			for {
				n, err := r.Body.Read(buf)
				if n > 0 {
					read <- append([]byte(nil), buf[:n]...)
				}
				if err != nil {
					return
				}
			}
		}()
		total := 0
		for {
			select {
			case b, ok := <-read:
				if !ok {
					fmt.Fprintf(w, "{\"final\":\"%d bytes\"}\n", total)
					return
				}
				total += len(b)
				fmt.Fprintf(w, "{\"text\":%q}\n", b)
				rc.Flush()
			case <-ctx.Done():
				fmt.Fprintln(w, `{"error":"cancelled"}`)
				return
			}
		}
	})
	// A face: frames forever, whatever the client sends.
	mux.HandleFunc("GET /v1/face/live", func(w http.ResponseWriter, r *http.Request) {
		c, err := websocket.Accept(w, r, &websocket.AcceptOptions{InsecureSkipVerify: true})
		if err != nil {
			return
		}
		defer c.CloseNow()
		ctx, cancel := context.WithCancel(r.Context())
		defer cancel()
		go func() {
			defer cancel()
			for {
				if _, _, err := c.Read(ctx); err != nil {
					return
				}
			}
		}()
		for i := 0; ; i++ {
			if err := c.Write(ctx, websocket.MessageBinary, []byte(entry+" frame "+strconv.Itoa(i))); err != nil {
				return
			}
			time.Sleep(30 * time.Millisecond)
		}
	})
	mux.HandleFunc("/slow", func(w http.ResponseWriter, r *http.Request) {
		ms, _ := strconv.Atoi(r.URL.Query().Get("ms"))
		time.Sleep(time.Duration(ms) * time.Millisecond)
		w.Header().Set("X-Fake-Entry", entry)
	})
	mux.HandleFunc("/stream", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("X-Fake-Entry", entry)
		for i := 0; i < 5; i++ {
			fmt.Fprintf(w, "chunk %d\n", i)
			w.(http.Flusher).Flush()
			time.Sleep(100 * time.Millisecond)
		}
	})
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("X-Fake-Entry", entry)
		fmt.Fprintf(w, `{"entry":%q,"path":%q}`, entry, r.URL.Path)
	})
	http.Serve(ln, mux)
	os.Exit(0)
}

// fakeEntry is an entry whose child is the fake above.
func fakeEntry(t *testing.T, id string, extra ...string) Entry {
	pidfile := filepath.Join(t.TempDir(), id+".pid")
	return Entry{ID: id, Family: "chat", Args: append([]string{"-fake-entry", id, "-fake-pidfile", pidfile}, extra...)}
}

func pidOf(t *testing.T, e Entry) int {
	t.Helper()
	for i, a := range e.Args {
		if a == "-fake-pidfile" {
			b, err := os.ReadFile(e.Args[i+1])
			if err != nil {
				return 0
			}
			pid, _ := strconv.Atoi(string(b))
			return pid
		}
	}
	return 0
}

func alive(pid int) bool { return pid > 0 && syscall.Kill(pid, 0) == nil }

func newFakeSupervisor(t *testing.T) *Supervisor {
	t.Helper()
	t.Setenv("GOLEM_STUDIO_FAKE_CHILD", "1")
	s := NewSupervisor(os.Args[0], t.TempDir(), Overrides{}, NewHub())
	s.argv0 = []string{os.Args[0], "-test.run=^TestHelperChild$", "--"}
	t.Cleanup(func() { s.Stop() })
	return s
}

func TestLoadReady(t *testing.T) {
	s := newFakeSupervisor(t)
	a := fakeEntry(t, "a")
	if err := s.Load(context.Background(), a); err != nil {
		t.Fatalf("%v\n%s", err, strings.Join(s.Log(), "\n"))
	}
	st := s.State()
	if st.State != "ready" || st.ID != "a" || st.LoadSeconds <= 0 {
		t.Fatalf("%+v", st)
	}
	addr, release, ok := s.Acquire()
	if !ok {
		t.Fatal("not acquired")
	}
	defer release()
	resp, err := http.Get("http://" + addr + "/x")
	if err != nil || resp.Header.Get("X-Fake-Entry") != "a" {
		t.Fatalf("%v %v", resp, err)
	}
	resp.Body.Close()
	// The same entry again is no restart.
	pid := pidOf(t, a)
	release()
	if err := s.Load(context.Background(), a); err != nil || pidOf(t, a) != pid {
		t.Fatalf("reloaded: %v", err)
	}
}

func TestSwitchReapsFirst(t *testing.T) {
	s := newFakeSupervisor(t)
	a, b := fakeEntry(t, "a"), fakeEntry(t, "b", "-fake-delay", "300ms")
	if err := s.Load(context.Background(), a); err != nil {
		t.Fatal(err)
	}
	pidA := pidOf(t, a)
	done := make(chan error)
	go func() { done <- s.Load(context.Background(), b) }()
	for {
		if pidOf(t, b) != 0 && alive(pidA) {
			t.Fatal("b started while a was alive")
		}
		select {
		case err := <-done:
			if err != nil {
				t.Fatal(err)
			}
			if alive(pidA) {
				t.Fatal("a alive")
			}
			return
		case <-time.After(5 * time.Millisecond):
		}
	}
}

func TestStopKillsStubbornChild(t *testing.T) {
	s := newFakeSupervisor(t)
	s.termGrace = 500 * time.Millisecond
	a := fakeEntry(t, "a", "-fake-ignore-term")
	if err := s.Load(context.Background(), a); err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	if err := s.Stop(); err != nil {
		t.Fatal(err)
	}
	if time.Since(start) > 2*time.Second || alive(pidOf(t, a)) {
		t.Fatal("stubborn child not killed in time")
	}
	if st := s.State(); st.State != "stopped" {
		t.Fatalf("%+v", st)
	}
}

func TestStopWhileStarting(t *testing.T) {
	s := newFakeSupervisor(t)
	a := fakeEntry(t, "a", "-fake-delay", "1h")
	done := make(chan error)
	go func() { done <- s.Load(context.Background(), a) }()
	for pidOf(t, a) == 0 {
		time.Sleep(5 * time.Millisecond)
	}
	start := time.Now()
	if err := s.Stop(); err != nil {
		t.Fatal(err)
	}
	if err := <-done; err == nil {
		t.Fatal("Load succeeded")
	}
	if time.Since(start) > time.Second || alive(pidOf(t, a)) {
		t.Fatal("not stopped at once")
	}
	if st := s.State(); st.State != "stopped" {
		t.Fatalf("after a stop: %+v", st)
	}
}

func TestChildCrashFails(t *testing.T) {
	s := newFakeSupervisor(t)
	a := fakeEntry(t, "a", "-fake-exit-after", "300ms")
	if err := s.Load(context.Background(), a); err != nil {
		t.Fatal(err)
	}
	deadline := time.Now().Add(3 * time.Second)
	for s.State().State != "failed" {
		if time.Now().After(deadline) {
			t.Fatalf("%+v", s.State())
		}
		time.Sleep(10 * time.Millisecond)
	}
	if st := s.State(); st.Error != "boom" {
		t.Fatalf("%+v", st)
	}
	if log := strings.Join(s.Log(), "\n"); !strings.Contains(log, "boom") {
		t.Fatalf("log %q", log)
	}
	if _, _, ok := s.Acquire(); ok {
		t.Fatal("acquired a dead child")
	}
}

func TestLoadBusy(t *testing.T) {
	s := newFakeSupervisor(t)
	a, b := fakeEntry(t, "a"), fakeEntry(t, "b")
	if err := s.Load(context.Background(), a); err != nil {
		t.Fatal(err)
	}
	_, release, _ := s.Acquire()
	if err := s.Load(context.Background(), b); !errors.Is(err, ErrBusy) {
		t.Fatalf("err %v", err)
	}
	if st := s.State(); st.ID != "a" || st.State != "ready" {
		t.Fatalf("%+v", st)
	}
	idle := make(chan error)
	go func() { idle <- s.WaitIdle(context.Background()) }()
	select {
	case <-idle:
		t.Fatal("idle while a request is in flight")
	case <-time.After(50 * time.Millisecond):
	}
	release()
	if err := <-idle; err != nil {
		t.Fatal(err)
	}
	if err := s.Load(context.Background(), b); err != nil {
		t.Fatal(err)
	}
}

func TestConcurrentLoadsOneChild(t *testing.T) {
	s := newFakeSupervisor(t)
	a, b := fakeEntry(t, "a"), fakeEntry(t, "b")
	var wg sync.WaitGroup
	for _, e := range []Entry{a, b, a, b} {
		wg.Add(1)
		go func() { defer wg.Done(); s.Load(context.Background(), e) }()
	}
	stop := make(chan struct{})
	go func() { wg.Wait(); close(stop) }()
	for {
		if alive(pidOf(t, a)) && alive(pidOf(t, b)) {
			// A pid file outlives its process: check the state is not a race
			// with a reaped child whose pid was reused.
			if s.State().State == "ready" {
				t.Fatal("two children alive")
			}
		}
		select {
		case <-stop:
			return
		case <-time.After(2 * time.Millisecond):
		}
	}
}

func TestShutdownKillsChild(t *testing.T) {
	s := newFakeSupervisor(t)
	a := fakeEntry(t, "a")
	if err := s.Load(context.Background(), a); err != nil {
		t.Fatal(err)
	}
	if err := s.Stop(); err != nil {
		t.Fatal(err)
	}
	if alive(pidOf(t, a)) {
		t.Fatal("child alive after Stop")
	}
}

// A child of the on-demand server must not pick up a family from the
// environment the parent ignores: GOLEM_MODEL with -krea2 would refuse.
func TestChildEnvWithoutFamilies(t *testing.T) {
	t.Setenv("GOLEM_MODEL", "/some/model.gguf")
	t.Setenv("GOLEM_KEEP_ME", "1")
	env := childEnv(os.Environ())
	joined := strings.Join(env, "\n")
	if strings.Contains(joined, "GOLEM_MODEL=") || !strings.Contains(joined, "GOLEM_KEEP_ME=1") {
		t.Fatalf("%v", env)
	}
}

// Once closed, the supervisor starts nothing: a change queued at shutdown
// must not leave a child behind the parent.
func TestLoadAfterCloseRefused(t *testing.T) {
	s := newFakeSupervisor(t)
	a := fakeEntry(t, "a")
	if err := s.Load(context.Background(), a); err != nil {
		t.Fatal(err)
	}
	s.Close()
	if alive(pidOf(t, a)) {
		t.Fatal("child alive after Close")
	}
	b := fakeEntry(t, "b")
	if err := s.Load(context.Background(), b); err == nil {
		t.Fatal("loaded after Close")
	}
	if pidOf(t, b) != 0 {
		t.Fatal("a child was started after Close")
	}
}

// Stop while a change is putting the old child away: the new one never
// starts, and Stop does not wait for it to load.
func TestStopDuringSwitch(t *testing.T) {
	s := newFakeSupervisor(t)
	s.termGrace = time.Second
	a := fakeEntry(t, "a", "-fake-ignore-term")
	b := fakeEntry(t, "b", "-fake-delay", "2s")
	if err := s.Load(context.Background(), a); err != nil {
		t.Fatal(err)
	}
	done := make(chan error)
	go func() { done <- s.Load(context.Background(), b) }()
	time.Sleep(200 * time.Millisecond) // a is being stopped, b not yet started
	start := time.Now()
	s.Stop()
	if d := time.Since(start); d > 1500*time.Millisecond {
		t.Fatalf("Stop took %v", d)
	}
	if err := <-done; err == nil {
		t.Fatal("b loaded after Stop")
	}
	if pidOf(t, b) != 0 {
		t.Fatal("b was started after Stop")
	}
	if st := s.State(); st.State != "stopped" {
		t.Fatalf("%+v", st)
	}
}
