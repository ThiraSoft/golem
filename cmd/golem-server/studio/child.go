package studio

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

// ChildState is what the card holds.
type ChildState struct {
	ID          string    `json:"id"`      // the entry, "" when stopped
	Members     []string  `json:"members"` // the models in the card: the group's, or [ID]
	State       string    `json:"state"`   // stopped, starting, ready, stopping, failed
	Addr        string    `json:"-"`
	Since       time.Time `json:"since"`
	Error       string    `json:"error,omitempty"`
	LoadSeconds float64   `json:"load_seconds,omitempty"` // the last start, starting to ready
}

// ErrBusy is a change of model asked while requests are in flight.
var ErrBusy = errors.New("the loaded model is answering requests")

const (
	logLines      = 200
	readyDeadline = 15 * time.Minute
)

var firstShard = regexp.MustCompile(`^(.*)-00001-of-(\d{5})$`)

var listening = regexp.MustCompile(`^listening on http://([^/ ]+)/v1`)

// Supervisor runs at most one child golem-server.
type Supervisor struct {
	exe  string
	root string
	o    Overrides
	hub  *Hub

	argv0     []string      // tests run the test binary as the child
	termGrace time.Duration // between SIGTERM and SIGKILL

	loads  sync.Mutex      // one Load or Stop at a time
	closed bool            // under loads: Close was called, nothing starts again
	read   map[string]bool // under loads: files of the models loaded so far, whose pages may still be in memory

	mu          sync.Mutex
	state       ChildState
	cmd         *exec.Cmd
	done        chan struct{} // closed when the child is reaped
	stopping    bool
	cancelStart context.CancelFunc
	log         []string
	inflight    int
	gen         int                              // counts Stop and Close: a Load asked before one is void
	idle        chan struct{}                    // closed when inflight drops to 0
	members     []string                         // the entry's models, for its states
	out         io.Writer                        // the parent's journal: each start and every line a child writes; nil for none
	lastActive  time.Time                        // the last request's start or end, or the start of the child
	streams     map[*struct{}]context.CancelFunc // open streams that do not hold the card, ended with the child
}

// memberIDs are the models e puts in the card.
func memberIDs(e Entry) []string {
	if len(e.Members) == 0 {
		return []string{e.ID}
	}
	ids := make([]string, len(e.Members))
	for i, m := range e.Members {
		ids[i] = m.ID
	}
	return ids
}

func NewSupervisor(exe, root string, o Overrides, hub *Hub) *Supervisor {
	s := &Supervisor{exe: exe, root: root, o: o, hub: hub, termGrace: 10 * time.Second, out: os.Stderr}
	s.state = ChildState{State: "stopped", Since: time.Now(), Members: []string{}}
	return s
}

// State is the child's state now.
func (s *Supervisor) State() ChildState {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.state
}

// Log is the last lines the children wrote.
func (s *Supervisor) Log() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]string(nil), s.log...)
}

// Acquire counts a request in flight to the ready child; release ends it.
func (s *Supervisor) Acquire() (addr string, release func(), ok bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.state.State != "ready" {
		return "", nil, false
	}
	if s.inflight == 0 {
		s.idle = make(chan struct{})
	}
	s.inflight++
	s.lastActive = time.Now()
	var once sync.Once
	return s.state.Addr, func() {
		once.Do(func() {
			s.mu.Lock()
			defer s.mu.Unlock()
			s.inflight--
			s.lastActive = time.Now()
			if s.inflight == 0 {
				close(s.idle)
			}
		})
	}, true
}

// Attach opens a stream to the ready child at addr that does not count as
// a request in flight: ctx ends when the child is put away, and detach when
// the stream ends of itself. ok is false if addr is no longer the ready
// child.
func (s *Supervisor) Attach(addr string) (ctx context.Context, detach func(), ok bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.state.State != "ready" || s.state.Addr != addr {
		return nil, nil, false
	}
	ctx, cancel := context.WithCancel(context.Background())
	if s.streams == nil {
		s.streams = map[*struct{}]context.CancelFunc{}
	}
	key := &struct{}{}
	s.streams[key] = cancel
	return ctx, func() {
		cancel()
		s.mu.Lock()
		delete(s.streams, key)
		s.mu.Unlock()
	}, true
}

// WaitIdle returns once no request is in flight.
func (s *Supervisor) WaitIdle(ctx context.Context) error {
	s.mu.Lock()
	if s.inflight == 0 {
		s.mu.Unlock()
		return nil
	}
	idle := s.idle
	s.mu.Unlock()
	select {
	case <-idle:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

// setState is called with s.mu held.
func (s *Supervisor) setState(st ChildState) {
	st.Since = time.Now()
	st.Members = []string{}
	if st.ID != "" {
		st.Members = s.members
	}
	s.state = st
	if s.hub != nil {
		s.hub.Publish(Event{Kind: "child", Data: st})
	}
}

// journal writes a line to the parent's journal, if it has one.
func (s *Supervisor) journal(format string, args ...any) {
	if s.out != nil {
		fmt.Fprintf(s.out, format+"\n", args...)
	}
}

func (s *Supervisor) addLog(line string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.log = append(s.log, line)
	if len(s.log) > logLines {
		s.log = s.log[len(s.log)-logLines:]
	}
}

// Load makes e the child, stopping the one before. It returns once e is
// ready, has failed, or ctx is done.
func (s *Supervisor) Load(ctx context.Context, e Entry) error {
	return s.LoadAt(ctx, e, s.Gen())
}

// Gen is the count of Stop and Close so far.
func (s *Supervisor) Gen() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.gen
}

// ErrStopped is a load asked before a Stop that came first to the card.
var ErrStopped = errors.New("the card was freed")

// LoadAt is Load, void if a Stop or Close came after gen was read: a
// change decided before the user freed the card does not undo it.
func (s *Supervisor) LoadAt(ctx context.Context, e Entry, gen int) error {
	s.loads.Lock()
	defer s.loads.Unlock()
	if s.closed {
		return errors.New("the server is shutting down")
	}
	if s.Gen() != gen {
		return ErrStopped
	}

	s.mu.Lock()
	if s.state.ID == e.ID && s.state.State == "ready" {
		s.mu.Unlock()
		return nil
	}
	if s.inflight > 0 {
		s.mu.Unlock()
		return ErrBusy
	}
	// Stop may come while the old child is put away: it cancels this
	// start before the new child exists.
	ctx, cancel := context.WithTimeout(ctx, readyDeadline)
	s.cancelStart = cancel
	s.mu.Unlock()
	defer func() {
		cancel()
		s.mu.Lock()
		s.cancelStart = nil
		s.mu.Unlock()
	}()
	s.stopChild()
	if err := ctx.Err(); err != nil {
		return fmt.Errorf("%s not started: %w", e.ID, err)
	}
	s.makeRoom(e)
	argv := append(append([]string(nil), s.argv0...), e.Command(s.root, s.o)...)
	if len(s.argv0) == 0 {
		argv = append([]string{s.exe}, argv...)
	}
	argv = append(argv, "-addr", "127.0.0.1:0")
	s.journal("loading %s: %s", e.ID, strings.Join(argv[1:], " "))
	cmd := exec.Command(argv[0], argv[1:]...)
	cmd.SysProcAttr = childAttr()
	cmd.Env = childEnv(os.Environ())
	out, err := cmd.StderrPipe()
	if err != nil {
		return err
	}
	cmd.Stdout = cmd.Stderr // both into the same pipe
	start := time.Now()

	s.mu.Lock()
	s.log = nil
	s.stopping = false
	s.members = memberIDs(e)
	s.setState(ChildState{ID: e.ID, State: "starting"})
	s.mu.Unlock()

	if err := cmd.Start(); err != nil {
		s.mu.Lock()
		s.setState(ChildState{ID: e.ID, State: "failed", Error: err.Error()})
		s.mu.Unlock()
		return err
	}
	done := make(chan struct{})
	addrs := make(chan string, 1)
	s.mu.Lock()
	s.cmd, s.done = cmd, done
	s.mu.Unlock()

	var lastLine string
	var lines sync.WaitGroup
	lines.Add(1)
	go func() {
		defer lines.Done()
		sc := bufio.NewScanner(out)
		sc.Buffer(make([]byte, 64<<10), 1<<20)
		found := false
		for sc.Scan() {
			line := sc.Text()
			s.addLog(line)
			s.journal("%s: %s", e.ID, line)
			s.mu.Lock()
			lastLine = line
			s.mu.Unlock()
			if m := listening.FindStringSubmatch(line); m != nil && !found {
				found = true
				addrs <- m[1]
			}
		}
		io.Copy(io.Discard, out)
	}()
	go func() {
		lines.Wait()
		err := cmd.Wait()
		s.mu.Lock()
		defer s.mu.Unlock()
		close(done)
		if s.cmd != cmd {
			return
		}
		s.cmd, s.done = nil, nil
		if s.stopping {
			return
		}
		msg := lastLine
		if msg == "" && err != nil {
			msg = err.Error()
		}
		s.setState(ChildState{ID: e.ID, State: "failed", Error: msg})
	}()

	fail := func(err error) error {
		s.stopChild()
		if errors.Is(err, context.Canceled) {
			return err // asked to stop: stopped is the state, not failed
		}
		s.mu.Lock()
		s.setState(ChildState{ID: e.ID, State: "failed", Error: err.Error()})
		s.mu.Unlock()
		return err
	}
	var addr string
	select {
	case addr = <-addrs:
	case <-done:
		return fmt.Errorf("%s exited while starting: %s", e.ID, s.State().Error)
	case <-ctx.Done():
		return fail(fmt.Errorf("%s did not start: %w", e.ID, ctx.Err()))
	}
	probe := "/v1/models"
	if e.Family == "music" {
		probe = "/health"
	}
	for {
		req, _ := http.NewRequestWithContext(ctx, http.MethodGet, "http://"+addr+probe, nil)
		if resp, err := http.DefaultClient.Do(req); err == nil {
			resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				break
			}
		}
		select {
		case <-done:
			return fmt.Errorf("%s exited while starting: %s", e.ID, s.State().Error)
		case <-ctx.Done():
			return fail(fmt.Errorf("%s did not answer: %w", e.ID, ctx.Err()))
		case <-time.After(200 * time.Millisecond):
		}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.cmd != cmd {
		return fmt.Errorf("%s stopped while starting", e.ID)
	}
	s.lastActive = time.Now()
	s.setState(ChildState{ID: e.ID, State: "ready", Addr: addr, LoadSeconds: time.Since(start).Seconds()})
	return nil
}

// Stop puts the child away, a start included, and frees the card.
func (s *Supervisor) Stop() error {
	s.mu.Lock()
	s.gen++
	if s.cancelStart != nil {
		s.cancelStart()
	}
	s.mu.Unlock()
	s.loads.Lock()
	defer s.loads.Unlock()
	s.stopChild()
	return nil
}

// Close stops the child for good: no Load starts another after it.
func (s *Supervisor) Close() {
	s.mu.Lock()
	s.gen++
	if s.cancelStart != nil {
		s.cancelStart()
	}
	s.mu.Unlock()
	s.loads.Lock()
	defer s.loads.Unlock()
	s.closed = true
	s.stopChild()
}

// shards are the files of a split GGUF named by its first, or path alone: a
// GGUF found on disk lists only the shard it was found by.
func shards(path string) []string {
	if base, ok := strings.CutSuffix(path, ".gguf"); ok {
		if m := firstShard.FindStringSubmatch(base); m != nil {
			n, _ := strconv.Atoi(m[2])
			out := make([]string, n)
			for i := range out {
				out[i] = fmt.Sprintf("%s-%05d-of-%s.gguf", m[1], i+1, m[2])
			}
			return out
		}
	}
	return []string{path}
}

// filesOf are the files e reads, on disk, and whether one of its models
// wants the page cache.
func (s *Supervisor) filesOf(e Entry) (files []string, pageCache bool) {
	for _, m := range append([]Entry{e}, e.Members...) {
		pageCache = pageCache || m.PageCache
		for _, f := range m.Files {
			files = append(files, shards(filepath.Join(s.root, filepath.FromSlash(f.Dest)))...)
		}
	}
	return files, pageCache
}

// makeRoom drops from the page cache the files of the models put away, when
// e wants the cache for its own. The kernel does not do it by itself: it
// counts those pages as available, then keeps them for having been read more
// than once and evicts e's instead. Seven gigabytes of three models put away
// took Qwen4-35B-A3B from 35 to 22 tokens a second (2026-12-22). The model
// coming back later reads its file from the disk again, so nothing is dropped
// for an e that does not ask. Called with s.loads held and no child running.
func (s *Supervisor) makeRoom(e Entry) {
	files, pageCache := s.filesOf(e)
	if pageCache {
		mine := map[string]bool{}
		for _, f := range files {
			mine[f] = true
		}
		for f := range s.read {
			if !mine[f] {
				dropPages(f)
				delete(s.read, f)
			}
		}
	}
	if s.read == nil {
		s.read = map[string]bool{}
	}
	for _, f := range files {
		s.read[f] = true
	}
}

// stopChild ends the child's process group and waits until it is reaped.
func (s *Supervisor) stopChild() {
	s.mu.Lock()
	cmd, done := s.cmd, s.done
	if cmd == nil {
		if s.state.State != "failed" {
			s.setState(ChildState{State: "stopped"})
		}
		s.mu.Unlock()
		return
	}
	s.stopping = true
	for _, cancel := range s.streams {
		cancel()
	}
	s.setState(ChildState{ID: s.state.ID, State: "stopping"})
	s.journal("putting %s away", s.state.ID)
	s.mu.Unlock()

	pid := cmd.Process.Pid
	syscall.Kill(-pid, syscall.SIGTERM)
	select {
	case <-done:
	case <-time.After(s.termGrace):
		syscall.Kill(-pid, syscall.SIGKILL)
		<-done
	}
	s.mu.Lock()
	s.setState(ChildState{State: "stopped"})
	s.mu.Unlock()
}

// familyEnv are the variables golem-server reads a family from. A child
// gets its family from its flags only.
var familyEnv = []string{"GOLEM_MODEL", "GOLEM_STT", "GOLEM_EMBED", "GOLEM_MMPROJ", "GOLEM_ASSISTANT",
	"GOLEM_KREA2", "GOLEM_FLUX3", "GOLEM_LAYA", "GOLEM_YUE2", "GOLEM_WAN", "GOLEM_TALK", "GOLEM_FACE", "GOLEM_MODELS"}

func childEnv(env []string) []string {
	out := env[:0:0]
	for _, kv := range env {
		drop := false
		for _, k := range familyEnv {
			drop = drop || strings.HasPrefix(kv, k+"=")
		}
		if !drop {
			out = append(out, kv)
		}
	}
	return out
}

// Touch counts the child as used now: work of its own that no request
// holds, such as a song generating.
func (s *Supervisor) Touch() {
	s.mu.Lock()
	s.lastActive = time.Now()
	s.mu.Unlock()
}

// StopIdle puts the ready child away if no request is in flight and none
// was for d, and says whether it did. Unlike Stop it voids no load asked
// before it: a request arriving as it fires loads the model again.
func (s *Supervisor) StopIdle(d time.Duration) bool {
	s.loads.Lock()
	defer s.loads.Unlock()
	s.mu.Lock()
	idle := s.state.State == "ready" && s.inflight == 0 && time.Since(s.lastActive) >= d
	if idle {
		// In the same hold of the lock: from here Acquire refuses, so no
		// request reaches a child being put away.
		s.setState(ChildState{ID: s.state.ID, State: "stopping"})
	}
	s.mu.Unlock()
	if !idle {
		return false
	}
	s.stopChild()
	return true
}
