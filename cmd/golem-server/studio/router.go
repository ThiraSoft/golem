package studio

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime"
	"mime/multipart"
	"net/http"
	"net/http/httputil"
	"net/url"
	"strings"
	"sync"
	"time"
)

// maxBody is the most a request may carry: pictures and clips in base64.
const maxBody = 256 << 20

// liveRoute is live transcription: its body is the speaker's voice as it
// comes, passed on as it comes rather than held until it ends.
const liveRoute = "/v1/audio/transcriptions/stream"

// ErrNotPresent is a request for an entry whose files are not on disk.
type ErrNotPresent struct{ ID string }

func (e *ErrNotPresent) Error() string {
	return fmt.Sprintf("model %q is not downloaded: get it from the studio or put its files in the models directory", e.ID)
}

// ErrNoFamily is a request no model on disk can answer.
type ErrNoFamily struct{ Family string }

func (e *ErrNoFamily) Error() string {
	return fmt.Sprintf("no %s model is downloaded", e.Family)
}

// ErrWrongFamily is a model named on a route its family does not serve.
type ErrWrongFamily struct{ ID, Family, Path string }

func (e *ErrWrongFamily) Error() string {
	return fmt.Sprintf("%s is of the %s family, which %s does not serve", e.ID, e.Family, e.Path)
}

// FamilyOf is the family that answers path, "" for none.
func FamilyOf(path string) string {
	switch path {
	case "/v1/chat/completions":
		return "chat"
	case "/v1/images/generations":
		return "image"
	case "/v1/videos/generations":
		return "video"
	case "/v1/videos/talk":
		return "talk"
	case "/v1/audio/transcriptions", liveRoute:
		return "listen"
	case "/v1/audio/speech", "/v1/audio/voices":
		return "speech"
	case "/v1/embeddings", "/api/embed", "/api/embeddings":
		return "embed"
	case "/v1/systemone":
		return "decide"
	case "/synth", "/job", "/health", "/props":
		return "music"
	}
	return ""
}

// want is a change of model some requests wait for.
type want struct {
	entry     Entry
	waiters   int
	done      chan struct{} // closed once the child is ready or failed
	err       error
	status    int      // the answer for err: 502 for a failed start, 503 for a stop
	cancelled bool     // the card was freed while it waited
	grants    []func() // releases the driver acquired, one a waiter
	addr      string
}

// Router answers every model route: it settles on the entry a request
// wants, changes the child when it must, and forwards.
type Router struct {
	root    string
	cat     *Catalog
	sup     *Supervisor
	hub     *Hub
	timeout time.Duration

	mu      sync.Mutex
	queue   []*want
	driving bool
	scanned time.Time
	present []Entry
	rescans int // Rescans so far: a scan begun before one is stale

	busyEvery time.Duration // how often a busy child is asked again
	busy      BusyState
	poke      chan struct{}      // wakes a wait on a busy child: a cancel, a Stop
	hook      func(stage string) // tests: drive's "busy-waited", "loading"
}

// BusyState is a change of model waiting for the child to finish work no
// request holds, such as a song generating; Why is "" when none waits.
type BusyState struct {
	ID   string `json:"id"`   // the child's entry
	Next string `json:"next"` // the entry waiting for the card
	Why  string `json:"why"`  // the child's words, "1 song running"
}

// Busy is the change waiting for a busy child, if any.
func (r *Router) Busy() BusyState {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.busy
}

// CancelBusy asks the child to give up what keeps it busy: the songs
// generating, or, when none is, the results nobody fetched.
func (r *Router) CancelBusy() error {
	st := r.sup.State()
	if st.State != "ready" {
		return nil
	}
	resp, err := busyClient.Post("http://"+st.Addr+"/busy/cancel", "application/json", nil)
	if err != nil {
		return err
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("%s: the cancel answered %s", st.ID, resp.Status)
	}
	r.wake()
	return nil
}

var busyClient = &http.Client{Timeout: 5 * time.Second}

func (r *Router) wake() {
	select {
	case r.poke <- struct{}{}:
	default:
	}
}

// childBusy is what keeps the child at addr busy, "" for nothing. A child
// without the route (an older golem-server) is free; one that fails to
// answer is not: its song may be running.
func childBusy(addr string) string {
	resp, err := busyClient.Get("http://" + addr + "/busy")
	if err != nil {
		return "not answering whether it is busy"
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusNotFound || resp.StatusCode == http.StatusMethodNotAllowed {
		return ""
	}
	var v struct {
		Busy bool   `json:"busy"`
		Why  string `json:"why"`
	}
	if resp.StatusCode != http.StatusOK || json.NewDecoder(resp.Body).Decode(&v) != nil {
		return "not answering whether it is busy"
	}
	if !v.Busy {
		return ""
	}
	if v.Why == "" {
		return "busy"
	}
	return v.Why
}

func (r *Router) setBusy(st BusyState) {
	r.mu.Lock()
	changed := r.busy != st
	r.busy = st
	r.mu.Unlock()
	if changed && r.hub != nil {
		r.hub.Publish(Event{Kind: "busy", Data: st})
	}
}

// waitIdle waits for the requests in flight to end. While they run it asks
// the child whether one of them is work that lasts (a live transcription, a
// synthesis) and shows it as the busy state, so that the change waiting
// behind it can be seen and the work ended, rather than waited on in
// silence.
func (r *Router) waitIdle(w *want) {
	for {
		ctx, cancel := context.WithTimeout(context.Background(), r.busyEvery)
		err := r.sup.WaitIdle(ctx)
		cancel()
		if err == nil {
			return
		}
		st := r.sup.State()
		if st.State != "ready" || st.ID == w.entry.ID {
			continue
		}
		if why := childBusy(st.Addr); why != "" {
			r.setBusy(BusyState{ID: st.ID, Next: w.entry.ID, Why: why})
		} else {
			r.setBusy(BusyState{})
		}
	}
}

// waitBusy holds w until the child no longer reports work of its own, or
// nobody wants w any more; free is false in that second case. It never
// ends that work.
func (r *Router) waitBusy(w *want) (free bool) {
	defer r.setBusy(BusyState{})
	for {
		st := r.sup.State()
		if st.State != "ready" || st.ID == w.entry.ID {
			return true
		}
		why := childBusy(st.Addr)
		if why == "" {
			return true
		}
		r.setBusy(BusyState{ID: st.ID, Next: w.entry.ID, Why: why})
		select {
		case <-r.poke:
		case <-time.After(r.busyEvery):
		}
		r.mu.Lock()
		gone := w.waiters == 0 || w.cancelled
		r.mu.Unlock()
		if gone {
			return false
		}
	}
}

func NewRouter(root string, c *Catalog, s *Supervisor, hub *Hub, timeout time.Duration) *Router {
	return &Router{root: root, cat: c, sup: s, hub: hub, timeout: timeout, busyEvery: time.Second, poke: make(chan struct{}, 1)}
}

// Present are the entries whose files are on disk, the catalogue's then the
// GGUFs found, scanned again at most every two seconds.
func (r *Router) Present() []Entry {
	if r.fresh() {
		r.mu.Lock()
		defer r.mu.Unlock()
		return r.present
	}
	// The scan runs outside the lock: the requests already decided go on.
	gen := r.scanGen()
	var out []Entry
	for _, e := range r.cat.Entries {
		if Scan(r.root, e).Present {
			out = append(out, e)
		}
	}
	out = append(out, FoundGGUF(r.root, r.cat)...)
	r.storeScan(out, gen)
	return out
}

func (r *Router) fresh() bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.present != nil && time.Since(r.scanned) < 2*time.Second
}

func (r *Router) scanGen() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.rescans
}

// storeScan keeps a scan's list, as fresh only if no Rescan came since it
// began: a download that ended meanwhile must show at the next listing.
func (r *Router) storeScan(out []Entry, gen int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.present = out
	if gen == r.rescans {
		r.scanned = time.Now()
	} else {
		r.scanned = time.Time{}
	}
}

// Rescan forgets the last scan: a download just ended.
func (r *Router) Rescan() {
	r.mu.Lock()
	r.scanned = time.Time{}
	r.rescans++
	r.mu.Unlock()
}

// Resolve settles on the entry a request with this body wants.
func (r *Router) Resolve(path string, body []byte) (Entry, error) {
	return r.resolve(path, requestModel("application/json", body))
}

func (r *Router) resolve(path, model string) (Entry, error) {
	present := r.Present()
	if model != "" {
		for _, e := range present {
			if e.ID == model {
				if f := FamilyOf(path); f != "" && f != e.Family && !(f == "decide" && e.Family == "chat") {
					return Entry{}, &ErrWrongFamily{ID: e.ID, Family: e.Family, Path: path}
				}
				return e, nil
			}
		}
		if _, ok := r.cat.Find(model); ok {
			return Entry{}, &ErrNotPresent{ID: model}
		}
	}
	family := FamilyOf(path)
	if family == "" {
		return Entry{}, fmt.Errorf("%s is no model's route", path)
	}
	loaded := r.sup.State().ID
	var first *Entry
	for i, e := range present {
		if e.Family != family {
			continue
		}
		if e.ID == loaded {
			return e, nil
		}
		if first == nil {
			first = &present[i]
		}
	}
	if first == nil {
		return Entry{}, &ErrNoFamily{Family: family}
	}
	return *first, nil
}

// requestModel is the model a body names: the JSON's top-level "model", or
// a multipart form's "model" field (transcriptions).
func requestModel(contentType string, body []byte) string {
	mt, params, _ := mime.ParseMediaType(contentType)
	if strings.HasPrefix(mt, "multipart/") {
		mr := multipart.NewReader(bytes.NewReader(body), params["boundary"])
		for {
			p, err := mr.NextPart()
			if err != nil {
				return ""
			}
			if p.FormName() == "model" {
				b, _ := io.ReadAll(io.LimitReader(p, 256))
				return strings.TrimSpace(string(b))
			}
		}
	}
	var v struct {
		Model string `json:"model"`
	}
	if json.Unmarshal(body, &v) != nil {
		return ""
	}
	return v.Model
}

func refuse(w http.ResponseWriter, status int, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(map[string]any{"error": map[string]string{"message": msg}})
}

func (r *Router) ServeHTTP(w http.ResponseWriter, req *http.Request) {
	if req.URL.Path == liveRoute {
		r.serveLive(w, req)
		return
	}
	body, err := io.ReadAll(http.MaxBytesReader(w, req.Body, maxBody))
	if err != nil {
		var tooBig *http.MaxBytesError
		if errors.As(err, &tooBig) {
			refuse(w, http.StatusRequestEntityTooLarge, fmt.Sprintf("a request carries at most %d MB", maxBody>>20))
			return
		}
		refuse(w, http.StatusBadRequest, err.Error())
		return
	}
	if probesMusic(req) {
		// A probe never joins the queue: it reads the music model that is in
		// the card now, or is told there is none.
		st := r.sup.State()
		addr, release, ok := r.sup.Acquire()
		if !ok || addr != st.Addr || st.State != "ready" || r.familyOf(st.ID) != "music" {
			if ok {
				release()
			}
			refuse(w, http.StatusServiceUnavailable, "no music model is loaded: a song request (/synth) loads one")
			return
		}
		defer release()
		r.forward(w, req, addr, body, st.ID)
		return
	}
	model := req.URL.Query().Get("model")
	if model == "" {
		model = requestModel(req.Header.Get("Content-Type"), body)
	}
	e, err := r.resolve(req.URL.Path, model)
	var wrong *ErrWrongFamily
	if errors.As(err, &wrong) {
		refuse(w, http.StatusBadRequest, err.Error())
		return
	}
	if err != nil {
		refuse(w, http.StatusNotFound, err.Error())
		return
	}
	addr, release, status, err := r.ensure(req.Context(), e)
	if err != nil {
		if status != 0 {
			refuse(w, status, err.Error())
		}
		return
	}
	defer release()
	r.forward(w, req, addr, body, e.ID)
}

// serveLive passes a live transcription on: the model from the query
// string, the body as it comes, the answer as it comes, both ways at once.
func (r *Router) serveLive(w http.ResponseWriter, req *http.Request) {
	e, err := r.resolve(req.URL.Path, req.URL.Query().Get("model"))
	var wrong *ErrWrongFamily
	if errors.As(err, &wrong) {
		refuse(w, http.StatusBadRequest, err.Error())
		return
	}
	if err != nil {
		refuse(w, http.StatusNotFound, err.Error())
		return
	}
	addr, release, status, err := r.ensure(req.Context(), e)
	if err != nil {
		if status != 0 {
			refuse(w, status, err.Error())
		}
		return
	}
	defer release()
	// HTTP/1: without it, the first byte of the answer would end reading
	// the body.
	_ = http.NewResponseController(w).EnableFullDuplex()
	// The body goes through a pipe: once the child has answered, the client
	// may still hold its body open, and the proxy closing the body itself
	// would wait on a read only the client can end, holding the card. A
	// pipe's reader closes at once; the copy ends at the client's next
	// write or hang-up.
	pr, pw := io.Pipe()
	go func() {
		_, err := io.Copy(pw, req.Body)
		pw.CloseWithError(err)
	}()
	// The proxy closes the request's body when it is done: it must be the
	// pipe's, not the client's.
	out := req.WithContext(req.Context())
	out.Body = pr
	r.forwardStream(w, out, addr, pr, e.ID)
	pr.Close()
}

// forward hands the request, its body held, to the child at addr.
func (r *Router) forward(w http.ResponseWriter, req *http.Request, addr string, body []byte, id string) {
	r.forwardStream(w, req, addr, bytes.NewReader(body), id)
}

// forwardStream hands the request to the child at addr with body, sent as
// it is read; its length is known when body is a *bytes.Reader.
func (r *Router) forwardStream(w http.ResponseWriter, req *http.Request, addr string, body io.Reader, id string) {
	target := &url.URL{Scheme: "http", Host: addr}
	proxy := &httputil.ReverseProxy{
		Rewrite: func(pr *httputil.ProxyRequest) {
			pr.SetURL(target)
			pr.Out.Host = addr
			pr.Out.Body = io.NopCloser(body)
			pr.Out.ContentLength = -1
			if b, ok := body.(*bytes.Reader); ok {
				pr.Out.ContentLength = int64(b.Len())
			}
		},
		FlushInterval: -1,
		ErrorHandler: func(w http.ResponseWriter, _ *http.Request, err error) {
			refuse(w, http.StatusBadGateway, fmt.Sprintf("%s: %v", id, err))
		},
	}
	proxy.ServeHTTP(w, req)
}

// ensure returns the address of a ready child for e and a release to call
// when the request is done. status is the HTTP answer when err is set; 0
// when the client went away.
func (r *Router) ensure(ctx context.Context, e Entry) (addr string, release func(), status int, err error) {
	r.mu.Lock()
	if len(r.queue) == 0 && r.sup.State().ID == e.ID {
		if addr, release, ok := r.sup.Acquire(); ok {
			r.mu.Unlock()
			return addr, release, 0, nil
		}
	}
	var w *want
	for _, q := range r.queue {
		if q.entry.ID == e.ID {
			w = q
			break
		}
	}
	if w == nil {
		w = &want{entry: e, done: make(chan struct{})}
		r.queue = append(r.queue, w)
	}
	w.waiters++
	if !r.driving {
		r.driving = true
		go r.drive()
	}
	r.mu.Unlock()

	timer := time.NewTimer(r.timeout)
	defer timer.Stop()
	var gone error
	select {
	case <-w.done:
	case <-timer.C:
		gone = errors.New("timeout")
	case <-ctx.Done():
		gone = ctx.Err()
	}

	r.mu.Lock()
	defer r.mu.Unlock()
	select {
	case <-w.done:
		// Ready, or failed, even if the wait ended at the same moment.
		if w.err != nil {
			if w.status != 0 {
				return "", nil, w.status, w.err
			}
			return "", nil, http.StatusBadGateway, w.err
		}
		release, w.grants = w.grants[0], w.grants[1:]
		return w.addr, release, 0, nil
	default:
	}
	w.waiters--
	if w.waiters == 0 && len(r.queue) > 0 && r.queue[0] != w {
		r.dropLocked(w)
	}
	if ctx.Err() != nil {
		return "", nil, 0, gone
	}
	var ids []string
	for _, q := range r.queue {
		ids = append(ids, q.entry.ID)
	}
	loaded := r.sup.State().ID
	if loaded == "" {
		loaded = "none"
	}
	if r.busy.Why != "" && r.busy.Next == e.ID {
		return "", nil, http.StatusServiceUnavailable, fmt.Errorf("waited %s for %s: %s is busy (%s); cancel that work from the studio, or free the card",
			r.timeout, e.ID, r.busy.ID, r.busy.Why)
	}
	return "", nil, http.StatusServiceUnavailable, fmt.Errorf("waited %s for %s: loaded %s, waiting %s",
		r.timeout, e.ID, loaded, strings.Join(ids, ", "))
}

func (r *Router) dropLocked(w *want) {
	for i, q := range r.queue {
		if q == w {
			r.queue = append(r.queue[:i], r.queue[i+1:]...)
			return
		}
	}
}

func (r *Router) at(stage string) {
	if r.hook != nil {
		r.hook(stage)
	}
}

// drive serves the queue's head until the queue is empty: once the child
// has no request in flight, it is replaced by the head's entry, whose
// waiters then go together.
func (r *Router) drive() {
	for {
		r.mu.Lock()
		if len(r.queue) == 0 {
			r.driving = false
			r.mu.Unlock()
			return
		}
		w := r.queue[0]
		r.mu.Unlock()

		r.waitIdle(w)
		free := r.waitBusy(w)
		r.at("busy-waited")
		// A probe may have reached the child meanwhile.
		r.sup.WaitIdle(context.Background())
		r.mu.Lock()
		if w.waiters == 0 || w.cancelled {
			// Everyone who wanted it went away while the card drained, or
			// the card was freed: the change is not made.
			r.queue = r.queue[1:]
			w.err, w.status = errors.New("the card was freed before this model could load"), http.StatusServiceUnavailable
			close(w.done)
			r.mu.Unlock()
			continue
		}
		if !free {
			// Its clients came back as the wait gave up: the child is
			// still busy, so wait again.
			r.mu.Unlock()
			continue
		}
		gen := r.sup.Gen()
		r.mu.Unlock()
		r.at("loading")
		err := r.sup.LoadAt(context.Background(), w.entry, gen)
		if errors.Is(err, ErrBusy) {
			continue // a probe reached the child since WaitIdle: drain it again
		}
		if errors.Is(err, ErrStopped) || errors.Is(err, context.Canceled) {
			w.status = http.StatusServiceUnavailable
		}

		r.mu.Lock()
		r.queue = r.queue[1:]
		if err == nil {
			for i := 0; i < w.waiters; i++ {
				addr, release, ok := r.sup.Acquire()
				if !ok {
					for _, g := range w.grants {
						g()
					}
					w.grants = nil
					err = fmt.Errorf("%s stopped as it started", w.entry.ID)
					break
				}
				w.addr = addr
				w.grants = append(w.grants, release)
			}
		}
		w.err = err
		close(w.done)
		r.mu.Unlock()
	}
}

// Models is GET /v1/models: every model on disk, the loaded one marked.
func (r *Router) Models(w http.ResponseWriter, req *http.Request) {
	loaded := r.sup.State()
	data := []map[string]any{}
	for _, e := range r.Present() {
		data = append(data, map[string]any{
			"id": e.ID, "object": "model", "owned_by": "golem", "family": e.Family, "name": e.Name,
			"loaded": loaded.ID == e.ID && loaded.State == "ready",
		})
	}
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]any{"object": "list", "data": data})
}

// Warm loads e ahead of any request, the way a request for it would.
func (r *Router) Warm(ctx context.Context, e Entry) (status int, err error) {
	_, release, status, err := r.ensure(ctx, e)
	if err != nil {
		return status, err
	}
	release()
	return http.StatusOK, nil
}

// probesMusic is a request of YuE2's routes about the YuE2 in the card: a
// health check, the server's properties, a job's state or its cancel. It
// never loads YuE2, whose jobs die with it, and never queues: a cancel
// queued behind a change would wait for the song it cancels.
func probesMusic(req *http.Request) bool {
	switch req.URL.Path {
	case "/job":
		return true
	case "/health", "/props":
		return req.Method == http.MethodGet || req.Method == http.MethodHead
	}
	return false
}

func (r *Router) familyOf(id string) string {
	for _, e := range r.Present() {
		if e.ID == id {
			return e.Family
		}
	}
	return ""
}

// Stop frees the card and drops the changes waiting for it: what the
// user asked for is a free card, not the next model in the queue.
func (r *Router) Stop() {
	r.mu.Lock()
	for i, w := range r.queue {
		if i == 0 && r.driving {
			w.cancelled = true // drive owns the head; it drops it
			continue
		}
		w.err, w.status = errors.New("the card was freed before this model could load"), http.StatusServiceUnavailable
		close(w.done)
	}
	if len(r.queue) > 0 && r.driving {
		r.queue = r.queue[:1]
	} else {
		r.queue = nil
	}
	r.mu.Unlock()
	r.wake()
	r.sup.Stop()
}
