package studio

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

// routerFixture has entries a (chat) and b (image) on disk, c (video) not.
type routerFixture struct {
	r       *Router
	s       *Supervisor
	a, b, c Entry
}

func newRouterFixture(t *testing.T, timeout time.Duration, bArgs ...string) *routerFixture {
	t.Helper()
	return newRouterFixtureArgs(t, timeout, nil, bArgs)
}

func newRouterFixtureArgs(t *testing.T, timeout time.Duration, aArgs, bArgs []string) *routerFixture {
	t.Helper()
	s := newFakeSupervisor(t)
	root := s.root
	a := fakeEntry(t, "a", aArgs...)
	b := fakeEntry(t, "b", bArgs...)
	b.Family = "image"
	c := fakeEntry(t, "c")
	c.Family = "video"
	for _, e := range []*Entry{&a, &b, &c} {
		e.Files = []File{{Dest: "files/" + e.ID, Size: 1}}
	}
	writeSized(t, filepath.Join(root, "files/a"), 1)
	writeSized(t, filepath.Join(root, "files/b"), 1)
	r := NewRouter(root, catalogOf(a, b, c), s, NewHub(), timeout)
	r.busyEvery = 50 * time.Millisecond
	return &routerFixture{r: r, s: s, a: a, b: b, c: c}
}

func TestFamilyOf(t *testing.T) {
	for path, want := range map[string]string{
		"/v1/chat/completions":            "chat",
		"/v1/images/generations":          "image",
		"/v1/videos/generations":          "video",
		"/v1/videos/talk":                 "talk",
		"/v1/audio/transcriptions":        "listen",
		"/v1/audio/transcriptions/stream": "listen",
		"/v1/embeddings":                  "embed",
		"/api/embed":                      "embed",
		"/api/embeddings":                 "embed",
		"/v1/systemone":                   "decide",
		"/synth":                          "music",
		"/job":                            "music",
		"/health":                         "music",
		"/props":                          "music",
		"/v1/unknown":                     "",
	} {
		if got := FamilyOf(path); got != want {
			t.Errorf("%s: %q want %q", path, got, want)
		}
	}
}

func TestResolve(t *testing.T) {
	f := newRouterFixture(t, time.Minute)
	check := func(path, body, want string) {
		t.Helper()
		e, err := f.r.Resolve(path, []byte(body))
		if err != nil || e.ID != want {
			t.Errorf("%s %s: %v %v, want %s", path, body, e.ID, err, want)
		}
	}
	check("/v1/images/generations", `{"model":"b"}`, "b")
	check("/v1/images/generations", `{"model":"nope"}`, "b")
	check("/v1/chat/completions", ``, "a")
	var np *ErrNotPresent
	if _, err := f.r.Resolve("/v1/videos/generations", []byte(`{"model":"c"}`)); !errors.As(err, &np) || np.ID != "c" {
		t.Errorf("absent entry: %v", err)
	}
	var nf *ErrNoFamily
	if _, err := f.r.Resolve("/v1/videos/generations", nil); !errors.As(err, &nf) || nf.Family != "video" {
		t.Errorf("no family: %v", err)
	}
}

func TestResolveMultipartModel(t *testing.T) {
	f := newRouterFixture(t, time.Minute)
	var body bytes.Buffer
	body.WriteString("--x\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nb\r\n--x--\r\n")
	if got := requestModels("multipart/form-data; boundary=x", body.Bytes()); len(got) != 1 || got[0] != "b" {
		t.Fatalf("model %q", got)
	}
	if got := requestModels("application/json", []byte(`{"model":"a","x":1}`)); len(got) != 1 || got[0] != "a" {
		t.Fatalf("model %q", got)
	}
	_ = f
}

func call(t *testing.T, h http.Handler, path, body string) *httptest.ResponseRecorder {
	t.Helper()
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	h.ServeHTTP(rec, req)
	return rec
}

func TestRouterLoadsOnDemand(t *testing.T) {
	f := newRouterFixture(t, time.Minute)
	if rec := call(t, f.r, "/v1/chat/completions", `{"model":"a"}`); rec.Header().Get("X-Fake-Entry") != "a" {
		t.Fatalf("%d %s", rec.Code, rec.Body)
	}
	if rec := call(t, f.r, "/v1/images/generations", `{"model":"b"}`); rec.Header().Get("X-Fake-Entry") != "b" {
		t.Fatalf("%d %s", rec.Code, rec.Body)
	}
	if rec := call(t, f.r, "/v1/videos/generations", `{}`); rec.Code != http.StatusNotFound || !strings.Contains(rec.Body.String(), "video") {
		t.Fatalf("%d %s", rec.Code, rec.Body)
	}
}

func TestSchedulerNoStarvation(t *testing.T) {
	f := newRouterFixture(t, time.Minute)
	srv := httptest.NewServer(f.r)
	defer srv.Close()
	post := func(path, body string) (*http.Response, error) {
		return http.Post(srv.URL+path, "application/json", strings.NewReader(body))
	}
	resp, err := post("/v1/chat/completions", `{"model":"a"}`)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()

	stop := make(chan struct{})
	var wg sync.WaitGroup
	for i := 0; i < 2; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				select {
				case <-stop:
					return
				default:
				}
				if resp, err := post("/slow?ms=200", `{"model":"a"}`); err == nil {
					resp.Body.Close()
				}
			}
		}()
	}
	time.Sleep(100 * time.Millisecond)
	start := time.Now()
	resp, err = post("/v1/images/generations", `{"model":"b"}`)
	close(stop)
	wg.Wait()
	if err != nil || resp.Header.Get("X-Fake-Entry") != "b" {
		t.Fatalf("%v %v", resp, err)
	}
	resp.Body.Close()
	if d := time.Since(start); d > 2*time.Second {
		t.Fatalf("b waited %v", d)
	}
}

func TestSchedulerTimeout(t *testing.T) {
	f := newRouterFixture(t, 300*time.Millisecond)
	srv := httptest.NewServer(f.r)
	defer srv.Close()
	resp, _ := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(`{"model":"a"}`))
	resp.Body.Close()
	held := make(chan struct{})
	go func() {
		resp, err := http.Post(srv.URL+"/slow?ms=1000", "application/json", strings.NewReader(`{"model":"a"}`))
		if err == nil {
			resp.Body.Close()
		}
		close(held)
	}()
	time.Sleep(100 * time.Millisecond)
	resp, err := http.Post(srv.URL+"/v1/images/generations", "application/json", strings.NewReader(`{"model":"b"}`))
	if err != nil {
		t.Fatal(err)
	}
	b, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusServiceUnavailable || !strings.Contains(string(b), `a`) {
		t.Fatalf("%d %s", resp.StatusCode, b)
	}
	<-held
}

func TestRouterFailedStart(t *testing.T) {
	f := newRouterFixture(t, time.Minute, "-fake-fail")
	rec := call(t, f.r, "/v1/images/generations", `{"model":"b"}`)
	if rec.Code != http.StatusBadGateway || !strings.Contains(rec.Body.String(), "cannot open the model") {
		t.Fatalf("%d %s", rec.Code, rec.Body)
	}
	if rec := call(t, f.r, "/v1/chat/completions", `{"model":"a"}`); rec.Header().Get("X-Fake-Entry") != "a" {
		t.Fatalf("after a failure: %d %s", rec.Code, rec.Body)
	}
}

func TestRouterStreamsPieces(t *testing.T) {
	f := newRouterFixture(t, time.Minute)
	srv := httptest.NewServer(f.r)
	defer srv.Close()
	resp, _ := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(`{"model":"a"}`))
	resp.Body.Close()
	start := time.Now()
	resp, err := http.Post(srv.URL+"/stream", "application/json", strings.NewReader(`{"model":"a"}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	line, err := bufio.NewReader(resp.Body).ReadString('\n')
	if err != nil || line != "chunk 0\n" {
		t.Fatalf("%q %v", line, err)
	}
	if d := time.Since(start); d > 300*time.Millisecond {
		t.Fatalf("first chunk after %v", d)
	}
}

func TestModelsListsPresent(t *testing.T) {
	f := newRouterFixture(t, time.Minute)
	call(t, f.r, "/v1/images/generations", `{"model":"b"}`)
	rec := httptest.NewRecorder()
	f.r.Models(rec, httptest.NewRequest(http.MethodGet, "/v1/models", nil))
	var list struct {
		Data []struct {
			ID     string `json:"id"`
			Family string `json:"family"`
			Loaded bool   `json:"loaded"`
		} `json:"data"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &list); err != nil {
		t.Fatal(err)
	}
	if len(list.Data) != 2 || list.Data[0].ID != "a" || list.Data[0].Loaded || list.Data[1].ID != "b" || !list.Data[1].Loaded || list.Data[1].Family != "image" {
		t.Fatalf("%+v", list)
	}
}

// zeros is n zero bytes, made as they are read.
type zeros struct{ n int64 }

func (z *zeros) Read(p []byte) (int, error) {
	if z.n <= 0 {
		return 0, io.EOF
	}
	if int64(len(p)) > z.n {
		p = p[:z.n]
	}
	clear(p)
	z.n -= int64(len(p))
	return len(p), nil
}

func TestRouterBodyTooLarge(t *testing.T) {
	f := newRouterFixture(t, time.Minute)
	rec := httptest.NewRecorder()
	f.r.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", &zeros{n: 257 << 20}))
	if rec.Code != http.StatusRequestEntityTooLarge {
		t.Fatalf("%d", rec.Code)
	}
}

// A probe of /health or a poll of /job must not swap the card's model for
// YuE2: only /synth loads it.
func TestMusicProbesDoNotLoad(t *testing.T) {
	f := newRouterFixture(t, time.Minute)
	m := fakeEntry(t, "m")
	m.Family = "music"
	m.Files = []File{{Dest: "files/m", Size: 1}}
	writeSized(t, filepath.Join(f.s.root, "files/m"), 1)
	f.r.cat = catalogOf(f.a, f.b, f.c, m)
	f.r.Rescan()
	call(t, f.r, "/v1/chat/completions", `{"model":"a"}`)
	for _, path := range []string{"/health", "/props", "/job"} {
		rec := httptest.NewRecorder()
		f.r.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, path, nil))
		if rec.Code != http.StatusServiceUnavailable {
			t.Errorf("GET %s: %d", path, rec.Code)
		}
	}
	if st := f.s.State(); st.ID != "a" || st.State != "ready" {
		t.Fatalf("a probe moved the card: %+v", st)
	}
	if rec := call(t, f.r, "/synth", `{}`); rec.Header().Get("X-Fake-Entry") != "m" {
		t.Fatalf("/synth: %d %s", rec.Code, rec.Body)
	}
	rec := httptest.NewRecorder()
	f.r.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/health", nil))
	if rec.Header().Get("X-Fake-Entry") != "m" {
		t.Fatalf("/health with YuE2 in: %d", rec.Code)
	}
}

// A change whose clients all went away is not made: the loaded model
// stays for those still using it.
func TestAbandonedChangeNotLoaded(t *testing.T) {
	f := newRouterFixture(t, time.Minute)
	srv := httptest.NewServer(f.r)
	defer srv.Close()
	resp, _ := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(`{"model":"a"}`))
	resp.Body.Close()
	slow := make(chan struct{})
	go func() {
		resp, err := http.Post(srv.URL+"/slow?ms=600", "application/json", strings.NewReader(`{"model":"a"}`))
		if err == nil {
			resp.Body.Close()
		}
		close(slow)
	}()
	time.Sleep(100 * time.Millisecond)
	ctx, cancel := context.WithTimeout(context.Background(), 200*time.Millisecond)
	req, _ := http.NewRequestWithContext(ctx, "POST", srv.URL+"/v1/images/generations", strings.NewReader(`{"model":"b"}`))
	req.Header.Set("Content-Type", "application/json")
	if resp, err := http.DefaultClient.Do(req); err == nil {
		resp.Body.Close()
	}
	cancel()
	<-slow
	time.Sleep(300 * time.Millisecond)
	if st := f.s.State(); st.ID != "a" || pidOf(t, f.b) != 0 {
		t.Fatalf("an abandoned change was made: %+v", st)
	}
}

// A model of another family than the route's is refused before anything
// is loaded.
func TestModelOfOtherFamilyRefused(t *testing.T) {
	f := newRouterFixture(t, time.Minute)
	rec := call(t, f.r, "/v1/images/generations", `{"model":"a"}`)
	if rec.Code != http.StatusBadRequest || !strings.Contains(rec.Body.String(), "chat") {
		t.Fatalf("%d %s", rec.Code, rec.Body)
	}
	if pidOf(t, f.a) != 0 {
		t.Fatal("loaded a model for a route it cannot answer")
	}
}

// Jev's decision route is answered by Laya or by a chat model.
func TestSystemoneTakesChatModel(t *testing.T) {
	f := newRouterFixture(t, time.Minute)
	if e, err := f.r.Resolve("/v1/systemone", []byte(`{"model":"a"}`)); err != nil || e.ID != "a" {
		t.Fatalf("%v %v", e.ID, err)
	}
}

// A probe never joins the queue: with YuE2 in the card and a change to the
// chat model waiting, it is answered or refused, and asks for no load.
func TestProbeNeverQueues(t *testing.T) {
	f := newRouterFixture(t, time.Minute)
	m := fakeEntry(t, "m")
	m.Family = "music"
	m.Files = []File{{Dest: "files/m", Size: 1}}
	writeSized(t, filepath.Join(f.s.root, "files/m"), 1)
	f.r.cat = catalogOf(f.a, f.b, f.c, m)
	f.r.Rescan()
	srv := httptest.NewServer(f.r)
	defer srv.Close()
	resp, _ := http.Post(srv.URL+"/synth", "application/json", strings.NewReader(`{}`))
	resp.Body.Close()
	synth := make(chan struct{})
	go func() { // a song in flight
		resp, err := http.Post(srv.URL+"/slow?ms=800", "application/json", strings.NewReader(`{"model":"m"}`))
		if err == nil {
			resp.Body.Close()
		}
		close(synth)
	}()
	time.Sleep(100 * time.Millisecond)
	chat := make(chan struct{})
	go func() { // waits for the song, then takes the card
		resp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(`{"model":"a"}`))
		if err == nil {
			resp.Body.Close()
		}
		close(chat)
	}()
	time.Sleep(100 * time.Millisecond)
	resp, err := http.Get(srv.URL + "/health")
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	f.r.mu.Lock()
	n := len(f.r.queue)
	f.r.mu.Unlock()
	if n != 1 {
		t.Fatalf("queue %d after a probe", n)
	}
	<-synth
	<-chat
	time.Sleep(200 * time.Millisecond)
	if st := f.s.State(); st.ID != "a" {
		t.Fatalf("the probe brought YuE2 back: %+v", st)
	}
}

// Freeing the card also drops the changes waiting for it: a queued model
// does not load right after the user asked for the card back.
func TestStopDropsQueue(t *testing.T) {
	f := newRouterFixture(t, time.Minute)
	srv := httptest.NewServer(f.r)
	defer srv.Close()
	resp, _ := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(`{"model":"a"}`))
	resp.Body.Close()
	go func() {
		resp, err := http.Post(srv.URL+"/slow?ms=500", "application/json", strings.NewReader(`{"model":"a"}`))
		if err == nil {
			resp.Body.Close()
		}
	}()
	time.Sleep(100 * time.Millisecond)
	got := make(chan int)
	go func() {
		resp, err := http.Post(srv.URL+"/v1/images/generations", "application/json", strings.NewReader(`{"model":"b"}`))
		if err != nil {
			got <- 0
			return
		}
		resp.Body.Close()
		got <- resp.StatusCode
	}()
	time.Sleep(100 * time.Millisecond)
	f.r.Stop()
	if code := <-got; code != http.StatusServiceUnavailable {
		t.Fatalf("queued request: %d", code)
	}
	time.Sleep(700 * time.Millisecond)
	if st := f.s.State(); st.State != "stopped" || pidOf(t, f.b) != 0 {
		t.Fatalf("the card was taken again: %+v", st)
	}
}

// A Rescan during a scan wins: the scan that began before it does not
// store its older list as fresh.
func TestRescanDuringScanWins(t *testing.T) {
	f := newRouterFixture(t, time.Minute)
	f.r.Present()
	gen := f.r.scanGen()
	f.r.Rescan()
	f.r.storeScan(nil, gen) // a scan begun before the Rescan ends now
	if f.r.fresh() {
		t.Fatal("a scan older than the Rescan was stored as fresh")
	}
}

func TestContentRangeWithoutTotal(t *testing.T) {
	if !rangeStarts("bytes 100-199/*", 100) || rangeStarts("bytes 0-199/200", 100) || rangeStarts("", 100) {
		t.Fatal("rangeStarts")
	}
}

// postAsync posts body to path and sends the answer's status (0 on error)
// and body.
func postAsync(url, body string) chan *http.Response {
	got := make(chan *http.Response, 1)
	go func() {
		resp, err := http.Post(url, "application/json", strings.NewReader(body))
		if err != nil {
			got <- nil
			return
		}
		b, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		resp.Body = io.NopCloser(bytes.NewReader(b))
		got <- resp
	}()
	return got
}

func waitWaiting(t *testing.T, r *Router) BusyState {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		if st := r.Busy(); st.Why != "" {
			return st
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("no change waits for a busy child")
	return BusyState{}
}

// A child busy with work no request holds (a song) is not replaced until
// it says it is done.
func TestRouterWaitsForBusyChild(t *testing.T) {
	f := newRouterFixtureArgs(t, time.Minute, []string{"-fake-busy", "800ms"}, nil)
	srv := httptest.NewServer(f.r)
	defer srv.Close()
	call(t, f.r, "/v1/chat/completions", `{"model":"a"}`)
	start := time.Now()
	got := postAsync(srv.URL+"/v1/images/generations", `{"model":"b"}`)
	st := waitWaiting(t, f.r)
	if st.ID != "a" || st.Next != "b" || st.Why != "1 song running" {
		t.Fatalf("busy state %+v", st)
	}
	resp := <-got
	if resp == nil || resp.Header.Get("X-Fake-Entry") != "b" {
		t.Fatalf("b: %v", resp)
	}
	if d := time.Since(start); d < 600*time.Millisecond {
		t.Fatalf("a was replaced %v in, while busy", d)
	}
	if st := f.r.Busy(); st.Why != "" {
		t.Fatalf("still waiting after the change: %+v", st)
	}
}

// A request that waits past -switch-timeout for a busy child is told why.
func TestRouterBusyTimeoutSaysWhy(t *testing.T) {
	f := newRouterFixtureArgs(t, 300*time.Millisecond, []string{"-fake-busy", "1m"}, nil)
	call(t, f.r, "/v1/chat/completions", `{"model":"a"}`)
	rec := call(t, f.r, "/v1/images/generations", `{"model":"b"}`)
	if rec.Code != http.StatusServiceUnavailable || !strings.Contains(rec.Body.String(), "1 song running") {
		t.Fatalf("%d %s", rec.Code, rec.Body)
	}
	time.Sleep(200 * time.Millisecond)
	if st := f.s.State(); st.ID != "a" || st.State != "ready" {
		t.Fatalf("a busy child was replaced: %+v", st)
	}
}

// Freeing the card does not wait for a busy child.
func TestStopOverridesBusy(t *testing.T) {
	f := newRouterFixtureArgs(t, time.Minute, []string{"-fake-busy", "1m"}, nil)
	srv := httptest.NewServer(f.r)
	defer srv.Close()
	call(t, f.r, "/v1/chat/completions", `{"model":"a"}`)
	got := postAsync(srv.URL+"/v1/images/generations", `{"model":"b"}`)
	waitWaiting(t, f.r)
	f.r.Stop()
	select {
	case resp := <-got:
		if resp == nil || resp.StatusCode != http.StatusServiceUnavailable {
			t.Fatalf("queued request: %v", resp)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("the queued request still waits after Stop")
	}
	time.Sleep(200 * time.Millisecond)
	if st := f.s.State(); st.State != "stopped" || pidOf(t, f.b) != 0 {
		t.Fatalf("after Stop: %+v", st)
	}
}

// Cancelling what keeps the child busy lets the waiting change go on.
func TestCancelBusyResumesQueue(t *testing.T) {
	f := newRouterFixtureArgs(t, time.Minute, []string{"-fake-busy", "1m"}, nil)
	srv := httptest.NewServer(f.r)
	defer srv.Close()
	call(t, f.r, "/v1/chat/completions", `{"model":"a"}`)
	got := postAsync(srv.URL+"/v1/images/generations", `{"model":"b"}`)
	waitWaiting(t, f.r)
	if err := f.r.CancelBusy(); err != nil {
		t.Fatal(err)
	}
	select {
	case resp := <-got:
		if resp == nil || resp.Header.Get("X-Fake-Entry") != "b" {
			t.Fatalf("b: %v", resp)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("the change still waits after the cancel")
	}
}

// While a change waits for a song, cancelling that song (POST /job) goes
// straight to the child: queued behind the change, it would wait for
// the very song it cancels.
func TestJobCancelPassesQueue(t *testing.T) {
	f := newRouterFixture(t, time.Minute)
	m := fakeEntry(t, "m", "-fake-busy", "1m")
	m.Family = "music"
	m.Files = []File{{Dest: "files/m", Size: 1}}
	writeSized(t, filepath.Join(f.s.root, "files/m"), 1)
	f.r.cat = catalogOf(f.a, f.b, f.c, m)
	f.r.Rescan()
	srv := httptest.NewServer(f.r)
	defer srv.Close()
	defer f.r.Stop() // the change still waits for the song
	call(t, f.r, "/synth", `{}`)
	postAsync(srv.URL+"/v1/chat/completions", `{"model":"a"}`)
	waitWaiting(t, f.r)
	got := postAsync(srv.URL+"/job?id=1&cancel", ``)
	select {
	case resp := <-got:
		if resp == nil || resp.Header.Get("X-Fake-Entry") != "m" {
			t.Fatalf("POST /job: %v", resp)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("POST /job waits behind the change")
	}
}

// A child that cannot answer /busy for a reason other than not knowing
// the route (an error) is not taken as free: its song may be running.
func TestBusyErrorIsNotFree(t *testing.T) {
	f := newRouterFixtureArgs(t, time.Minute, []string{"-fake-busy-500"}, nil)
	srv := httptest.NewServer(f.r)
	defer srv.Close()
	defer f.r.Stop()
	call(t, f.r, "/v1/chat/completions", `{"model":"a"}`)
	postAsync(srv.URL+"/v1/images/generations", `{"model":"b"}`)
	time.Sleep(500 * time.Millisecond)
	if st := f.s.State(); st.ID != "a" {
		t.Fatalf("a child whose /busy failed was replaced: %+v", st)
	}
}

// A request that comes back for the change as the wait for a busy child
// ends without it (all its clients timed out) does not let the change
// through while the child is still busy.
func TestRetryDuringBusyWaitDoesNotLoad(t *testing.T) {
	f := newRouterFixtureArgs(t, 200*time.Millisecond, []string{"-fake-busy", "1m"}, nil)
	f.r.busyEvery = 300 * time.Millisecond
	srv := httptest.NewServer(f.r)
	defer srv.Close()
	defer f.r.Stop()
	call(t, f.r, "/v1/chat/completions", `{"model":"a"}`)
	var once sync.Once
	f.r.hook = func(stage string) {
		if stage != "busy-waited" {
			return
		}
		once.Do(func() { // the client of b comes back
			f.r.mu.Lock()
			f.r.queue[0].waiters++
			f.r.mu.Unlock()
		})
	}
	postAsync(srv.URL+"/v1/images/generations", `{"model":"b"}`)
	time.Sleep(800 * time.Millisecond)
	if st := f.s.State(); st.ID != "a" {
		t.Fatalf("a busy child was replaced: %+v", st)
	}
}

// A probe that reaches the child just before the load does not fail the
// change: it waits for the probe and loads.
func TestProbeBeforeLoadDoesNotFailChange(t *testing.T) {
	f := newRouterFixture(t, time.Minute)
	call(t, f.r, "/v1/chat/completions", `{"model":"a"}`)
	var once sync.Once
	f.r.hook = func(stage string) {
		if stage != "loading" {
			return
		}
		once.Do(func() {
			_, release, ok := f.s.Acquire()
			if ok {
				time.AfterFunc(100*time.Millisecond, release)
			}
		})
	}
	if rec := call(t, f.r, "/v1/images/generations", `{"model":"b"}`); rec.Header().Get("X-Fake-Entry") != "b" {
		t.Fatalf("%d %s", rec.Code, rec.Body)
	}
}

func TestFamilyOfSpeech(t *testing.T) {
	for _, p := range []string{"/v1/audio/speech", "/v1/audio/voices"} {
		if got := FamilyOf(p); got != "speech" {
			t.Errorf("%s: %q", p, got)
		}
	}
}

// speechFixture has a listen entry l and two speech entries s1 and s2.
func speechFixture(t *testing.T) *routerFixture {
	t.Helper()
	s := newFakeSupervisor(t)
	l, s1, s2 := fakeEntry(t, "l"), fakeEntry(t, "s1"), fakeEntry(t, "s2")
	l.Family, s1.Family, s2.Family = "listen", "speech", "speech"
	for _, e := range []*Entry{&l, &s1, &s2} {
		e.Files = []File{{Dest: "files/" + e.ID, Size: 1}}
		writeSized(t, filepath.Join(s.root, e.Files[0].Dest), 1)
	}
	r := NewRouter(s.root, catalogOf(l, s1, s2), s, NewHub(), time.Minute)
	r.busyEvery = 50 * time.Millisecond
	return &routerFixture{r: r, s: s, a: l, b: s1, c: s2}
}

// A GET has no body: its model comes from the query string.
func TestModelFromTheQuery(t *testing.T) {
	f := speechFixture(t)
	rec := httptest.NewRecorder()
	f.r.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/audio/voices?model=s2", nil))
	if got := rec.Header().Get("X-Fake-Entry"); got != "s2" {
		t.Fatalf("%d %s, served by %q", rec.Code, rec.Body, got)
	}
}

// The live route's body is passed on as it comes: the child answers the
// first piece before the client has sent the rest.
func TestLiveStreamBodyNotBuffered(t *testing.T) {
	f := speechFixture(t)
	srv := httptest.NewServer(f.r)
	defer srv.Close()
	pr, pw := io.Pipe()
	req, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/audio/transcriptions/stream?model=l", pr)
	req.Header.Set("Content-Type", "application/octet-stream")
	got := make(chan *http.Response, 1)
	go func() {
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			got <- nil
			return
		}
		got <- resp
	}()
	pw.Write([]byte("abcd"))
	var resp *http.Response
	select {
	case resp = <-got:
	case <-time.After(5 * time.Second):
		t.Fatal("no answer while the body is still open: the router waits for it")
	}
	if resp == nil || resp.Header.Get("X-Fake-Entry") != "l" {
		t.Fatalf("resp %v", resp)
	}
	defer resp.Body.Close()
	r := bufio.NewReader(resp.Body)
	if l, err := r.ReadString('\n'); err != nil || l != `{"text":"abcd"}`+"\n" {
		t.Fatalf("%q %v", l, err)
	}
	pw.Write([]byte("ef"))
	if l, _ := r.ReadString('\n'); l != `{"text":"ef"}`+"\n" {
		t.Fatalf("%q", l)
	}
	pw.Close()
	if l, _ := r.ReadString('\n'); l != `{"final":"6 bytes"}`+"\n" {
		t.Fatalf("%q", l)
	}
}

// A change waiting for a child busy with a live stream says so, and the
// cancel ends the stream: in-flight work that lasts minutes is shown, not
// waited on in silence.
func TestBusyShownWhileLiveStreamInFlight(t *testing.T) {
	f := speechFixture(t)
	srv := httptest.NewServer(f.r)
	defer srv.Close()
	pr, pw := io.Pipe()
	defer pw.Close()
	req, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/audio/transcriptions/stream?model=l", pr)
	respc := make(chan *http.Response, 1)
	go func() {
		resp, _ := http.DefaultClient.Do(req)
		respc <- resp
	}()
	pw.Write([]byte("x"))
	resp := <-respc
	if resp == nil {
		t.Fatal("no stream")
	}
	defer resp.Body.Close()
	r := bufio.NewReader(resp.Body)
	r.ReadString('\n')

	got := postAsync(srv.URL+"/v1/audio/speech", `{"model":"s1"}`)
	st := waitWaiting(t, f.r)
	if st.ID != "l" || st.Next != "s1" || st.Why != "transcribing" {
		t.Fatalf("busy state %+v", st)
	}
	if err := f.r.CancelBusy(); err != nil {
		t.Fatal(err)
	}
	if l, _ := r.ReadString('\n'); l != `{"error":"cancelled"}`+"\n" {
		t.Fatalf("%q", l)
	}
	select {
	case resp := <-got:
		if resp == nil || resp.Header.Get("X-Fake-Entry") != "s1" {
			t.Fatalf("s1: %v", resp)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the change still waits after the cancel")
	}
}

func TestSpeechFieldsOnlyOnSpeech(t *testing.T) {
	e := Entry{ID: "x", Family: "chat", Name: "x", Args: []string{"-model"}, Voices: []string{"a"},
		Files: []File{{URL: "https://huggingface.co/a/b/resolve/0123456789012345678901234567890123456789/f", Dest: "f", Size: 1, SHA256: strings.Repeat("a", 64)}}}
	if err := e.check(); err == nil || !strings.Contains(err.Error(), "speech") {
		t.Errorf("err = %v", err)
	}
	e.Family = "speech"
	if err := e.check(); err != nil {
		t.Errorf("speech entry refused: %v", err)
	}
}
