package studio

import (
	"bufio"
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func listenServer(t *testing.T) (*routerFixture, *httptest.Server, *Listen) {
	t.Helper()
	f := speechFixture(t)
	l := NewListen(f.r)
	mux := http.NewServeMux()
	l.Mount(mux)
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return f, srv, l
}

func postBytes(t *testing.T, url, ctype string, body []byte) *http.Response {
	t.Helper()
	resp, err := http.Post(url, ctype, bytes.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	return resp
}

func openSession(t *testing.T, base string) string {
	t.Helper()
	resp := postBytes(t, base+"/studio/api/listen?model=l", "application/json", []byte("{}"))
	defer resp.Body.Close()
	var v struct {
		ID    string `json:"id"`
		Error any    `json:"error"`
	}
	json.NewDecoder(resp.Body).Decode(&v)
	if resp.StatusCode != http.StatusOK || v.ID == "" {
		t.Fatalf("open: %d %+v", resp.StatusCode, v)
	}
	return v.ID
}

// events reads the session's server-sent events until the stream ends.
func events(t *testing.T, base, id string) chan string {
	t.Helper()
	out := make(chan string, 32)
	resp, err := http.Get(base + "/studio/api/listen/" + id + "/events")
	if err != nil {
		t.Fatal(err)
	}
	if ct := resp.Header.Get("Content-Type"); !strings.HasPrefix(ct, "text/event-stream") {
		t.Fatalf("content type %q", ct)
	}
	go func() {
		defer resp.Body.Close()
		defer close(out)
		sc := bufio.NewScanner(resp.Body)
		for sc.Scan() {
			if d, ok := strings.CutPrefix(sc.Text(), "data: "); ok {
				out <- d
			}
		}
	}()
	return out
}

func next(t *testing.T, c chan string) string {
	t.Helper()
	select {
	case s, ok := <-c:
		if !ok {
			t.Fatal("events ended")
		}
		return s
	case <-time.After(5 * time.Second):
		t.Fatal("no event")
	}
	return ""
}

func TestListenSessionRelaysSegmentsThenFinal(t *testing.T) {
	_, srv, _ := listenServer(t)
	id := openSession(t, srv.URL)
	ev := events(t, srv.URL, id)
	for _, chunk := range []string{"abcd", "ef"} {
		resp := postBytes(t, srv.URL+"/studio/api/listen/"+id+"/audio", "application/octet-stream", []byte(chunk))
		resp.Body.Close()
		if resp.StatusCode != http.StatusNoContent {
			t.Fatalf("audio: %d", resp.StatusCode)
		}
		if got := next(t, ev); got != `{"text":"`+chunk+`"}` {
			t.Fatalf("event %q", got)
		}
	}
	postBytes(t, srv.URL+"/studio/api/listen/"+id+"/end", "application/json", []byte("{}")).Body.Close()
	if got := next(t, ev); got != `{"final":"6 bytes"}` {
		t.Fatalf("event %q", got)
	}
	if _, ok := <-ev; ok {
		t.Fatal("events go on after the final")
	}
}

func TestListenOneSessionAtATime(t *testing.T) {
	_, srv, _ := listenServer(t)
	openSession(t, srv.URL)
	resp := postBytes(t, srv.URL+"/studio/api/listen?model=l", "application/json", []byte("{}"))
	resp.Body.Close()
	if resp.StatusCode != http.StatusConflict {
		t.Fatalf("second session: %d", resp.StatusCode)
	}
}

func TestListenIdleSessionEnds(t *testing.T) {
	_, srv, l := listenServer(t)
	l.idle = 150 * time.Millisecond
	id := openSession(t, srv.URL)
	ev := events(t, srv.URL, id)
	postBytes(t, srv.URL+"/studio/api/listen/"+id+"/audio", "application/octet-stream", []byte("xy")).Body.Close()
	next(t, ev)
	// No chunk for longer than idle: the child is told the speech ended.
	if got := next(t, ev); got != `{"final":"2 bytes"}` {
		t.Fatalf("event %q", got)
	}
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		resp := postBytes(t, srv.URL+"/studio/api/listen?model=l", "application/json", []byte("{}"))
		resp.Body.Close()
		if resp.StatusCode == http.StatusOK {
			return
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatal("no new session after the idle one ended")
}

func TestListenUnknownSession(t *testing.T) {
	_, srv, _ := listenServer(t)
	resp := postBytes(t, srv.URL+"/studio/api/listen/nope/audio", "application/octet-stream", []byte("x"))
	resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("%d", resp.StatusCode)
	}
}

func TestListenChunkTooLarge(t *testing.T) {
	_, srv, _ := listenServer(t)
	id := openSession(t, srv.URL)
	resp := postBytes(t, srv.URL+"/studio/api/listen/"+id+"/audio", "application/octet-stream", make([]byte, 1<<20+1))
	resp.Body.Close()
	if resp.StatusCode != http.StatusRequestEntityTooLarge {
		t.Fatalf("%d", resp.StatusCode)
	}
}

func TestListenWrongFamily(t *testing.T) {
	_, srv, _ := listenServer(t)
	resp := postBytes(t, srv.URL+"/studio/api/listen?model=s1", "application/json", []byte("{}"))
	resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("%d", resp.StatusCode)
	}
}

// The studio's own guard lets the audio chunks through: they are not JSON.
func TestSameSiteLetsAudioChunksThrough(t *testing.T) {
	h := sameSite(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(204) }))
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/studio/api/listen/x/audio", strings.NewReader("pcm"))
	req.Header.Set("Content-Type", "application/octet-stream")
	h.ServeHTTP(rec, req)
	if rec.Code != 204 {
		t.Fatalf("%d", rec.Code)
	}
	rec = httptest.NewRecorder()
	req = httptest.NewRequest(http.MethodPost, "/studio/api/listen/x/audio", strings.NewReader("pcm"))
	req.Header.Set("Content-Type", "text/plain")
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusUnsupportedMediaType {
		t.Fatalf("text/plain chunk: %d", rec.Code)
	}
}

func TestListenState(t *testing.T) {
	_, srv, _ := listenServer(t)
	id := openSession(t, srv.URL)
	for path, want := range map[string]int{id: 200, "nope": 404} {
		resp, err := http.Get(srv.URL + "/studio/api/listen/" + path)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if resp.StatusCode != want {
			t.Errorf("%s: %d", path, resp.StatusCode)
		}
	}
}

// A piece the child takes long to read does not count as silence: the idle
// clock stops while it is written.
func TestListenIdleDoesNotCountASlowWrite(t *testing.T) {
	l := &Listen{idle: 100 * time.Millisecond}
	pr, pw := io.Pipe()
	s := &listenSession{id: "s", pw: pw, more: make(chan struct{})}
	s.timer = time.AfterFunc(l.idle, s.finish)
	l.sess = s
	go func() {
		time.Sleep(300 * time.Millisecond) // the child is busy with what came before
		io.Copy(io.Discard, pr)
	}()
	mux := http.NewServeMux()
	l.Mount(mux)
	rec := httptest.NewRecorder()
	mux.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/studio/api/listen/s/audio", strings.NewReader("abcd")))
	if rec.Code != http.StatusNoContent {
		t.Fatalf("slow piece: %d %s", rec.Code, rec.Body)
	}
	rec = httptest.NewRecorder()
	mux.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/studio/api/listen/s/audio", strings.NewReader("efgh")))
	if rec.Code != http.StatusNoContent {
		t.Fatalf("the next piece, right after: %d %s (the session was ended during the slow write)", rec.Code, rec.Body)
	}
}

// An EventSource that reconnects sends the last id it saw: it gets what
// came after, not the session again from the start.
func TestListenEventsResumeAfterLastEventID(t *testing.T) {
	_, srv, _ := listenServer(t)
	id := openSession(t, srv.URL)
	ev := events(t, srv.URL, id)
	for _, chunk := range []string{"ab", "cd"} {
		postBytes(t, srv.URL+"/studio/api/listen/"+id+"/audio", "application/octet-stream", []byte(chunk)).Body.Close()
		next(t, ev)
	}
	req, _ := http.NewRequest(http.MethodGet, srv.URL+"/studio/api/listen/"+id+"/events", nil)
	req.Header.Set("Last-Event-ID", "1")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	sc := bufio.NewScanner(resp.Body)
	var lines []string
	for sc.Scan() && len(lines) < 2 {
		if sc.Text() != "" {
			lines = append(lines, sc.Text())
		}
	}
	if len(lines) != 2 || lines[0] != "id: 2" || lines[1] != `data: {"text":"cd"}` {
		t.Fatalf("resumed with %q", lines)
	}
}
