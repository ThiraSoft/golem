package main

import (
	"bufio"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ThiraSoft/golem/sample"
	"github.com/ThiraSoft/golem/stt"
)

// fakeLive answers each read of the body with a segment: the bytes read,
// after a space. err replaces the final text.
type fakeLive struct {
	err       error
	cancelled atomic.Int32
	block     chan struct{} // when set, waits on it (or ctx) after the first segment
}

func (f *fakeLive) TranscribeStream(ctx context.Context, pcm io.Reader, segment func(string)) (string, error) {
	buf := make([]byte, 4096)
	var all []string
	for {
		n, err := pcm.Read(buf)
		if n > 0 {
			all = append(all, string(buf[:n]))
			segment(" " + string(buf[:n]))
			if f.block != nil {
				select {
				case <-f.block:
				case <-ctx.Done():
					f.cancelled.Add(1)
					return "", ctx.Err()
				}
			}
		}
		if err == io.EOF {
			break
		}
		if err != nil {
			if ctx.Err() != nil {
				f.cancelled.Add(1)
			}
			return "", err
		}
	}
	if f.err != nil {
		return "", f.err
	}
	return strings.Join(all, " "), nil
}

func liveServer(f streamTranscriber) *httptest.Server {
	s := NewServer(nil, nil, "x", nil, sample.Params{})
	s.live = f
	return httptest.NewServer(s.Handler())
}

const liveRoute = "/v1/audio/transcriptions/stream"

func line(t *testing.T, r *bufio.Reader) map[string]string {
	t.Helper()
	b, err := r.ReadBytes('\n')
	if err != nil {
		t.Fatalf("reading: %v (read %q)", err, b)
	}
	var m map[string]string
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatalf("line %q: %v", b, err)
	}
	return m
}

func openLive(t *testing.T, ctx context.Context, url string) (*io.PipeWriter, *http.Response) {
	t.Helper()
	pr, pw := io.Pipe()
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, url, pr)
	req.Header.Set("Content-Type", "application/octet-stream")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	return pw, resp
}

func TestLiveSegmentsBeforeTheEnd(t *testing.T) {
	srv := liveServer(&fakeLive{})
	defer srv.Close()
	pw, resp := openLive(t, context.Background(), srv.URL+liveRoute+"?rate=24000")
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK || !strings.HasPrefix(resp.Header.Get("Content-Type"), "application/x-ndjson") {
		t.Fatalf("code %d, type %q", resp.StatusCode, resp.Header.Get("Content-Type"))
	}
	r := bufio.NewReader(resp.Body)
	pw.Write([]byte("one"))
	if m := line(t, r); m["text"] != " one" {
		t.Fatalf("line %v", m)
	}
	pw.Write([]byte("two"))
	if m := line(t, r); m["text"] != " two" {
		t.Fatalf("line %v", m)
	}
	pw.Close()
	if m := line(t, r); m["final"] != "one two" {
		t.Fatalf("line %v", m)
	}
}

func TestLiveOneAtATime(t *testing.T) {
	defer func(d time.Duration) { streamWait = d }(streamWait)
	streamWait = 50 * time.Millisecond
	srv := liveServer(&fakeLive{})
	defer srv.Close()
	pw, resp := openLive(t, context.Background(), srv.URL+liveRoute)
	defer resp.Body.Close()
	defer pw.Close()
	second, err := http.Post(srv.URL+liveRoute, "application/octet-stream", strings.NewReader("x"))
	if err != nil {
		t.Fatal(err)
	}
	second.Body.Close()
	if second.StatusCode != http.StatusConflict {
		t.Fatalf("second stream: code %d, want 409", second.StatusCode)
	}
	pw.Close()
	io.Copy(io.Discard, resp.Body)
	third, err := http.Post(srv.URL+liveRoute, "application/octet-stream", strings.NewReader("x"))
	if err != nil {
		t.Fatal(err)
	}
	third.Body.Close()
	if third.StatusCode != http.StatusOK {
		t.Fatalf("after the first ended: code %d", third.StatusCode)
	}
}

func TestLiveRate(t *testing.T) {
	srv := liveServer(&fakeLive{})
	defer srv.Close()
	for q, code := range map[string]int{"?rate=16000": 400, "?rate=abc": 400, "?rate=24000": 200, "": 200} {
		resp, err := http.Post(srv.URL+liveRoute+q, "application/octet-stream", strings.NewReader("x"))
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if resp.StatusCode != code {
			t.Errorf("%q: code %d, want %d", q, resp.StatusCode, code)
		}
	}
}

func TestLiveRouteAbsentWithoutSTT(t *testing.T) {
	srv := httptest.NewServer(NewServer(nil, nil, "x", nil, sample.Params{}).Handler())
	defer srv.Close()
	resp, err := http.Post(srv.URL+liveRoute, "application/octet-stream", strings.NewReader("x"))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound {
		t.Errorf("code %d", resp.StatusCode)
	}
}

func TestLiveClientGoneStopsAndFreesTheRoute(t *testing.T) {
	f := &fakeLive{}
	srv := liveServer(f)
	defer srv.Close()
	ctx, cancel := context.WithCancel(context.Background())
	pw, resp := openLive(t, ctx, srv.URL+liveRoute)
	defer pw.Close()
	r := bufio.NewReader(resp.Body)
	pw.Write([]byte("one"))
	line(t, r)
	cancel()
	resp.Body.Close()
	deadline := time.Now().Add(time.Second)
	for f.cancelled.Load() == 0 && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if f.cancelled.Load() == 0 {
		t.Fatal("the transcription went on after the client left")
	}
	var code int
	for time.Now().Before(deadline.Add(time.Second)) {
		resp, err := http.Post(srv.URL+liveRoute, "application/octet-stream", strings.NewReader("x"))
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if code = resp.StatusCode; code == http.StatusOK {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("after the cut: code %d", code)
}

func TestLiveError(t *testing.T) {
	srv := liveServer(&fakeLive{err: errors.New("model down")})
	defer srv.Close()
	resp, err := http.Post(srv.URL+liveRoute, "application/octet-stream", strings.NewReader("x"))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	r := bufio.NewReader(resp.Body)
	line(t, r)
	if m := line(t, r); m["error"] != "model down" || m["final"] != "" {
		t.Fatalf("last line %v", m)
	}
}

func TestLiveWaitsForTheSlot(t *testing.T) {
	srv := liveServer(&fakeLive{})
	defer srv.Close()
	pw, resp := openLive(t, context.Background(), srv.URL+liveRoute)
	defer resp.Body.Close()
	code := make(chan int, 1)
	go func() {
		r, err := http.Post(srv.URL+liveRoute, "application/octet-stream", strings.NewReader("x"))
		if err != nil {
			code <- 0
			return
		}
		r.Body.Close()
		code <- r.StatusCode
	}()
	time.Sleep(300 * time.Millisecond)
	pw.Close()
	io.Copy(io.Discard, resp.Body)
	if c := <-code; c != http.StatusOK {
		t.Fatalf("second stream: code %d", c)
	}
}

func TestBusyWhileTranscribing(t *testing.T) {
	f := &fakeLive{block: make(chan struct{})}
	srv := liveServer(f)
	defer srv.Close()
	pw, resp := openLive(t, context.Background(), srv.URL+liveRoute)
	defer resp.Body.Close()
	defer pw.Close()
	r := bufio.NewReader(resp.Body)
	pw.Write([]byte("one"))
	line(t, r)
	waitBusy(t, srv.URL, busyReply{Busy: true, Why: "transcribing"})
	c, err := http.Post(srv.URL+"/busy/cancel", "application/json", nil)
	if err != nil {
		t.Fatal(err)
	}
	c.Body.Close()
	if m := line(t, r); m["error"] != "cancelled" {
		t.Fatalf("line %v", m)
	}
	waitBusy(t, srv.URL, busyReply{})
}

// fakeStream stands for stt.Live in the adapter's tests.
type fakeStream struct {
	mu      sync.Mutex
	samples []float32
	text    chan stt.Segment
	closed  bool
}

func newFakeStream() *fakeStream { return &fakeStream{text: make(chan stt.Segment, 8)} }

func (f *fakeStream) Write(s []float32) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.samples = append(f.samples, s...)
}
func (f *fakeStream) Text() <-chan stt.Segment { return f.text }
func (f *fakeStream) Err() error               { return nil }
func (f *fakeStream) Close() error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if !f.closed {
		f.closed = true
		f.text <- stt.Segment{Text: " hello"}
		close(f.text)
	}
	return nil
}

// chunked hands its bytes over in reads of the given sizes.
type chunked struct {
	data  []byte
	sizes []int
}

func (c *chunked) Read(p []byte) (int, error) {
	if len(c.data) == 0 {
		return 0, io.EOF
	}
	n := len(c.data)
	if len(c.sizes) > 0 {
		n, c.sizes = min(c.sizes[0], n), c.sizes[1:]
	}
	n = copy(p, c.data[:n])
	c.data = c.data[n:]
	return n, nil
}

func TestLiveAdapterCarriesAnOddByteAndAddsSilence(t *testing.T) {
	fs := newFakeStream()
	a := liveAdapter{open: func(context.Context) (liveStream, error) { return fs, nil }}
	pcm := make([]byte, 6)
	binary.LittleEndian.PutUint16(pcm[0:], uint16(16384))
	binary.LittleEndian.PutUint16(pcm[2:], uint16(0xC000)) // -16384, split across two reads
	binary.LittleEndian.PutUint16(pcm[4:], 0)
	var segs []string
	text, err := a.TranscribeStream(context.Background(), &chunked{data: pcm, sizes: []int{3, 3}}, func(s string) { segs = append(segs, s) })
	if err != nil || text != "hello" || len(segs) != 1 {
		t.Fatalf("text %q, segments %v, err %v", text, segs, err)
	}
	if fs.samples[0] != 0.5 || fs.samples[1] != -0.5 {
		t.Errorf("samples %v", fs.samples[:3])
	}
	if n := len(fs.samples) - 3; n != int(liveTrailingSilence.Seconds()*24000) {
		t.Errorf("%d samples of trailing silence", n)
	}
}

func TestLiveAdapterRefusesTooLong(t *testing.T) {
	defer func(d time.Duration) { liveMax = d }(liveMax)
	liveMax = time.Second
	fs := newFakeStream()
	a := liveAdapter{open: func(context.Context) (liveStream, error) { return fs, nil }}
	_, err := a.TranscribeStream(context.Background(), strings.NewReader(strings.Repeat("\x00", 2*24000*2)), func(string) {})
	if err == nil || !strings.Contains(err.Error(), "longer than") {
		t.Errorf("err = %v", err)
	}
}

// Behind the request log, as main serves it: the log's writer must let the
// handler turn on full duplex, or the first line written ends the body.
func TestLiveThroughTheRequestLog(t *testing.T) {
	s := NewServer(nil, nil, "x", nil, sample.Params{})
	s.live = &fakeLive{}
	srv := httptest.NewServer(logging(io.Discard, s.Handler()))
	defer srv.Close()
	pw, resp := openLive(t, context.Background(), srv.URL+liveRoute)
	defer resp.Body.Close()
	r := bufio.NewReader(resp.Body)
	pw.Write([]byte("one"))
	if m := line(t, r); m["text"] != " one" {
		t.Fatalf("line %v", m)
	}
	pw.Write([]byte("two"))
	if m := line(t, r); m["text"] != " two" {
		t.Fatalf("line %v", m)
	}
	pw.Close()
	if m := line(t, r); m["final"] != "one two" {
		t.Fatalf("line %v", m)
	}
}

// curl -T sends "Expect: 100-continue": the answer's headers go before the
// body is read, and the server must still read it.
func TestLiveWithExpectContinue(t *testing.T) {
	s := NewServer(nil, nil, "x", nil, sample.Params{})
	s.live = &fakeLive{}
	srv := httptest.NewServer(logging(io.Discard, s.Handler()))
	defer srv.Close()
	pr, pw := io.Pipe()
	req, _ := http.NewRequest(http.MethodPost, srv.URL+liveRoute, pr)
	req.Header.Set("Expect", "100-continue")
	go func() {
		pw.Write([]byte("one"))
		pw.Close()
	}()
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	r := bufio.NewReader(resp.Body)
	if m := line(t, r); m["text"] != " one" {
		t.Fatalf("line %v", m)
	}
	if m := line(t, r); m["final"] != "one" {
		t.Fatalf("line %v", m)
	}
}

// A client that holds its body open in silence still gets ended by
// /busy/cancel: the read waiting for it is cut, not left to the client.
func TestBusyCancelEndsASilentStream(t *testing.T) {
	srv := liveServer(&fakeLive{})
	defer srv.Close()
	pw, resp := openLive(t, context.Background(), srv.URL+liveRoute)
	defer resp.Body.Close()
	defer pw.Close()
	r := bufio.NewReader(resp.Body)
	pw.Write([]byte("one"))
	line(t, r)
	waitBusy(t, srv.URL, busyReply{Busy: true, Why: "transcribing"})
	c, err := http.Post(srv.URL+"/busy/cancel", "application/json", nil)
	if err != nil {
		t.Fatal(err)
	}
	c.Body.Close()
	got := make(chan map[string]string, 1)
	go func() { got <- line(t, r) }()
	select {
	case m := <-got:
		if m["error"] != "cancelled" {
			t.Fatalf("line %v", m)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("the cancel waits for the silent client to send something")
	}
	waitBusy(t, srv.URL, busyReply{})
}
