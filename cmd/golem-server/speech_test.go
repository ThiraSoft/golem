package main

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os/exec"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ThiraSoft/golem/cmd/golem-server/speech"
	"github.com/ThiraSoft/golem/sample"
)

// fakeVoice speaks two fixed frames and remembers what it was asked.
type fakeVoice struct {
	mu      sync.Mutex
	info    speech.Info
	asked   []speech.Request
	frames  [][]float32
	err     error
	capped  bool
	block   chan struct{} // when set, Speak waits on it (or on ctx) after its first frame
	started chan struct{}
	stopped chan error
	once    sync.Once
}

func newFakeVoice() *fakeVoice {
	return &fakeVoice{
		info:   speech.Info{Voices: []string{"alba", "estelle"}, Default: "estelle", Clone: true, ClipSeconds: [2]int{5, 30}, Languages: []string{"french_24l"}},
		frames: [][]float32{{0.25, -0.25}, {0.5}},
	}
}

func (f *fakeVoice) Info() speech.Info { return f.info }
func (f *fakeVoice) Close() error      { return nil }

func (f *fakeVoice) Speak(ctx context.Context, r speech.Request, frame func([]float32) error) (string, bool, error) {
	f.mu.Lock()
	f.asked = append(f.asked, r)
	f.mu.Unlock()
	if f.err != nil {
		return "", false, f.err
	}
	used := r.Voice
	if r.Clip != nil {
		used = "clip"
	} else if used != "alba" && used != "estelle" {
		used = f.info.Default
	}
	for i, fr := range f.frames {
		if err := frame(fr); err != nil {
			return used, false, err
		}
		if i == 0 && f.block != nil {
			if f.started != nil {
				f.once.Do(func() { close(f.started) })
			}
			select {
			case <-f.block:
			case <-ctx.Done():
				if f.stopped != nil {
					f.stopped <- ctx.Err()
				}
				return used, false, ctx.Err()
			}
		}
	}
	return used, f.capped, nil
}

func (f *fakeVoice) requests() []speech.Request {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]speech.Request(nil), f.asked...)
}

func (f *fakeVoice) pcm() []byte {
	var b []byte
	for _, fr := range f.frames {
		b = append(b, speech.PCM16(fr)...)
	}
	return b
}

func speechServer(t *testing.T, f *fakeVoice) http.Handler {
	t.Helper()
	s := NewServer(nil, nil, "x", nil, sample.Params{})
	s.SetTTS(f)
	return s.Handler()
}

func postJSON(t *testing.T, h http.Handler, path, body string) *httptest.ResponseRecorder {
	t.Helper()
	req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	return rec
}

func TestSpeechAnswersAWholeWAVByDefault(t *testing.T) {
	f := newFakeVoice()
	rec := postJSON(t, speechServer(t, f), "/v1/audio/speech", `{"input":"bonjour"}`)
	if rec.Code != http.StatusOK {
		t.Fatalf("code = %d: %s", rec.Code, rec.Body)
	}
	if ct := rec.Header().Get("Content-Type"); ct != "audio/wav" {
		t.Errorf("Content-Type = %q", ct)
	}
	body := rec.Body.Bytes()
	if len(body) != 44+len(f.pcm()) || string(body[:4]) != "RIFF" || string(body[8:12]) != "WAVE" {
		t.Fatalf("body of %d bytes, starting % x", len(body), body[:12])
	}
	if !bytes.Equal(body[44:], f.pcm()) {
		t.Error("samples changed")
	}
	if n := binary.LittleEndian.Uint32(body[40:]); n != uint32(len(f.pcm())) {
		t.Errorf("data size = %d, want the real one", n)
	}
	if rec.Header().Get("X-Sample-Rate") != "24000" || rec.Header().Get("Content-Length") == "" {
		t.Errorf("headers %v", rec.Header())
	}
	if got := rec.Header().Get("X-Voice-Used"); got != "estelle" {
		t.Errorf("X-Voice-Used = %q", got)
	}
}

func TestSpeechPassesVoiceSpeedAndLanguage(t *testing.T) {
	f := newFakeVoice()
	rec := postJSON(t, speechServer(t, f), "/v1/audio/speech", `{"input":"  salut  ","voice":"alba","lang_code":"fr"}`)
	if rec.Code != http.StatusOK {
		t.Fatalf("code = %d: %s", rec.Code, rec.Body)
	}
	got := f.requests()[0]
	if got.Text != "salut" || got.Voice != "alba" || got.Language != "fr" || got.Clip != nil {
		t.Errorf("request = %+v", got)
	}
	if rec.Header().Get("X-Voice-Used") != "alba" {
		t.Errorf("X-Voice-Used = %q", rec.Header().Get("X-Voice-Used"))
	}
}

func TestSpeechFallsBackOnAnUnknownVoice(t *testing.T) {
	rec := postJSON(t, speechServer(t, newFakeVoice()), "/v1/audio/speech", `{"input":"x","voice":"alloy"}`)
	if rec.Code != http.StatusOK || rec.Header().Get("X-Voice-Used") != "estelle" {
		t.Errorf("code %d, X-Voice-Used %q", rec.Code, rec.Header().Get("X-Voice-Used"))
	}
}

func TestSpeechIgnoresOpenAIFields(t *testing.T) {
	rec := postJSON(t, speechServer(t, newFakeVoice()), "/v1/audio/speech", `{"model":"tts-1","input":"x","instructions":"cheerful"}`)
	if rec.Code != http.StatusOK {
		t.Errorf("code = %d: %s", rec.Code, rec.Body)
	}
}

func TestSpeechAnswersRawPCMOnRequest(t *testing.T) {
	f := newFakeVoice()
	rec := postJSON(t, speechServer(t, f), "/v1/audio/speech", `{"input":"x","response_format":"pcm"}`)
	if !bytes.Equal(rec.Body.Bytes(), f.pcm()) {
		t.Errorf("body = % x", rec.Body.Bytes())
	}
	if ct := rec.Header().Get("Content-Type"); ct != "audio/pcm; rate=24000; channels=1; bits=16" {
		t.Errorf("Content-Type = %q", ct)
	}
}

func TestSpeechRefusals(t *testing.T) {
	for name, c := range map[string]struct {
		body string
		want string
	}{
		"format":     {`{"input":"x","response_format":"mp3"}`, "wav, pcm"},
		"empty text": {`{"input":"   "}`, "input"},
		"bad JSON":   {`{"input":`, "JSON"},
		"slow":       {`{"input":"x","speed":0.4}`, "0.5"},
		"fast":       {`{"input":"x","speed":3.5}`, "3"},
		"bad clip":   {`{"input":"x","voice":"data:audio/wav;base64,%%%"}`, "base64"},
	} {
		rec := postJSON(t, speechServer(t, newFakeVoice()), "/v1/audio/speech", c.body)
		if rec.Code != http.StatusBadRequest || !strings.Contains(rec.Body.String(), c.want) {
			t.Errorf("%s: %d %s, want 400 naming %q", name, rec.Code, rec.Body, c.want)
		}
	}
}

func TestSpeechEngineFaultsOfTheRequestAre400(t *testing.T) {
	f := newFakeVoice()
	f.info.NeedsVoiceText = true
	f.err = errors.Join(speech.ErrBadRequest, errors.New("voice_text: required"))
	rec := postJSON(t, speechServer(t, f), "/v1/audio/speech", `{"input":"x"}`)
	if rec.Code != http.StatusBadRequest {
		t.Errorf("code = %d", rec.Code)
	}
}

func TestSpeechFailureIs500(t *testing.T) {
	f := newFakeVoice()
	f.err = errors.New("the card fell over")
	rec := postJSON(t, speechServer(t, f), "/v1/audio/speech", `{"input":"x"}`)
	if rec.Code != http.StatusInternalServerError || !strings.Contains(rec.Body.String(), "fell over") {
		t.Errorf("%d %s", rec.Code, rec.Body)
	}
}

func TestSpeechRouteAbsentWithoutTTS(t *testing.T) {
	s := NewServer(nil, nil, "x", nil, sample.Params{})
	rec := postJSON(t, s.Handler(), "/v1/audio/speech", `{"input":"x"}`)
	if rec.Code != http.StatusNotFound {
		t.Errorf("code = %d", rec.Code)
	}
}

func TestSpeechStreamsPCMAsItComes(t *testing.T) {
	f := newFakeVoice()
	f.block, f.started = make(chan struct{}), make(chan struct{})
	ts := httptest.NewServer(speechServer(t, f))
	defer ts.Close()
	resp, err := http.Post(ts.URL+"/v1/audio/speech", "application/json", strings.NewReader(`{"input":"x","stream":true,"response_format":"pcm"}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.Header.Get("Content-Length") != "" || resp.ContentLength != -1 {
		t.Errorf("a stream with a length: %v", resp.Header)
	}
	// The first frame arrives while the engine still holds the second.
	first := make([]byte, 4)
	if _, err := io.ReadFull(resp.Body, first); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(first, speech.PCM16(f.frames[0])) {
		t.Errorf("first frame = % x", first)
	}
	close(f.block)
	rest, _ := io.ReadAll(resp.Body)
	if !bytes.Equal(rest, speech.PCM16(f.frames[1])) {
		t.Errorf("rest = % x", rest)
	}
}

func TestSpeechStreamsWAVWithAnUnknownLength(t *testing.T) {
	f := newFakeVoice()
	rec := postJSON(t, speechServer(t, f), "/v1/audio/speech", `{"input":"x","stream":true}`)
	body := rec.Body.Bytes()
	if len(body) != 44+len(f.pcm()) || binary.LittleEndian.Uint32(body[40:]) != 0xFFFFFFFF {
		t.Errorf("%d bytes, data size %#x", len(body), binary.LittleEndian.Uint32(body[40:]))
	}
}

func clipOf(seconds float64) string {
	pcm := make([]byte, int(seconds*24000)*2)
	return "data:audio/wav;base64," + base64.StdEncoding.EncodeToString(speech.WrapWAV(pcm, 24000))
}

func TestSpeechClipIsPassedAndNotKept(t *testing.T) {
	f := newFakeVoice()
	h := speechServer(t, f)
	body, _ := json.Marshal(map[string]any{"input": "x", "voice": clipOf(6), "voice_text": "bonjour"})
	rec := postJSON(t, h, "/v1/audio/speech", string(body))
	if rec.Code != http.StatusOK || rec.Header().Get("X-Voice-Used") != "clip" {
		t.Fatalf("%d %s, X-Voice-Used %q", rec.Code, rec.Body, rec.Header().Get("X-Voice-Used"))
	}
	postJSON(t, h, "/v1/audio/speech", `{"input":"y"}`)
	got := f.requests()
	if len(got[0].Clip) != 6*24000 || got[0].ClipText != "bonjour" {
		t.Errorf("first request: %d samples, text %q", len(got[0].Clip), got[0].ClipText)
	}
	if got[1].Clip != nil {
		t.Error("the clip outlived its request")
	}
}

func TestSpeechOneAtATime(t *testing.T) {
	f := newFakeVoice()
	f.block, f.started = make(chan struct{}), make(chan struct{})
	h := speechServer(t, f)
	done := make(chan int, 2)
	go func() { done <- postJSON(t, h, "/v1/audio/speech", `{"input":"a"}`).Code }()
	<-f.started
	go func() { done <- postJSON(t, h, "/v1/audio/speech", `{"input":"b"}`).Code }()
	time.Sleep(50 * time.Millisecond)
	if n := len(f.requests()); n != 1 {
		t.Fatalf("%d syntheses at once", n)
	}
	close(f.block)
	for i := 0; i < 2; i++ {
		if code := <-done; code != http.StatusOK {
			t.Errorf("code %d", code)
		}
	}
	if n := len(f.requests()); n != 2 {
		t.Errorf("%d syntheses, want 2", n)
	}
}

func TestSpeechClientGoneStopsTheEngine(t *testing.T) {
	f := newFakeVoice()
	f.block, f.started, f.stopped = make(chan struct{}), make(chan struct{}), make(chan error, 1)
	ts := httptest.NewServer(speechServer(t, f))
	defer ts.Close()
	ctx, cancel := context.WithCancel(context.Background())
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, ts.URL+"/v1/audio/speech", strings.NewReader(`{"input":"x","stream":true}`))
	go http.DefaultClient.Do(req)
	<-f.started
	cancel()
	select {
	case <-f.stopped:
	case <-time.After(2 * time.Second):
		t.Fatal("the engine kept speaking for nobody")
	}
}

func TestBusyWhileSpeaking(t *testing.T) {
	f := newFakeVoice()
	f.block, f.started, f.stopped = make(chan struct{}), make(chan struct{}), make(chan error, 1)
	ts := httptest.NewServer(speechServer(t, f))
	defer ts.Close()
	go http.Post(ts.URL+"/v1/audio/speech", "application/json", strings.NewReader(`{"input":"x"}`))
	<-f.started
	waitBusy(t, ts.URL, busyReply{Busy: true, Why: "speaking"})
	resp, err := http.Post(ts.URL+"/busy/cancel", "application/json", nil)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	select {
	case <-f.stopped:
	case <-time.After(2 * time.Second):
		t.Fatal("/busy/cancel did not end the synthesis")
	}
	waitBusy(t, ts.URL, busyReply{})
}

func TestVoicesRoute(t *testing.T) {
	h := speechServer(t, newFakeVoice())
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/audio/voices", nil))
	var got speech.Info
	if err := json.Unmarshal(rec.Body.Bytes(), &got); err != nil || got.Default != "estelle" || len(got.Voices) != 2 || !got.Clone || got.ClipSeconds != [2]int{5, 30} {
		t.Errorf("%d %s (%v)", rec.Code, rec.Body, err)
	}
}

func TestSpeedWithoutFFmpegIs503(t *testing.T) {
	t.Setenv("PATH", t.TempDir())
	rec := postJSON(t, speechServer(t, newFakeVoice()), "/v1/audio/speech", `{"input":"x","speed":1.5}`)
	if rec.Code != http.StatusServiceUnavailable || !strings.Contains(rec.Body.String(), "ffmpeg") {
		t.Errorf("%d %s", rec.Code, rec.Body)
	}
}

func TestSpeechAtTwiceTheSpeedStreamsHalfTheAudio(t *testing.T) {
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("no ffmpeg")
	}
	f := newFakeVoice()
	tone := make([]float32, 24000)
	for i := range tone {
		tone[i] = 0.3 * float32(math.Sin(2*math.Pi*300*float64(i)/24000))
	}
	f.frames = [][]float32{tone[:12000], tone[12000:]}
	rec := postJSON(t, speechServer(t, f), "/v1/audio/speech", `{"input":"x","stream":true,"response_format":"pcm","speed":2}`)
	if rec.Code != http.StatusOK {
		t.Fatalf("%d %s", rec.Code, rec.Body)
	}
	if n := rec.Body.Len(); n < 24000-2400 || n > 24000+2400 {
		t.Errorf("%d bytes, want about 24000 (half a second)", n)
	}
}
