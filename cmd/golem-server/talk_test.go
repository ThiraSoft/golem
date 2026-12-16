package main

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"image"
	"math"
	"net/http"
	"net/http/httptest"
	"os/exec"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ThiraSoft/golem/wan"
)

// testWAV is a 16-bit PCM WAV of a sine, channels interleaved.
func testWAV(rate, channels int, seconds float64) []byte {
	n := int(float64(rate) * seconds)
	var data bytes.Buffer
	for i := 0; i < n; i++ {
		v := int16(8000 * math.Sin(2*math.Pi*440*float64(i)/float64(rate)))
		for c := 0; c < channels; c++ {
			binary.Write(&data, binary.LittleEndian, v)
		}
	}
	var b bytes.Buffer
	b.WriteString("RIFF")
	binary.Write(&b, binary.LittleEndian, uint32(36+data.Len()))
	b.WriteString("WAVEfmt ")
	binary.Write(&b, binary.LittleEndian, uint32(16))
	binary.Write(&b, binary.LittleEndian, uint16(1))
	binary.Write(&b, binary.LittleEndian, uint16(channels))
	binary.Write(&b, binary.LittleEndian, uint32(rate))
	binary.Write(&b, binary.LittleEndian, uint32(rate*channels*2))
	binary.Write(&b, binary.LittleEndian, uint16(channels*2))
	binary.Write(&b, binary.LittleEndian, uint16(16))
	b.WriteString("data")
	binary.Write(&b, binary.LittleEndian, uint32(data.Len()))
	b.Write(data.Bytes())
	return b.Bytes()
}

func TestTalkRequestResamplesTheVoice(t *testing.T) {
	voice, err := decodeVoice(testWAV(24000, 2, 1.5))
	if err != nil {
		t.Fatal(err)
	}
	if len(voice) != 24000 {
		t.Fatalf("%d samples, want 24000 (1.5 s at 16 kHz)", len(voice))
	}
	// The tone is still there: a 440 Hz sine at 16 kHz crosses zero about
	// 880 times a second.
	cross := 0
	for i := 1; i < len(voice); i++ {
		if (voice[i-1] < 0) != (voice[i] < 0) {
			cross++
		}
	}
	if want := 1320; cross < want-20 || cross > want+20 {
		t.Fatalf("%d zero crossings, want about %d", cross, want)
	}
	if _, err := decodeVoice([]byte("not a wav")); err == nil {
		t.Fatal("garbage went through")
	}
}

func talkBody(t *testing.T, audio []byte, extra string) string {
	t.Helper()
	return fmt.Sprintf(`{"image":%q,"audio":%q,"prompt":"she speaks"%s}`, pngBase64(t), base64.StdEncoding.EncodeToString(audio), extra)
}

func TestTalkStreamsFramesToTheEncoder(t *testing.T) {
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("no ffmpeg")
	}
	const frames, window = 1125, 81
	var made, freed atomic.Int64
	var peak int64
	var got int
	fake := func(r wan.TalkRequest, frame func(*image.NRGBA) error, progress func(string, int, int)) error {
		if r.Attention != "fp16" {
			t.Errorf("attention = %q, want fp16", r.Attention)
		}
		got = len(r.Voice)
		progress("audio", 0, 1)
		for i := 0; i < frames; i++ {
			f := image.NewNRGBA(image.Rect(0, 0, 64, 64))
			made.Add(1)
			runtime.SetFinalizer(f, func(*image.NRGBA) { freed.Add(1) })
			if err := frame(f); err != nil {
				return err
			}
			if i%50 == 49 {
				runtime.GC()
				time.Sleep(5 * time.Millisecond)
				peak = max(peak, made.Load()-freed.Load())
			}
		}
		return nil
	}
	s := &Server{talker: &talkMaker{talk: fake}}
	rec := httptest.NewRecorder()
	req := httptest.NewRequest("POST", "/v1/videos/talk", strings.NewReader(talkBody(t, testWAV(22050, 1, 45), `,"size":"64x64","attention":"fp16"`)))
	s.talks(rec, req)
	if rec.Code != 200 {
		t.Fatalf("%d: %s", rec.Code, rec.Body)
	}
	if got != 45*16000 {
		t.Fatalf("Talk got %d samples of voice", got)
	}
	if peak > window {
		t.Fatalf("%d frames alive at once, a window is %d", peak, window)
	}
	var ans struct {
		MP4    string `json:"b64_mp4"`
		Frames int    `json:"frames"`
		FPS    int    `json:"fps"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &ans); err != nil {
		t.Fatal(err)
	}
	mp4, err := base64.StdEncoding.DecodeString(ans.MP4)
	if err != nil || len(mp4) < 8 || string(mp4[4:8]) != "ftyp" {
		t.Fatalf("not an MP4 (%v)", err)
	}
	if ans.Frames != frames || ans.FPS != 25 {
		t.Fatalf("frames %d at %d i/s", ans.Frames, ans.FPS)
	}
	if _, err := exec.LookPath("ffprobe"); err == nil {
		cmd := exec.Command("ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", "-")
		cmd.Stdin = bytes.NewReader(mp4)
		out, _ := cmd.Output()
		if !strings.Contains(string(out), "audio") || !strings.Contains(string(out), "video") {
			t.Fatalf("streams %q, want video and audio", out)
		}
	}
}

func TestTalkRefusals(t *testing.T) {
	called := false
	s := &Server{talker: &talkMaker{talk: func(wan.TalkRequest, func(*image.NRGBA) error, func(string, int, int)) error {
		called = true
		return &wan.RequestError{Err: fmt.Errorf("wan: 4096 × 4096 is past 1280 × 720")}
	}}}
	for name, body := range map[string]string{
		"short voice": talkBody(t, testWAV(16000, 1, 0.05), ""),
		"no image":    `{"audio":"AAAA"}`,
		"bad size":    talkBody(t, testWAV(16000, 1, 1), `,"size":"big"`),
		"too large":   talkBody(t, testWAV(16000, 1, 1), `,"size":"4096x4096"`),
	} {
		for _, stream := range []string{"", `,"stream":true`} {
			rec := httptest.NewRecorder()
			s.talks(rec, httptest.NewRequest("POST", "/v1/videos/talk", strings.NewReader(strings.TrimSuffix(body, "}")+stream+"}")))
			if rec.Code != http.StatusBadRequest {
				t.Errorf("%s%s: %d, want 400: %s", name, stream, rec.Code, rec.Body)
			}
		}
	}
	if !called {
		t.Error("Talk's own check of the size was never reached")
	}
}

func TestTalkServerFailuresAre500(t *testing.T) {
	post := func(s *Server, stream string) *httptest.ResponseRecorder {
		rec := httptest.NewRecorder()
		body := strings.TrimSuffix(talkBody(t, testWAV(16000, 1, 1), ""), "}") + stream + "}"
		s.talks(rec, httptest.NewRequest("POST", "/v1/videos/talk", strings.NewReader(body)))
		return rec
	}
	// A failure in the middle of the render.
	mid := &Server{talker: &talkMaker{talk: func(r wan.TalkRequest, frame func(*image.NRGBA) error, progress func(string, int, int)) error {
		progress("window", 0, 1)
		if err := frame(image.NewNRGBA(image.Rect(0, 0, 64, 64))); err != nil {
			return err
		}
		return fmt.Errorf("the card is gone")
	}}}
	if rec := post(mid, ""); rec.Code != http.StatusInternalServerError {
		t.Errorf("mid-render failure: %d, want 500", rec.Code)
	}
	// A failure of the server's own, before Talk ever reports.
	good := t.TempDir()
	t.Setenv("TMPDIR", "/nonexistent/dir")
	called := false
	pre := &Server{talker: &talkMaker{talk: func(wan.TalkRequest, func(*image.NRGBA) error, func(string, int, int)) error {
		called = true
		return nil
	}}}
	for _, stream := range []string{"", `,"stream":true`} {
		if rec := post(pre, stream); rec.Code != http.StatusInternalServerError {
			t.Errorf("setup failure%s: %d, want 500", stream, rec.Code)
		}
	}
	// A failure of Talk before its first progress that is not the request's.
	t.Setenv("TMPDIR", good)
	files := &Server{talker: &talkMaker{talk: func(wan.TalkRequest, func(*image.NRGBA) error, func(string, int, int)) error {
		return fmt.Errorf("wan: bad LoRA file")
	}}}
	if rec := post(files, ""); rec.Code != http.StatusInternalServerError {
		t.Errorf("file failure: %d, want 500", rec.Code)
	}
	_ = called
}

func TestTalkStopsWhenTheClientGoes(t *testing.T) {
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("no ffmpeg")
	}
	ctx, cancel := context.WithCancel(context.Background())
	sent := 0
	s := &Server{talker: &talkMaker{talk: func(r wan.TalkRequest, frame func(*image.NRGBA) error, progress func(string, int, int)) error {
		progress("window", 0, 1)
		for i := 0; i < 100; i++ {
			if i == 5 {
				cancel()
			}
			if err := frame(image.NewNRGBA(image.Rect(0, 0, 64, 64))); err != nil {
				return err
			}
			sent++
		}
		return nil
	}}}
	req := httptest.NewRequest("POST", "/v1/videos/talk", strings.NewReader(talkBody(t, testWAV(16000, 1, 1), ""))).WithContext(ctx)
	rec := httptest.NewRecorder()
	s.talks(rec, req)
	if sent != 5 || rec.Code != http.StatusInternalServerError {
		t.Fatalf("%d frames sent, status %d", sent, rec.Code)
	}
}

func TestTalkOptions(t *testing.T) {
	s := &Server{talker: &talkMaker{}}
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, httptest.NewRequest("GET", "/v1/videos/talk", nil))
	var opts struct{ Defaults talkRequest }
	if err := json.Unmarshal(rec.Body.Bytes(), &opts); err != nil || rec.Code != 200 {
		t.Fatal(rec.Code, err)
	}
	r := opts.Defaults
	if r.Window != 81 || r.Motion != 9 || r.Steps != 4 || r.Shift != 11 || r.Attention != "auto" {
		t.Fatal(r)
	}
	r.Image = pngBase64(t)
	r.Audio = base64.StdEncoding.EncodeToString(testWAV(16000, 1, 1))
	r.Window, r.Motion, r.Shift = 49, 5, 7
	tr, _, err := r.talkRequest()
	if err != nil || tr.Window != 49 || tr.Motion != 5 || tr.Shift != 7 {
		t.Fatal(err, tr.Window, tr.Motion, tr.Shift)
	}
}
