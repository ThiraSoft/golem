package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"github.com/ThiraSoft/golem/audio/decode"
	"github.com/ThiraSoft/golem/audio/resample"
	"github.com/ThiraSoft/golem/stt"
)

// Voxtral behind the three ways of asking: a file, a file streamed, and live
// at the route's 24 kHz.
func TestVoxtralAnswersEveryRoute(t *testing.T) {
	path := os.Getenv("VOXTRAL_GGUF")
	if path == "" {
		t.Skip("VOXTRAL_GGUF not set")
	}
	s := newTestServer(t, nil)
	name, _, closeSTT := openSTT(s, path, os.Getenv("VOXTRAL_VULKAN") != "", 1)
	defer closeSTT()
	if name == "" || strings.HasSuffix(name, ".gguf") {
		t.Errorf("name %q", name)
	}
	h := s.Handler()
	ask := func(stream string) string {
		body, kind := multipartClip(t, "clip.wav", map[string]string{"stream": stream})
		req := httptest.NewRequest("POST", "/v1/audio/transcriptions", body)
		req.Header.Set("Content-Type", kind)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != 200 {
			t.Fatalf("%d %s", rec.Code, rec.Body)
		}
		return rec.Body.String()
	}
	whole := ask("")
	text, _ := strings.CutPrefix(strings.TrimSpace(whole), `{"text":"`)
	text, _ = strings.CutSuffix(text, `"}`)
	if len(strings.Fields(text)) < 3 {
		t.Fatalf("a file gives %s", whole)
	}
	if got := ask("true"); !strings.Contains(got, `"text":"`+text+`"`) || !strings.Contains(got, "delta") {
		t.Errorf("streamed %s\nwhole %s", got, whole)
	}

	raw, err := os.ReadFile("../../testdata/stt/clip.wav")
	if err != nil {
		t.Fatal(err)
	}
	samples, rate, channels, err := decode.Decode(bytes.NewReader(raw))
	if err != nil {
		t.Fatal(err)
	}
	var pcm bytes.Buffer
	for _, v := range resample.To(resample.Mono(samples, channels), rate, stt.SampleRate) {
		binary.Write(&pcm, binary.LittleEndian, int16(max(-1, min(1, v))*32767))
	}
	pieces := 0
	live, err := s.live.TranscribeStream(context.Background(), &pcm, func(string) { pieces++ })
	if err != nil || pieces < 2 || len(strings.Fields(live)) < 3 {
		t.Errorf("live %q in %d pieces, %v", live, pieces, err)
	}
	t.Logf("whole %s\nlive %q", whole, live)
}
