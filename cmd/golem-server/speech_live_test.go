package main

import (
	"bufio"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/ThiraSoft/golem/cmd/golem-server/speech"
	"github.com/ThiraSoft/golem/sample"
	"github.com/ThiraSoft/golem/stt"
)

// The speech tests with weights, one a checkpoint, under GOLEM_FULL_TEST.
// Each skips when its directory is not on the machine: an environment
// variable names it, or it is looked for where the studio downloads it.

// speechTranscript is what testdata/audio/speech.wav says, as Kyutai STT
// heard it (golem-server -stt, 2026-12-20): Qwen3-TTS clones from a clip and
// its words.
const speechTranscript = "The New York Times from July 21st, 1969. This isn't just newsprint and ink. This is the moment when humanity's oldest dream became front page reality. Men walk on moon, declares the bold headline across America's newspaper of record. For over a century, the New York Times has documented our nation's most pivotal moments, but rarely has any story matched the cosmic significance of"

func liveDir(t *testing.T, env, rel string) string {
	t.Helper()
	if os.Getenv("GOLEM_FULL_TEST") == "" {
		t.Skip("GOLEM_FULL_TEST unset")
	}
	dir := os.Getenv(env)
	if dir == "" {
		root := os.Getenv("GOLEM_MODELS")
		if root == "" {
			home, _ := os.UserHomeDir()
			root = filepath.Join(home, "models", "studio")
		}
		dir = filepath.Join(root, rel)
	}
	if _, err := os.Stat(dir); err != nil {
		t.Skipf("%s: %v (set %s)", dir, err, env)
	}
	return dir
}

func repoFile(t *testing.T, rel string) []byte {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("..", "..", rel))
	if err != nil {
		t.Skipf("%s: %v (testdata is not in git)", rel, err)
	}
	return b
}

// speakLive asks a real engine for a sentence and checks a WAV of speech.
func speakLive(t *testing.T, e speech.Engine, body map[string]any) {
	t.Helper()
	s := NewServer(nil, nil, "x", nil, sample.Params{})
	s.SetTTS(e)
	b, _ := json.Marshal(body)
	start := time.Now()
	rec := postJSON(t, s.Handler(), "/v1/audio/speech", string(b))
	if rec.Code != http.StatusOK {
		t.Fatalf("%d %s", rec.Code, rec.Body)
	}
	wav := rec.Body.Bytes()
	pcm := wav[44:]
	secs := float64(len(pcm)/2) / speech.SampleRate
	var sum float64
	for i := 0; i+1 < len(pcm); i += 2 {
		v := float64(int16(binary.LittleEndian.Uint16(pcm[i:]))) / 32768
		sum += v * v
	}
	rms := math.Sqrt(sum / float64(len(pcm)/2))
	t.Logf("%.2f s of audio in %v, rms %.3f, voice %s", secs, time.Since(start).Round(time.Millisecond), rms, rec.Header().Get("X-Voice-Used"))
	if secs < 1 || secs > 8 || rms < 0.01 {
		t.Errorf("%.2f s, rms %.3f: not a spoken sentence", secs, rms)
	}
	if out := os.Getenv("GOLEM_SPEECH_OUT"); out != "" {
		os.WriteFile(filepath.Join(out, strings.ReplaceAll(t.Name(), "/", "_")+".wav"), wav, 0o644)
	}
}

// Every Pocket TTS entry of the catalogue, with a voice it ships and, for
// the gated builds, a clone.
var pocketLive = []struct {
	name, env, rel, text string
	clone                bool
}{
	{"fr", "GOLEM_TTS_POCKET", "hf/kyutai/pocket-tts-fr", "Bonjour, ceci est un essai.", false},
	{"fr-clone", "GOLEM_TTS_POCKET_CLONE", "hf/kyutai/pocket-tts-fr-clone", "Bonjour, ceci est un essai.", true},
	{"en", "GOLEM_TTS_POCKET_EN", "hf/kyutai/pocket-tts-en", "Hello, this is a test.", false},
	{"en-clone", "GOLEM_TTS_POCKET_EN_CLONE", "hf/kyutai/pocket-tts-en-clone", "Hello, this is a test.", true},
	{"es", "GOLEM_TTS_POCKET_ES", "hf/kyutai/pocket-tts-es", "Hola, esto es una prueba.", false},
	{"es-clone", "GOLEM_TTS_POCKET_ES_CLONE", "hf/kyutai/pocket-tts-es-clone", "Hola, esto es una prueba.", true},
}

func TestLiveSpeechPocket(t *testing.T) {
	for _, c := range pocketLive {
		t.Run(c.name, func(t *testing.T) {
			dir := liveDir(t, c.env, c.rel)
			e, err := speech.Open(dir, speech.Options{})
			if err != nil {
				t.Fatal(err)
			}
			defer e.Close()
			if e.Info().Clone != c.clone {
				t.Fatalf("clone = %v, want %v", e.Info().Clone, c.clone)
			}
			body := map[string]any{"input": c.text, "voice": "estelle"}
			if c.clone {
				body["voice"] = base64.StdEncoding.EncodeToString(repoFile(t, "testdata/audio/speech.wav"))
			}
			speakLive(t, e, body)
		})
	}
}

// Qwen3-TTS runs on the card.
func TestLiveSpeechQwen(t *testing.T) {
	dir := liveDir(t, "GOLEM_TTS_QWEN", "hf/Qwen/Qwen3-TTS-12Hz-1.7B-Base")
	e, err := speech.Open(dir, speech.Options{Vulkan: true})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	clip := base64.StdEncoding.EncodeToString(repoFile(t, "testdata/audio/speech.wav"))
	speakLive(t, e, map[string]any{"input": "Hello, this is a test of the voice.", "voice": clip,
		"voice_text": speechTranscript, "lang_code": "en"})
}

// The live route on the real model, fed at real speed.
func TestLiveTranscriptionStreamFull(t *testing.T) {
	dir := liveDir(t, "GOLEM_STT", "hf/kyutai/stt-1b-en_fr")
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("no ffmpeg")
	}
	opts, err := stt.Locate(dir)
	if err != nil {
		t.Fatal(err)
	}
	m, err := stt.Open(opts)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	s := NewServer(nil, nil, "x", nil, sample.Params{})
	s.SetSTT(m)
	srv := httptest.NewServer(logging(io.Discard, s.Handler()))
	defer srv.Close()
	repoFile(t, "testdata/stt/clip.wav")
	pcm, err := exec.Command("ffmpeg", "-loglevel", "error", "-i", filepath.Join("..", "..", "testdata", "stt", "clip.wav"),
		"-f", "s16le", "-ar", "24000", "-ac", "1", "-").Output()
	if err != nil {
		t.Fatal(err)
	}
	pr, pw := io.Pipe()
	go func() {
		// 200 ms pieces, as the page sends them.
		for i := 0; i < len(pcm); i += 9600 {
			pw.Write(pcm[i:min(i+9600, len(pcm))])
			time.Sleep(200 * time.Millisecond)
		}
		pw.Close()
	}()
	req, _ := http.NewRequestWithContext(context.Background(), http.MethodPost, srv.URL+liveRoute, pr)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	sc := bufio.NewScanner(resp.Body)
	var last map[string]string
	segments := 0
	for sc.Scan() {
		json.Unmarshal(sc.Bytes(), &last)
		if last["text"] != "" {
			segments++
		}
	}
	if !strings.Contains(strings.ToLower(last["final"]), "bienvenue") || segments < 3 {
		t.Fatalf("%d segments, last line %v", segments, last)
	}
}
