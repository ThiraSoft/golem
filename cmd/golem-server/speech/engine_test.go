package speech

import (
	"bytes"
	"encoding/base64"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/ThiraSoft/golem/audio/wav"
)

// touch makes empty files under dir.
func touch(t *testing.T, dir string, files ...string) {
	t.Helper()
	for _, f := range files {
		p := filepath.Join(dir, f)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, nil, 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

func TestDetect(t *testing.T) {
	qwen := t.TempDir()
	touch(t, qwen, "config.json", "model.safetensors", "speech_tokenizer/model.safetensors")
	pocket := t.TempDir()
	touch(t, pocket, "languages/french_24l/model.safetensors", "languages/french_24l/tokenizer.model")
	for dir, want := range map[string]string{qwen: "qwen", pocket: "pocket"} {
		got, err := Detect(dir)
		if err != nil || got != want {
			t.Errorf("Detect(%s) = %q, %v; want %q", dir, got, err, want)
		}
	}
	_, err := Detect(t.TempDir())
	if err == nil || !strings.Contains(err.Error(), "speech_tokenizer") || !strings.Contains(err.Error(), "languages/") {
		t.Errorf("empty directory: err = %v, want one naming both layouts", err)
	}
}

func TestPocketLanguage(t *testing.T) {
	one := t.TempDir()
	touch(t, one, "languages/english_2026-04/model.safetensors", "languages/english_2026-04/tokenizer.model")
	two := t.TempDir()
	touch(t, two, "languages/english_2026-04/model.safetensors", "languages/english_2026-04/tokenizer.model",
		"languages/french_24l/model.safetensors", "languages/french_24l/tokenizer.model")
	alien := t.TempDir()
	touch(t, alien, "languages/klingon/model.safetensors", "languages/klingon/tokenizer.model")

	for _, c := range []struct {
		dir, want, got string
		fails          bool
	}{
		{dir: one, want: "", got: "english_2026-04"},
		{dir: two, want: "", got: "french_24l"},
		{dir: two, want: "english_2026-04", got: "english_2026-04"},
		{dir: one, want: "french_24l", fails: true},
		{dir: alien, want: "", fails: true},
	} {
		l, err := pocketLanguage(c.dir, c.want)
		if c.fails {
			if err == nil {
				t.Errorf("pocketLanguage(%q) = %q, want an error", c.want, l.Name)
			}
			continue
		}
		if err != nil || l.Name != c.got {
			t.Errorf("pocketLanguage(%q) = %q, %v; want %q", c.want, l.Name, err, c.got)
		}
	}
}

func TestPocketVoicesFromEmbeddings(t *testing.T) {
	dir := t.TempDir()
	touch(t, dir, "languages/french_24l/embeddings/marius.safetensors",
		"languages/french_24l/embeddings/estelle.safetensors",
		"languages/french_24l/embeddings/notes.txt")
	got := pocketVoices(dir, "french_24l")
	if strings.Join(got, ",") != "estelle,marius" {
		t.Errorf("voices = %v", got)
	}
}

func TestQwenLanguage(t *testing.T) {
	have := []string{"english", "french", "spanish"}
	for in, want := range map[string]string{"fr": "french", "english": "english", "ES": "spanish", "": "french"} {
		got, err := qwenLanguage(in, "french", have)
		if err != nil || got != want {
			t.Errorf("qwenLanguage(%q) = %q, %v; want %q", in, got, err, want)
		}
	}
	_, err := qwenLanguage("xx", "french", have)
	if !errors.Is(err, ErrBadRequest) || !strings.Contains(err.Error(), "spanish") {
		t.Errorf("unknown language: err = %v", err)
	}
}

func wavOf(t *testing.T, samples []float32, rate int) []byte {
	t.Helper()
	var b bytes.Buffer
	if err := wav.Write(&b, samples, rate); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

func TestDecodeClipResamplesTo24k(t *testing.T) {
	clip := base64.StdEncoding.EncodeToString(wavOf(t, make([]float32, 6*16000), 16000))
	got, err := DecodeClip(clip, 30)
	if err != nil {
		t.Fatal(err)
	}
	if n := len(got); n < 6*24000-2 || n > 6*24000+2 {
		t.Errorf("%d samples, want 144000", n)
	}
}

func TestDecodeClipAcceptsADataURL(t *testing.T) {
	clip := "data:audio/wav;base64," + base64.StdEncoding.EncodeToString(wavOf(t, make([]float32, 24000), 24000))
	if got, err := DecodeClip(clip, 30); err != nil || len(got) != 24000 {
		t.Errorf("%d samples, %v", len(got), err)
	}
}

func TestDecodeClipDownmixesStereo(t *testing.T) {
	// A stereo WAV written by hand: left 0.5, right -0.5, so the mix is 0.
	frames := 2400
	pcm := make([]byte, 0, frames*4)
	for i := 0; i < frames; i++ {
		pcm = append(pcm, PCM16([]float32{0.5, -0.5})...)
	}
	h := WrapWAV(pcm, 24000)
	h[22] = 2                                           // channels
	h[28], h[29], h[30], h[31] = 0x00, 0x77, 0x01, 0x00 // 96000 bytes a second
	h[32] = 4                                           // block align
	got, err := DecodeClip(base64.StdEncoding.EncodeToString(h), 30)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != frames {
		t.Fatalf("%d samples, want %d", len(got), frames)
	}
	for _, s := range got {
		if s > 0.01 || s < -0.01 {
			t.Fatalf("sample %v, want the mean of both channels", s)
		}
	}
}

func TestDecodeClipRefusesGarbage(t *testing.T) {
	for name, clip := range map[string]string{
		"not base64": "%%%not base64%%%",
		"not a WAV":  base64.StdEncoding.EncodeToString([]byte(strings.Repeat("garbage ", 50))),
		"truncated":  base64.StdEncoding.EncodeToString(wavOf(t, make([]float32, 100), 24000)[:20]),
		"empty":      "",
	} {
		_, err := DecodeClip(clip, 30)
		if !errors.Is(err, ErrBadRequest) {
			t.Errorf("%s: err = %v, want ErrBadRequest", name, err)
		}
	}
}

func TestCheckClipBounds(t *testing.T) {
	b := [2]int{5, 30}
	for secs, ok := range map[float64]bool{4.9: false, 5: true, 30: true, 30.1: false} {
		err := checkClip(make([]float32, int(secs*24000)), b)
		if ok != (err == nil) {
			t.Errorf("%v s: err = %v", secs, err)
		}
		if err != nil && (!errors.Is(err, ErrBadRequest) || !strings.Contains(err.Error(), "5") || !strings.Contains(err.Error(), "30")) {
			t.Errorf("%v s: err = %v, want ErrBadRequest naming 5 and 30", secs, err)
		}
	}
}

func TestIsClip(t *testing.T) {
	for v, want := range map[string]bool{"estelle": false, "": false, "data:audio/wav;base64,AAAA": true, strings.Repeat("A", 257): true} {
		if got := IsClip(v); got != want {
			t.Errorf("IsClip(%.20q) = %v", v, got)
		}
	}
}

// A clip's header says its rate and its length; neither is believed before
// it is checked. A rate of 1 Hz once made a 2 KB request resample into 24
// million samples, for 25 s of processor.
func TestDecodeClipRefusesAbsurdRates(t *testing.T) {
	for _, rate := range []int{1, 1000, 1_000_000} {
		clip := base64.StdEncoding.EncodeToString(wavOf(t, make([]float32, 1000), rate))
		start := time.Now()
		_, err := DecodeClip(clip, 30)
		if !errors.Is(err, ErrBadRequest) || !strings.Contains(err.Error(), "Hz") {
			t.Errorf("rate %d: err = %v", rate, err)
		}
		if d := time.Since(start); d > 100*time.Millisecond {
			t.Errorf("rate %d: %v to refuse", rate, d)
		}
	}
}

func TestDecodeClipRefusesTooLongBeforeResampling(t *testing.T) {
	clip := base64.StdEncoding.EncodeToString(wavOf(t, make([]float32, 40*16000), 16000))
	_, err := DecodeClip(clip, 30)
	if !errors.Is(err, ErrBadRequest) || !strings.Contains(err.Error(), "30") {
		t.Errorf("err = %v", err)
	}
}
