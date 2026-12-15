package qwen3tts

import (
	"context"
	"os"
	"testing"
	"time"
)

func TestTimingDecoder(t *testing.T) {
	if os.Getenv("GOLEM_VULKAN") == "" {
		t.Skip()
	}
	loadFixtures(t)
	d := decoder(t)
	if err := d.UseVulkan(); err != nil {
		t.Fatal(err)
	}
	frames := framesOf(intsOf(t, "ref_code"))
	s := d.NewStream()
	push(t, s, frames[:24])
	var front, back time.Duration
	for i := 24; i < 104; i++ {
		t0 := time.Now()
		x, steps := s.front(frames[i : i+1])
		t1 := time.Now()
		if _, err := s.cardBack(x, steps); err != nil {
			t.Fatal(err)
		}
		front += t1.Sub(t0)
		back += time.Since(t1)
	}
	t.Logf("front %.1f ms, card %.1f ms a frame", float64(front.Microseconds())/80000, float64(back.Microseconds())/80000)
}

func TestTimingSpeak(t *testing.T) {
	if os.Getenv("GOLEM_VULKAN") == "" {
		t.Skip()
	}
	f := loadFixtures(t)
	m, err := Open(Options{Dir: os.Getenv("GOLEM_QWEN3TTS"), Vulkan: true, MaxFrames: 200})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	v := fixtureVoice(t, f)
	s := DefaultSettings()
	s.MaxFrames = 60
	for round := 0; round < 2; round++ {
		start := time.Now()
		var first time.Duration
		n := 0
		frames, _, err := m.Speak(context.Background(), "Bonjour. Je suis Nova, et je surveille vos constantes vitales depuis le début du test.", v, s, func(x []float32) error {
			if first == 0 {
				first = time.Since(start)
			}
			n += len(x)
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
		el := time.Since(start)
		t.Logf("round %d: %d frames in %v, first after %v, %.1f ms a frame after", round, frames, el, first,
			float64((el-first).Microseconds())/1000/float64(max(frames-1, 1)))
	}
}

// An utterance cancelled mid-way returns at once, without decoding what was
// still queued.
func TestSpeakCancel(t *testing.T) {
	if os.Getenv("GOLEM_VULKAN") == "" {
		t.Skip()
	}
	f := loadFixtures(t)
	m, err := Open(Options{Dir: os.Getenv("GOLEM_QWEN3TTS"), Vulkan: true, MaxFrames: 200})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	ctx, cancel := context.WithCancel(context.Background())
	n := 0
	start := time.Now()
	_, _, err = m.Speak(ctx, "Bonjour. Je suis Nova, et je surveille vos constantes vitales depuis le début du test.", fixtureVoice(t, f), DefaultSettings(), func(x []float32) error {
		if n++; n == 5 {
			cancel()
		}
		return nil
	})
	if err == nil {
		t.Fatal("no error after a cancellation")
	}
	if n > 6 || time.Since(start) > 2*time.Second {
		t.Errorf("%d calls of out, %v", n, time.Since(start))
	}
}
