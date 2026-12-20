package speech

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"os/exec"
	"strings"
	"testing"
	"time"
)

func TestAtempoChainIsEmptyAtNeutralFactor(t *testing.T) {
	if got := atempoChain(1.0); len(got) != 0 {
		t.Errorf("atempoChain(1.0) = %v, want none", got)
	}
}

func TestAtempoChainUsesASingleFilterWithinFFmpegRange(t *testing.T) {
	for f, want := range map[float64]string{1.5: "atempo=1.5", 0.8: "atempo=0.8", 2.0: "atempo=2", 0.5: "atempo=0.5"} {
		if got := strings.Join(atempoChain(f), ","); got != want {
			t.Errorf("atempoChain(%v) = %q, want %q", f, got, want)
		}
	}
}

func TestAtempoChainCascadesOutsideFFmpegRange(t *testing.T) {
	for f, want := range map[float64]string{3.0: "atempo=2,atempo=1.5", 6.0: "atempo=2,atempo=2,atempo=1.5", 0.25: "atempo=0.5,atempo=0.5"} {
		if got := strings.Join(atempoChain(f), ","); got != want {
			t.Errorf("atempoChain(%v) = %q, want %q", f, got, want)
		}
	}
}

func TestAtempoChainStaysWithinFFmpegBounds(t *testing.T) {
	for _, f := range []float64{0.25, 0.3, 0.7, 1.9, 2.1, 4.2, 6.0} {
		for _, filter := range atempoChain(f) {
			var v float64
			if _, err := fmt.Sscanf(filter, "atempo=%g", &v); err != nil {
				t.Fatalf("unreadable filter %q: %v", filter, err)
			}
			if v < 0.5 || v > 2.0 {
				t.Errorf("atempoChain(%v) gives %q, outside ffmpeg's [0.5, 2]", f, filter)
			}
		}
	}
}

func TestValidSpeedBounds(t *testing.T) {
	for v, want := range map[float64]bool{0.49: false, 0.5: true, 1: true, 3: true, 3.01: false} {
		if got := ValidSpeed(v); got != want {
			t.Errorf("ValidSpeed(%v) = %v, want %v", v, got, want)
		}
	}
}

func TestTempoNeutralIsPassThrough(t *testing.T) {
	var out bytes.Buffer
	w, err := Tempo(context.Background(), 1, 24000, &out)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := w.Write([]byte{1, 2, 3, 4}); err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(out.Bytes(), []byte{1, 2, 3, 4}) {
		t.Errorf("out = %v", out.Bytes())
	}
}

func needFFmpeg(t *testing.T) {
	t.Helper()
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("no ffmpeg")
	}
}

func sine(seconds float64) []byte {
	n := int(seconds * 24000)
	s := make([]float32, n)
	for i := range s {
		s[i] = 0.5 * float32(math.Sin(2*math.Pi*440*float64(i)/24000))
	}
	return PCM16(s)
}

func TestTempoDoublesSpeed(t *testing.T) {
	needFFmpeg(t)
	var out bytes.Buffer
	w, err := Tempo(context.Background(), 2, 24000, &out)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := w.Write(sine(2)); err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	// Two seconds at twice the speed: one second, 48000 bytes.
	if n := out.Len(); n < 48000-2400 || n > 48000+2400 {
		t.Errorf("%d bytes out, want about 48000", n)
	}
	_ = binary.LittleEndian
}

func TestTempoKilledOnCancel(t *testing.T) {
	needFFmpeg(t)
	ctx, cancel := context.WithCancel(context.Background())
	var out bytes.Buffer
	w, err := Tempo(ctx, 1.5, 24000, &out)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := w.Write(sine(0.5)); err != nil {
		t.Fatal(err)
	}
	cancel()
	done := make(chan struct{})
	go func() { w.Close(); close(done) }()
	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatal("Close did not return within a second of the cancel")
	}
}

func TestTempoWithoutFFmpeg(t *testing.T) {
	t.Setenv("PATH", t.TempDir())
	if _, err := Tempo(context.Background(), 1.5, 24000, &bytes.Buffer{}); err != ErrNoFFmpeg {
		t.Errorf("err = %v, want ErrNoFFmpeg", err)
	}
}
