package voxtral

import (
	"context"
	"math"
	"math/rand"
	"os"
	"strings"
	"testing"

	"github.com/ThiraSoft/golem/audio/mel"
)

func TestWholeRunes(t *testing.T) {
	for _, c := range []struct {
		text string
		cut  int
	}{{"", 0}, {"été", 5}, {"ét\xc3", 3}, {"a\xe2\x82", 1}, {"a\xe2\x82\xac", 4}, {"\xf0\x9f\x98", 0}, {"\x80\x80\x80\x80", 4}} {
		if got := wholeRunes([]byte(c.text)); got != c.cut {
			t.Errorf("%q is whole up to %d, not %d", c.text, c.cut, got)
		}
	}
}

// The spectrogram of a sound is the same however it is cut.
func TestSpectrogramCuts(t *testing.T) {
	const mels = 16
	w := &weights{filters: mel.Filterbank(mels, window, SampleRate, true), window: mel.HannPeriodic(window, window)}
	r := rand.New(rand.NewSource(1))
	sound := make([]float32, 8000)
	for i := range sound {
		sound[i] = float32(math.Sin(float64(i)*0.2)) + r.Float32()*0.1
	}
	run := func(piece int) [][]float32 {
		s := newSpectrogram(w, mels)
		out := make([][]float32, mels)
		for at := 0; at < len(sound); at += piece {
			s.push(sound[at:min(at+piece, len(sound))])
			if n := s.ready(); n > 0 {
				x := s.take(n)
				for m := range out {
					out[m] = append(out[m], x[m*n:(m+1)*n]...)
				}
			}
		}
		return out
	}
	want := run(len(sound))
	if len(want[0]) != (len(sound)+window/2-window)/hop+1 {
		t.Fatalf("%d frames", len(want[0]))
	}
	for _, piece := range []int{1, 160, 977} {
		got := run(piece)
		for m := range want {
			for i := range want[m] {
				if got[m][i] != want[m][i] {
					t.Fatalf("in pieces of %d, frame %d of mel %d is %g and not %g", piece, i, m, got[m][i], want[m][i])
				}
			}
		}
	}
}

// A clip, whole and in pieces, says the same thing; a transcription given up
// leaves the model free for the next.
func TestTranscribe(t *testing.T) {
	m, err := Open(Options{Weights: modelPath(t)})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if os.Getenv("VOXTRAL_VULKAN") != "" {
		if err := m.UseVulkan(); err != nil {
			t.Fatal(err)
		}
	}
	sound := clip(t)
	sound = sound[:min(len(sound), 4*SampleRate)]

	ctx, cancel := context.WithCancel(context.Background())
	l, err := m.Stream(ctx)
	if err != nil {
		t.Fatal(err)
	}
	l.Write(sound)
	cancel()
	if err := l.Close(); err != context.Canceled {
		t.Errorf("a transcription given up ends with %v", err)
	}

	var whole strings.Builder
	if err := m.TranscribeSamples(context.Background(), sound, func(s Segment) { whole.WriteString(s.Text) }); err != nil {
		t.Fatal(err)
	}
	t.Logf("%q", whole.String())
	if whole.Len() == 0 {
		t.Error("nothing was heard")
	}
	if l, err = m.Stream(context.Background()); err != nil {
		t.Fatal(err)
	}
	for at := 0; at < len(sound); at += 1111 {
		l.Write(sound[at:min(at+1111, len(sound))])
	}
	l.End()
	var pieces strings.Builder
	for s := range l.Text() {
		pieces.WriteString(s.Text)
	}
	if at := l.Steps(); at < len(sound)/StepSamples {
		t.Errorf("at the end it is at step %d of %d", at, len(sound)/StepSamples)
	}
	if pieces.String() != whole.String() {
		t.Errorf("in pieces it says %q, and whole %q", pieces.String(), whole.String())
	}
}
