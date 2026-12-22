package voxtral

// The engine against transcribe.cpp's, layer by layer, over one clip. The
// recordings are too large to ship and the model is not golem's to ship, so
// both are named by the environment: VOXTRAL_GGUF is the Q4_K_M file and
// VOXTRAL_DUMP a directory transcribe-cli filled with TRANSCRIBE_DUMP_DIR,
// where clip.wav is the sound it was given.

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/ThiraSoft/golem/audio/decode"
	"github.com/ThiraSoft/golem/qwen"
)

// offlineDelay is the delay transcribe-cli runs a whole file at.
const offlineDelay = 30

func modelPath(t testing.TB) string {
	path := os.Getenv("VOXTRAL_GGUF")
	if path == "" {
		t.Skip("VOXTRAL_GGUF is not set")
	}
	return path
}

func recorded(t *testing.T, name string) []float32 {
	dir := os.Getenv("VOXTRAL_DUMP")
	if dir == "" {
		t.Skip("VOXTRAL_DUMP is not set")
	}
	raw, err := os.ReadFile(filepath.Join(dir, name+".f32"))
	if err != nil {
		t.Fatal(err)
	}
	out := make([]float32, len(raw)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
	}
	return out
}

// distance is the norm of the difference over the norm of what was wanted.
func distance(got, want []float32) float64 {
	var d, w float64
	for i := range want {
		e := float64(got[i]) - float64(want[i])
		d += e * e
		w += float64(want[i]) * float64(want[i])
	}
	return math.Sqrt(d / w)
}

func flat(rows [][]float32) []float32 {
	var out []float32
	for _, r := range rows {
		out = append(out, r...)
	}
	return out
}

func check(t *testing.T, name string, got, want []float32, limit float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d values, the reference has %d", name, len(got), len(want))
	}
	d := distance(got, want)
	t.Logf("%-20s %.2e", name, d)
	if d > limit || math.IsNaN(d) {
		t.Errorf("%s is %.2e away from the reference, past %.0e", name, d, limit)
	}
}

func clip(t testing.TB) []float32 {
	f, err := os.Open(filepath.Join(os.Getenv("VOXTRAL_DUMP"), "clip.wav"))
	if err != nil {
		t.Skip(err)
	}
	defer f.Close()
	samples, rate, _, err := decode.Decode(f)
	if err != nil || rate != SampleRate {
		t.Fatalf("clip.wav: %v at %d Hz", err, rate)
	}
	return samples
}

func TestReference(t *testing.T) {
	m, err := Open(Options{Weights: modelPath(t), Delay: offlineDelay})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	limit := 3e-2
	if os.Getenv("VOXTRAL_VULKAN") != "" {
		limit = 1e-1 // its kernels round an activation by thirty-twos and not by 256s
		if err := m.UseVulkan(); err != nil {
			t.Fatal(err)
		}
	}
	sound := clip(t)

	// The spectrogram, fed in pieces that divide nothing.
	mel := newSpectrogram(m.w, m.cfg.mels)
	mel.push(make([]float32, leftPadSteps*StepSamples))
	for rest := sound; len(rest) > 0; {
		n := min(977, len(rest))
		mel.push(rest[:n])
		rest = rest[n:]
	}
	pad := (offlineDelay + rightPadSteps) * StepSamples
	if r := len(sound) % StepSamples; r != 0 {
		pad += StepSamples - r
	}
	mel.push(make([]float32, pad+window/2-hop))
	frames := mel.ready()
	spectrum := mel.take(frames)
	check(t, "mel", spectrum, recorded(t, "enc.mel.in"), 1e-4)

	// The convolutions and the encoder, eight frames at a time.
	stem := newStem(m.w)
	var embedded, encoded, rows [][]float32
	for at := 0; at < frames; at += melsPerRow {
		piece := make([]float32, m.cfg.mels*melsPerRow)
		for c := 0; c < m.cfg.mels; c++ {
			copy(piece[c*melsPerRow:(c+1)*melsPerRow], spectrum[c*frames+at:])
		}
		x := stem.apply(piece, melsPerRow)
		embedded = append(embedded, x...)
		places := make([]qwen.Place, len(x))
		for i := range places {
			places[i] = qwen.Place{Cache: m.encoder.Cache(), Pos: at/2 + i}
		}
		out := m.encoder.ForwardEmbeddings(x, places)
		rows = append(rows, m.project(out)...)
		for _, row := range out {
			encoded = append(encoded, append([]float32(nil), row...))
		}
	}
	check(t, "embedder", flat(embedded), recorded(t, "enc.embedder.out"), 1e-4)
	// Each block at the last frame, which says where a divergence began. The
	// limits are wide because the model is: multiplying the four-bit weights
	// by the activations as floats instead of rounding them to eight bits as
	// the reference does moves the first block by 4e-2 and the sixth by 3e-1,
	// ten times and five times what separates the two engines.
	last := frames/2 - 1
	for i := range m.cfg.encoder.Blocks {
		name := fmt.Sprintf("enc.block.%d.out", i)
		want := recorded(t, name)[last*m.cfg.encoder.Dim : (last+1)*m.cfg.encoder.Dim]
		if got := m.encoder.BlockOutput(i); got != nil {
			check(t, name, got, want, 2e-1)
		}
	}
	check(t, "encoder", flat(encoded), recorded(t, "enc.out"), limit)
	check(t, "projector", flat(rows), recorded(t, "proj.out"), limit)

	// The decoder over the prompt, on the reference's own inputs so that what
	// it adds is all that is measured.
	prompt := 1 + leftPadSteps + offlineDelay
	dim := m.cfg.decoder.Dim
	inputs := recorded(t, "dec.audio_injected")[:prompt*dim]
	in, places := make([][]float32, prompt), make([]qwen.Place, prompt)
	for i := range in {
		in[i] = inputs[i*dim : (i+1)*dim]
		places[i] = qwen.Place{Cache: m.decoder.Cache(), Pos: i}
	}
	hidden := m.decoder.ForwardEmbeddings(in, places)
	check(t, "decoder", flat(hidden), recorded(t, "dec.out_before_head")[:prompt*dim], limit)
}
