package wav2vec2

// The recordings ref/infinitetalk/dump.py writes under testdata/infinitetalk:
// raw float32 files, their shapes in meta.json. A test that finds none, or
// no weights, skips.

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"
)

const weights = "/mnt/data/dev/ComfyUI/models/wav2vec2/wav2vec2-chinese-base_fp16.safetensors"

type fixtures struct {
	dir    string
	shapes map[string][]int
}

func loadFixtures(t testing.TB) *fixtures {
	t.Helper()
	dir := filepath.Join("..", "testdata", "infinitetalk")
	raw, err := os.ReadFile(filepath.Join(dir, "meta.json"))
	if err != nil {
		t.Skipf("no recording (%v): see ref/infinitetalk/README.md", err)
	}
	f := &fixtures{dir: dir}
	if err := json.Unmarshal(raw, &f.shapes); err != nil {
		t.Fatal(err)
	}
	return f
}

func (f *fixtures) read(t testing.TB, name string) []float32 {
	t.Helper()
	if _, ok := f.shapes[name]; !ok {
		t.Skipf("%s not recorded: see ref/infinitetalk/README.md", name)
	}
	b, err := os.ReadFile(filepath.Join(f.dir, name))
	if err != nil {
		t.Fatal(err)
	}
	out := make([]float32, len(b)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
	}
	return out
}

// rmsGap is the root mean square of got-want, relative to the root mean
// square of want.
func rmsGap(got, want []float32) float64 {
	var d, w float64
	for i := range want {
		x := float64(got[i]) - float64(want[i])
		d += x * x
		w += float64(want[i]) * float64(want[i])
	}
	return math.Sqrt(d / w)
}

func openModel(t testing.TB) *Model {
	t.Helper()
	if _, err := os.Stat(weights); err != nil {
		t.Skipf("no weights: %v", err)
	}
	m, err := Open(weights)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func TestLoudnessMatchesPyloudnorm(t *testing.T) {
	f := loadFixtures(t)
	raw := f.read(t, "audio/raw")
	want := f.read(t, "audio/pcm")
	got := NormalizeLoudness(raw, 16000, -23)
	if len(got) != len(want) {
		t.Fatalf("length %d, want %d", len(got), len(want))
	}
	// Both are compared absolutely: the voice is near full scale after the
	// gain, so the relative gap is of the same order.
	var d float64
	for i := range want {
		x := float64(got[i] - want[i])
		d += x * x
	}
	rms := math.Sqrt(d / float64(len(want)))
	t.Logf("rms gap %.3g (relative %.3g)", rms, rmsGap(got, want))
	if rms > 1e-4 {
		t.Fatalf("rms gap %.3g, want < 1e-4", rms)
	}
}

func TestLoudnessKeepsSilence(t *testing.T) {
	pcm := make([]float32, 16000)
	got := NormalizeLoudness(pcm, 16000, -23)
	for _, v := range got {
		if v != 0 {
			t.Fatal("silence changed")
		}
	}
}

func TestFeaturesMatchWrapper(t *testing.T) {
	f := loadFixtures(t)
	pcm := f.read(t, "audio/pcm")
	want := f.read(t, "audio/hidden") // [75, 12, 768]
	m := openModel(t)

	start := time.Now()
	got := m.Features(pcm, 75)
	t.Logf("3 s of voice in %v", time.Since(start))
	if len(got) != 75 {
		t.Fatalf("%d frames, want 75", len(got))
	}
	const hid = 768
	for l := 0; l < 12; l++ {
		g := make([]float32, 0, 75*hid)
		w := make([]float32, 0, 75*hid)
		for fr := 0; fr < 75; fr++ {
			if len(got[fr]) != 12*hid {
				t.Fatalf("frame %d has %d values", fr, len(got[fr]))
			}
			g = append(g, got[fr][l*hid:(l+1)*hid]...)
			w = append(w, want[(fr*12+l)*hid:(fr*12+l+1)*hid]...)
		}
		gap := rmsGap(g, w)
		t.Logf("layer %2d: relative rms gap %.3g", l+1, gap)
		if gap > 1e-3 {
			t.Errorf("layer %d: relative rms gap %.3g, want < 1e-3", l+1, gap)
		}
	}
}

// The waypoints inside the model, to tell where an error starts.
func TestWaypoints(t *testing.T) {
	f := loadFixtures(t)
	pcm := f.read(t, "audio/pcm")
	m := openModel(t)

	conv, steps := m.convolve(pcm)
	if steps != 149 {
		t.Fatalf("%d conv steps, want 149", steps)
	}
	gap := rmsGap(conv, f.read(t, "audio/conv")) // [512, 149]
	t.Logf("conv: %.3g", gap)
	if gap > 1e-3 {
		t.Errorf("conv gap %.3g", gap)
	}

	x := interpolate(conv, 512, steps, 75) // [75, 512]
	proj := m.project(x, 75)
	gap = rmsGap(proj, f.read(t, "audio/feat_proj"))
	t.Logf("feature projection: %.3g", gap)
	if gap > 1e-3 {
		t.Errorf("feat_proj gap %.3g", gap)
	}

	states := m.encode(proj, 75)
	gap = rmsGap(states[0], f.read(t, "audio/enc_in"))
	t.Logf("encoder input: %.3g", gap)
	if gap > 1e-3 {
		t.Errorf("enc_in gap %.3g", gap)
	}
}

func BenchmarkFeatures(b *testing.B) {
	f := loadFixtures(b)
	pcm := f.read(b, "audio/pcm")
	m := openModel(b)
	for i := 0; i < b.N; i++ {
		m.Features(pcm, 75)
	}
}
