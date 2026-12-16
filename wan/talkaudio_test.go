package wan

// InfiniteTalk's audio windows and projection against the recordings
// ref/infinitetalk/dump.py writes under testdata/infinitetalk.

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

const infiniteTalkWeights = "/mnt/data/dev/ComfyUI/models/diffusion_models/WanVideo/InfiniteTalk/Wan2_1-InfiniteTalk-Single_fp8_e4m3fn_scaled_KJ.safetensors"

func loadTalkFixtures(t testing.TB) *fixtures {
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

// rows splits a flat [n, width] recording.
func rows(flat []float32, width int) [][]float32 {
	out := make([][]float32, len(flat)/width)
	for i := range out {
		out[i] = flat[i*width : (i+1)*width]
	}
	return out
}

func flattenWindow(win [][5][]float32) []float32 {
	var out []float32
	for _, f := range win {
		for _, r := range f {
			out = append(out, r...)
		}
	}
	return out
}

func TestAudioWindowPadsWithSilence(t *testing.T) {
	const n, width = 20, 12 * 768
	emb := make([][]float32, n)
	for i := range emb {
		emb[i] = make([]float32, width)
		for j := range emb[i] {
			emb[i][j] = float32(i + 1)
		}
	}
	// The window ends 4 frames past the voice.
	win := audioWindow(emb, 15, 9)
	if len(win) != 9 {
		t.Fatalf("%d frames, want 9", len(win))
	}
	if len(emb) != n {
		t.Fatalf("the voice grew to %d rows", len(emb))
	}
	// Frame i is centred on row 15+i, the wrapper's miss length being 5+3.
	sil := encodedSilence()
	miss := 15 + 9 - n + 3
	for i := 0; i < 9; i++ {
		for k := 0; k < 5; k++ {
			idx := min(15+i+k-2, n+miss-1)
			var want []float32
			if idx < n {
				want = emb[idx]
			} else {
				want = sil[len(sil)-miss+idx-n]
			}
			if &win[i][k][0] != &want[0] && win[i][k][0] != want[0] {
				t.Fatalf("frame %d slot %d: %v, want %v", i, k, win[i][k][0], want[0])
			}
		}
	}
	for i := 5; i < 9; i++ {
		want := sil[len(sil)-miss+(15+i-n)]
		for j := range want {
			if win[i][2][j] != want[j] {
				t.Fatalf("frame %d is not encoded silence at %d", i, j)
			}
		}
	}
}

func TestAudioProjMatchesWrapper(t *testing.T) {
	f := loadTalkFixtures(t)
	if _, err := os.Stat(infiniteTalkWeights); err != nil {
		t.Skipf("no weights: %v", err)
	}
	hidden := rows(f.read(t, "audio/hidden"), 12*768)
	win := audioWindow(hidden, 0, 9)
	compareRMS(t, "proj/window0", flattenWindow(win), f.read(t, "proj/window0"), 0)

	p, err := OpenAudioProj(infiniteTalkWeights)
	if err != nil {
		t.Fatal(err)
	}
	got := p.Tokens(win)
	compareRMS(t, "proj/out", got, f.read(t, "proj/out"), 1e-4)

	// The last window runs past the voice: its tokens are the wrapper's, whose
	// weights are rounded to fp8 (about 1.6 % apart).
	w17 := p.Tokens(audioWindow(hidden, 68, 9))
	compareRMS(t, "loop/w17/audio", w17, f.read(t, "loop/w17/audio"), 0.05)
}

// Rounded to fp8 as the wrapper's load_weights rounds them, the projection's
// weights give the tokens its DiT got.
func TestAudioProjFP8MatchesWrapper(t *testing.T) {
	f := loadTalkFixtures(t)
	needFile(t, infiniteTalkWeights)
	p, err := OpenAudioProj(infiniteTalkWeights)
	if err != nil {
		t.Fatal(err)
	}
	p.roundFP8()
	win := audioWindow(rows(f.read(t, "audio/hidden"), 12*768), 0, 9)
	compareRMS(t, "proj/out_fp8", p.Tokens(win), f.read(t, "proj/out_fp8"), 1e-4)
}
