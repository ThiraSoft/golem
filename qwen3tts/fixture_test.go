package qwen3tts

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
)

// The fixtures ref/qwen3tts/dump.py writes. They are not versioned.
const fixtures = "../testdata/qwen3tts"

type fixtureSet struct {
	Shapes    map[string][]int `json:"shapes"`
	Text      string           `json:"text"`
	RefText   string           `json:"ref_text"`
	Generated []int32          `json:"generated"`
}

func loadFixtures(t *testing.T) *fixtureSet {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(fixtures, "fixtures.json"))
	if err != nil {
		t.Skipf("no fixtures (python ref/qwen3tts/dump.py): %v", err)
	}
	var f fixtureSet
	if err := json.Unmarshal(data, &f); err != nil {
		t.Fatal(err)
	}
	return &f
}

func floatsOf(t *testing.T, name string) []float32 {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(fixtures, name+".bin"))
	if err != nil {
		t.Fatal(err)
	}
	out := make([]float32, len(b)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return out
}

func intsOf(t *testing.T, name string) []int32 {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(fixtures, name+".bin"))
	if err != nil {
		t.Fatal(err)
	}
	out := make([]int32, len(b)/4)
	for i := range out {
		out[i] = int32(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return out
}

func framesOf(codes []int32) [][Groups]int32 {
	out := make([][Groups]int32, len(codes)/Groups)
	for i := range out {
		copy(out[i][:], codes[i*Groups:])
	}
	return out
}

// fixtureVoice is the clone prompt the reference computed.
func fixtureVoice(t *testing.T, f *fixtureSet) *Voice {
	return &Voice{Text: f.RefText, Codes: framesOf(intsOf(t, "ref_code")), Speaker: floatsOf(t, "spk_embedding")}
}

// gap is the largest absolute difference against the scale of want.
func gap(got, want []float32) (maxAbs, scale float64) {
	for i := range want {
		maxAbs = math.Max(maxAbs, math.Abs(float64(got[i]-want[i])))
		scale = math.Max(scale, math.Abs(float64(want[i])))
	}
	return
}

func checkClose(t *testing.T, what string, got, want []float32, rel float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d values, want %d", what, len(got), len(want))
	}
	d, s := gap(got, want)
	t.Logf("%s: max gap %.3g against a scale of %.3g", what, d, s)
	if d > rel*s {
		t.Errorf("%s: max gap %.3g exceeds %.0e of the scale %.3g", what, d, rel, s)
	}
}
