package krea2

import (
	"fmt"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/ThiraSoft/golem/internal/heavy"
)

func TestRampSizes(t *testing.T) {
	s, err := rampSizes([]float64{0.5, 0.625, 1}, 128, 128)
	if err != nil {
		t.Fatal(err)
	}
	if s[0] != [2]int{64, 64} || s[1] != [2]int{80, 80} || s[2] != [2]int{128, 128} {
		t.Fatal(s)
	}
	if _, err := rampSizes([]float64{0, 1}, 128, 128); err == nil {
		t.Fatal("a scale of 0 was taken")
	}
}

func TestRampFor(t *testing.T) {
	r, err := RampFor(SpeedRamp, 8)
	if err != nil || fmt.Sprint(r) != "[0.5 0.5 0.625 0.75 0.875 1 1 1]" {
		t.Fatal(r, err)
	}
	for _, n := range []int{1, 2, 3, 4, 16} {
		r, _ := RampFor(SpeedRamp, n)
		if _, err := rampSizes(r, 128, 96); err != nil || r[n-1] != 1 {
			t.Fatal(n, r, err)
		}
	}
	if _, err := RampFor("vite", 8); err == nil {
		t.Fatal("an unknown speed was taken")
	}
}

// Sampled with a fixed size throughout, the resizing er_sde is er_sde.
func TestResizeSamplerMatches(t *testing.T) {
	sig := Sigmas(6)
	x := TorchCPURandn(3, 16*4*4)
	toy := func(x []float32, sigma float32) []float32 {
		out := make([]float32, len(x))
		for i := range x {
			out[i] = x[i] * (1 - sigma) * 0.7
		}
		return out
	}
	a, err := SampleERSDE(func(_ int, x []float32, s float32) ([]float32, error) { return toy(x, s), nil }, x, sig, NewCUDARandn(3), nil)
	if err != nil {
		t.Fatal(err)
	}
	sizes := make([][2]int, 6)
	for i := range sizes {
		sizes[i] = [2]int{4, 4}
	}
	b, err := sampleERSDEResize(func(_ int, x []float32, s float32, _, _ int) ([]float32, error) { return toy(x, s), nil }, x, sig, sizes, RampKeep, 3, nil)
	if err != nil {
		t.Fatal(err)
	}
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("%d: %g, %g", i, a[i], b[i])
		}
	}
}

func TestUpscaleVariance(t *testing.T) {
	v := upscaleVariance(4, 4, 8, 8)
	// 2x: inner positions have weights 1/4 and 3/4 on each axis
	if math.Abs(float64(v[2*8+2])-0.625*0.625) > 1e-6 || v[0] != 1 {
		t.Fatal(v[0], v[2*8+2])
	}
}

func TestUpscaleKeepsConstant(t *testing.T) {
	x := make([]float32, 16*4*6)
	for i := range x {
		x[i] = float32(i / 24)
	}
	y := Upscale(x, 4, 6, 8, 12)
	for i, v := range y {
		if v != float32(i/96) {
			t.Fatalf("%d: %g", i, v)
		}
	}
}

// The lab bench for Ramp: three prompts at 1024², the reference and the
// ramps, each warmed once, then timed. Pictures go to GOLEM_RAMP_OUT.
func TestRampBench(t *testing.T) {
	heavy.Skip(t, "draws pictures with the twelve-gigabyte DiT")
	needFile(t, DiTPath())
	out := os.Getenv("GOLEM_RAMP_OUT")
	if out == "" {
		out = t.TempDir()
	}
	p, err := Open(Options{Keep: true})
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	prompts := []string{
		"A red sailboat on a calm alpine lake at sunrise, pine forests and snowy peaks reflected in the water",
		"Close-up portrait of a middle-aged woman with freckles and grey-streaked hair, soft window light, detailed skin",
		"A cozy bakery storefront at night, a neon sign that reads \"FRESH BREAD\" above the door, rain on the street",
	}
	ramps := map[string][]float64{
		"ref":  nil,
		"jump": {0.5, 0.5, 0.5, 1, 1, 1, 1, 1},
		"ramp": {0.5, 0.5, 0.625, 0.75, 0.875, 1, 1, 1},
		// The middle steps small, the first at full size.
		"midjump": {1, 0.5, 0.5, 0.5, 1, 1, 1, 1},
		"midramp": {1, 0.5, 0.625, 0.75, 0.875, 1, 1, 1},
	}
	order := []string{"ref", "jump", "ramp", "midjump", "midramp"}
	if v := os.Getenv("GOLEM_RAMP_VARIANTS"); v != "" {
		order = strings.Split(v, ",")
	}
	const runs = 3
	csv, err := os.Create(filepath.Join(out, "timings.csv"))
	if err != nil {
		t.Fatal(err)
	}
	defer csv.Close()
	fmt.Fprintln(csv, "variant,prompt,seed,run,sample_ms,total_ms")
	for _, name := range order {
		// Warm-up: shaders for each size, excluded.
		if _, _, err := p.Generate(Request{Prompt: "warm up", Width: 1024, Height: 1024, Steps: 8, CFG: 1, Seed: 1, Ramp: ramps[name]}, nil); err != nil {
			t.Fatal(err)
		}
	}
	for run := 0; run < runs; run++ {
		for i, prompt := range prompts {
			seed := uint64(2024 + i)
			for _, name := range order {
				img, tm, err := p.Generate(Request{Prompt: prompt, Width: 1024, Height: 1024, Steps: 8, CFG: 1, Seed: seed, Ramp: ramps[name]}, nil)
				if err != nil {
					t.Fatal(err)
				}
				fmt.Fprintf(csv, "%s,%d,%d,%d,%d,%d\n", name, i, seed, run, tm.Sample/time.Millisecond, tm.Total/time.Millisecond)
				t.Logf("%s prompt %d run %d: sample %v total %v", name, i, run, tm.Sample, tm.Total)
				if run == 0 {
					f, err := os.Create(filepath.Join(out, fmt.Sprintf("p%d_%s.png", i, name)))
					if err != nil {
						t.Fatal(err)
					}
					png.Encode(f, img)
					f.Close()
				}
			}
		}
	}
}
