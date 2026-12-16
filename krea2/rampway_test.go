package krea2

import (
	"fmt"
	"image/png"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/ThiraSoft/golem/internal/heavy"
)

// The ramp's ways from one size to the next, on GOLEM_BENCH_PROMPT (or the
// prompts of the file GOLEM_BENCH_PROMPTS) at 768 × 1024, GOLEM_BENCH_SEEDS
// seeds (3): the reference, the ramp starting over at each size, the ramp
// with its history (SpeedRamp), with its first and second orders only, with
// the noisy latent kept, and a single jump to full size. GOLEM_RAMP_VARIANTS
// picks some by name; pictures go to GOLEM_RAMP_OUT.
func TestRampWayBench(t *testing.T) {
	heavy.Skip(t, "draws pictures with the twelve-gigabyte DiT")
	needFile(t, DiTPath())
	var prompts []string
	if f := os.Getenv("GOLEM_BENCH_PROMPTS"); f != "" {
		data, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		for _, line := range strings.Split(string(data), "\n") {
			if line = strings.TrimSpace(line); line != "" {
				prompts = append(prompts, line)
			}
		}
	} else if p := os.Getenv("GOLEM_BENCH_PROMPT"); p != "" {
		prompts = []string{p}
	}
	if len(prompts) == 0 {
		t.Skip("GOLEM_BENCH_PROMPT names the prompt, or GOLEM_BENCH_PROMPTS a file of them, one a line")
	}
	seeds := 3
	if n, err := strconv.Atoi(os.Getenv("GOLEM_BENCH_SEEDS")); err == nil && n > 0 {
		seeds = n
	}
	out := os.Getenv("GOLEM_RAMP_OUT")
	if out == "" {
		out = t.TempDir()
	}
	p, err := Open(Options{Keep: true})
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	type variant struct {
		name  string
		steps int
		speed string
		way   string
		ramp  []float64 // a ramp by hand, when set
	}
	jump := []float64{0.5, 0.5, 0.5, 1, 1, 1, 1, 1}
	variants := []variant{
		{"ref", 8, "", "", nil},
		{"ramp-restart", 8, SpeedRamp, RampRestart, nil},
		{"ramp", 8, SpeedRamp, RampHist, nil},
		{"ramp-hist1", 8, SpeedRamp, RampHist1, nil},
		{"ramp-keep", 8, SpeedRamp, RampKeep, nil},
		{"ramp-keep7", 7, SpeedRamp, RampKeep, nil},
		{"jump", 8, "", RampRestart, jump},
		{"jump-hist", 8, "", RampHist, jump},
	}
	req := func(v variant, prompt string, seed uint64) Request {
		r := Request{Prompt: prompt, Width: 768, Height: 1024, Steps: v.steps, CFG: 1, Seed: seed, Speed: v.speed, RampWay: v.way, Ramp: v.ramp}
		if l := os.Getenv("GOLEM_BENCH_LORA"); l != "" {
			r.Lora, r.LoraStrength = l, 1
		}
		return r
	}
	if names := os.Getenv("GOLEM_RAMP_VARIANTS"); names != "" {
		var keep []variant
		for _, v := range variants {
			if strings.Contains(","+names+",", ","+v.name+",") {
				keep = append(keep, v)
			}
		}
		variants = keep
	}
	for _, v := range variants {
		if _, _, err := p.Generate(req(v, "warm up", 1), nil); err != nil {
			t.Fatal(err)
		}
	}
	for pi, prompt := range prompts {
		for seed := uint64(2024); seed < uint64(2024+seeds); seed++ {
			for _, v := range variants {
				img, tm, err := p.Generate(req(v, prompt, seed), nil)
				if err != nil {
					t.Fatal(err)
				}
				t.Logf("%-12s prompt %d seed %d: sample %v total %v", v.name, pi, seed, tm.Sample.Round(time.Millisecond), tm.Total.Round(time.Millisecond))
				name := fmt.Sprintf("s%d_%s.png", seed, v.name)
				if len(prompts) > 1 {
					name = fmt.Sprintf("p%d_s%d_%s.png", pi, seed, v.name)
				}
				f, err := os.Create(filepath.Join(out, name))
				if err != nil {
					t.Fatal(err)
				}
				png.Encode(f, img)
				f.Close()
			}
		}
	}
}
