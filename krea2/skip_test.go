package krea2

import (
	"fmt"
	"image/png"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/ThiraSoft/golem/internal/heavy"
)

// The lab bench for Skip: steps 3 to 5 of 8 guessed, against the reference
// and against 5 steps, which cost the same. Pictures go to GOLEM_RAMP_OUT.
func TestSkipBench(t *testing.T) {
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
	variants := []struct {
		name  string
		steps int
		skip  string
	}{{"ref", 8, ""}, {"hold", 8, SkipHold}, {"extrap", 8, SkipExtrap}, {"steps5", 5, ""}}
	for _, v := range variants {
		if _, _, err := p.Generate(Request{Prompt: "warm up", Width: 1024, Height: 1024, Steps: v.steps, CFG: 1, Seed: 1, Skip: v.skip, SkipTo: 5}, nil); err != nil {
			t.Fatal(err)
		}
	}
	for i, prompt := range prompts {
		seed := uint64(2024 + i)
		for _, v := range variants {
			img, tm, err := p.Generate(Request{Prompt: prompt, Width: 1024, Height: 1024, Steps: v.steps, CFG: 1, Seed: seed, Skip: v.skip, SkipTo: 5}, nil)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("%s prompt %d: sample %v total %v", v.name, i, tm.Sample.Round(time.Millisecond), tm.Total.Round(time.Millisecond))
			f, err := os.Create(filepath.Join(out, fmt.Sprintf("p%d_%s.png", i, v.name)))
			if err != nil {
				t.Fatal(err)
			}
			png.Encode(f, img)
			f.Close()
		}
	}
}
