package krea2

import (
	"math/rand"
	"sort"
	"testing"
	"time"

	"github.com/ThiraSoft/golem/internal/heavy"
)

// Whether the card has room to spare during a step: a DiT step timed at 1024,
// 2048 and 4096 image tokens. If doubling the tokens doubles the time, the
// card is already busy and evaluating two states at once (what a speculative
// sampler's verification needs) costs as much as two steps.
func TestStepScaling(t *testing.T) {
	heavy.Skip(t, "a measurement at full size")
	needFile(t, DiTPath())
	d := device(t)
	m, err := OpenDiT(d, DiTPath())
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	cond := make([]float32, 30*CondWidth)
	r := rand.New(rand.NewSource(1))
	for i := range cond {
		cond[i] = float32(r.NormFloat64()) * 0.1
	}
	if err := m.SetText(0, cond, 30); err != nil {
		t.Fatal(err)
	}
	sizes := [][2]int{{64, 64}, {64, 128}, {128, 128}} // latents: 1024, 2048, 4096 tokens
	const runs = 5
	medians := map[int]time.Duration{}
	for _, s := range sizes {
		h, w := s[0], s[1]
		latent := make([]float32, ditLatent*h*w)
		for i := range latent {
			latent[i] = float32(r.NormFloat64())
		}
		// Two warm-up steps: shader compilation and first allocations.
		for i := 0; i < 2; i++ {
			if _, err := m.Step(0, latent, h, w, 0.5); err != nil {
				t.Fatal(err)
			}
		}
		var times []time.Duration
		for i := 0; i < runs; i++ {
			start := time.Now()
			if _, err := m.Step(0, latent, h, w, 0.5); err != nil {
				t.Fatal(err)
			}
			times = append(times, time.Since(start))
		}
		sort.Slice(times, func(a, b int) bool { return times[a] < times[b] })
		tokens := h * w / 4
		medians[tokens] = times[runs/2]
		t.Logf("%5d tokens: median %v, min %v, max %v", tokens, times[runs/2], times[0], times[runs-1])
	}
	t.Logf("T(2048)/T(1024) = %.2f", float64(medians[2048])/float64(medians[1024]))
	t.Logf("T(4096)/T(2048) = %.2f", float64(medians[4096])/float64(medians[2048]))
}
