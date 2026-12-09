package qwen4_test

import (
	"github.com/ThiraSoft/golem/engine"
	"math"
	"os"
	"testing"
)

// Recorded with llama.cpp v1.1.1 on the same Unsloth UD-Q4_K_M shards,
// greedy decoding the raw text prompt with no BOS. The full vocabulary
// participates in each argmax; logits allow normal kernel rounding differences.
func TestCheckpointGreedy(t *testing.T) {
	path := os.Getenv("GOLEM_MODEL_QWEN4")
	if path == "" {
		t.Skip("set GOLEM_MODEL_QWEN4 to the first UD-Q4_K_M shard")
	}
	for _, backend := range []string{"cpu", "vulkan"} {
		t.Run(backend, func(t *testing.T) {
			m, err := engine.Open(path, 64)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			if backend == "vulkan" {
				if os.Getenv("GOLEM_TEST_QWEN4_VULKAN") == "" {
					t.Skip("set GOLEM_TEST_QWEN4_VULKAN to enable GPU validation")
				}
				if err = m.UseVulkan(); err != nil {
					t.Fatal(err)
				}
			}
			ids := m.Vocab.Encode("The capital of France is", false, true)
			pos := 0
			logits := make([]float32, m.Vocabulary)
			for _, want := range []struct {
				id    int
				score float32
			}{{11751, 17.077942}, {13, 20.834934}, {561, 17.359602}, {6511, 17.644941}, {314, 21.370762}} {
				h := m.Forward.ForwardBatch(ids, pos)
				pos += len(ids)
				m.Forward.Logits(h[len(h)-1], logits)
				best := 0
				for i, v := range logits {
					if v > logits[best] {
						best = i
					}
				}
				if best != want.id || math.Abs(float64(logits[best]-want.score)) > 0.6 {
					t.Fatalf("position %d: token %d logit %f, reference %d %f", pos, best, logits[best], want.id, want.score)
				}
				ids = []int32{int32(want.id)}
			}
		})
	}
}
