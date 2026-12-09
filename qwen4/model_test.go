package qwen4_test

import (
	"encoding/json"
	"github.com/ThiraSoft/golem/engine"
	"github.com/ThiraSoft/golem/qwen4"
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

// Every position of a 58-token prompt against llama.cpp v1.1.1's top five,
// recorded on the same shards by testdata/qwen4/record_llama_top5.py: read a
// token at a time and in one wide pass (its experts by expert), the card must
// put llama.cpp's top token first nearly everywhere and give it nearly the
// same log-probability. Measured 2026-12-09: 53 of 58 on the card, the
// processor and llama.cpp's own disagreements all near ties, 0.075 mean.
func TestPromptAgainstLlamaCpp(t *testing.T) {
	path := os.Getenv("GOLEM_MODEL_QWEN4")
	if path == "" || os.Getenv("GOLEM_TEST_QWEN4_VULKAN") == "" {
		t.Skip("set GOLEM_MODEL_QWEN4 and GOLEM_TEST_QWEN4_VULKAN")
	}
	var ids []int32
	var llama [][][2]float64
	for name, into := range map[string]any{"prompt_ids.json": &ids, "llama_top5.json": &llama} {
		raw, err := os.ReadFile("../testdata/qwen4/" + name)
		if err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(raw, into); err != nil {
			t.Fatal(err)
		}
	}
	m, err := engine.Open(path, 256)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if err := m.UseVulkan(); err != nil {
		t.Fatal(err)
	}
	logits := make([]float32, m.Vocabulary)
	for _, width := range []int{1, len(ids)} {
		m.Forward.Reset()
		var hidden [][]float32
		for from := 0; from < len(ids); from += width {
			for _, h := range m.Forward.ForwardBatch(ids[from:min(from+width, len(ids))], from) {
				hidden = append(hidden, append([]float32(nil), h...))
			}
		}
		top, sum := 0, 0.0
		for p := range llama {
			m.Forward.Logits(hidden[p], logits)
			want := int(llama[p][0][0])
			best, peak := 0, logits[0]
			for i, v := range logits {
				if v > peak {
					best, peak = i, v
				}
			}
			if best == want {
				top++
			}
			var z float64
			for _, v := range logits {
				z += math.Exp(float64(v - peak))
			}
			sum += math.Abs(float64(logits[want]-peak) - math.Log(z) - llama[p][0][1])
		}
		mean := sum / float64(len(llama))
		t.Logf("width %d: llama.cpp's top token first at %d of %d, log-probability off by %.4f on average", width, top, len(llama), mean)
		if top < len(llama)-8 || mean > 0.15 {
			t.Fatalf("width %d: %d of %d, %.4f", width, top, len(llama), mean)
		}
	}
	// Both widths have filled the expert caches: a token's misses, then a
	// wide pass's fresh slots and last columns from its arena.
	checked, err := m.Forward.(*qwen4.Model).CheckCache(4)
	if err != nil {
		t.Fatal(err)
	}
	if checked == 0 {
		t.Fatal("no slot was filled")
	}
	t.Logf("%d cached experts hold what the host says", checked)
}
