package qwen4_test

import (
	"encoding/json"
	"github.com/ThiraSoft/golem/engine"
	"github.com/ThiraSoft/golem/qwen4"
	"math"
	"os"
	"path/filepath"
	"strings"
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
// The plain Q4_K_M against its own recording (llama_top5_plain.json): 53 and
// 54 of 58, 0.083 and 0.088.
func TestPromptAgainstLlamaCpp(t *testing.T) {
	path := os.Getenv("GOLEM_MODEL_QWEN4")
	if path == "" || os.Getenv("GOLEM_TEST_QWEN4_VULKAN") == "" {
		t.Skip("set GOLEM_MODEL_QWEN4 and GOLEM_TEST_QWEN4_VULKAN")
	}
	var ids []int32
	var llama [][][2]float64
	for name, into := range map[string]any{"prompt_ids.json": &ids, reference(path, "llama_top5"): &llama} {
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

// Past 2051 positions the indexer decides what an attention reads. A
// 3642-token prompt (the start of README.md) against llama.cpp v1.1.1's top
// five from position 2039 on, recorded by testdata/qwen4/record_llama_top5.py
// with a start of 2040: the prompt in passes of 512, then the same prompt
// with its last 1602 tokens read one at a time, which takes the split
// attention. The plain Q4_K_M against llama_top5_long_plain.json: 1523 and
// 1535 of 1603, 0.060 and 0.061.
func TestLongPromptAgainstLlamaCpp(t *testing.T) {
	path := os.Getenv("GOLEM_MODEL_QWEN4")
	if path == "" || os.Getenv("GOLEM_TEST_QWEN4_VULKAN") == "" {
		t.Skip("set GOLEM_MODEL_QWEN4 and GOLEM_TEST_QWEN4_VULKAN")
	}
	var ref struct {
		From int            `json:"from"`
		IDs  []int32        `json:"ids"`
		Top  [][][2]float64 `json:"top"`
	}
	raw, err := os.ReadFile("../testdata/qwen4/" + reference(path, "llama_top5_long"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	m, err := engine.Open(path, 4096)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if err := m.UseVulkan(); err != nil {
		t.Fatal(err)
	}
	ids := ref.IDs
	first := ref.From - 1 // the position whose prediction top[0] is
	logits := make([]float32, m.Vocabulary)
	for _, narrowFrom := range []int{len(ids), first} {
		m.Forward.Reset()
		hidden := map[int][]float32{}
		for from := 0; from < len(ids); {
			w := min(512, len(ids)-from)
			if from >= narrowFrom {
				w = 1
			} else {
				w = min(w, narrowFrom-from)
			}
			for c, h := range m.Forward.ForwardBatch(ids[from:from+w], from) {
				if from+c >= first {
					hidden[from+c] = append([]float32(nil), h...)
				}
			}
			from += w
		}
		top, sum, n := 0, 0.0, 0
		for k, want5 := range ref.Top {
			m.Forward.Logits(hidden[first+k], logits)
			want := int(want5[0][0])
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
			sum += math.Abs(float64(logits[want]-peak) - math.Log(z) - want5[0][1])
			n++
		}
		mean := sum / float64(n)
		t.Logf("narrow from %d: llama.cpp's top token first at %d of %d, log-probability off by %.4f on average", narrowFrom, top, n, mean)
		if top < n*85/100 || mean > 0.2 {
			t.Fatalf("narrow from %d: %d of %d, %.4f", narrowFrom, top, n, mean)
		}
	}
}

// reference is the llama.cpp recording for the shards at path: Unsloth's
// dynamic quant (UD-*) has its own, the plain Q4_K_M the *_plain one.
func reference(path, base string) string {
	if strings.Contains(filepath.Base(path), "UD-") {
		return base + ".json"
	}
	return base + "_plain.json"
}

// Two conversations in two slots, drafting one after the other and then by
// turns: each must come out as the tokens it draws a token at a time, and
// keep the same drafts either way. The prediction block keeps a residual and
// a cache a slot, and a draft run in the other conversation's slot still
// comes out right (the trunk decides) but guesses worse: 14 of 27 kept where
// 18 of 22 were, until Step put the card in the conversation's slot first.
func TestDraftingAcrossSlots(t *testing.T) {
	path := os.Getenv("GOLEM_MODEL_QWEN4")
	if path == "" || os.Getenv("GOLEM_TEST_QWEN4_VULKAN") == "" {
		t.Skip("set GOLEM_MODEL_QWEN4 and GOLEM_TEST_QWEN4_VULKAN")
	}
	m, err := engine.Open(path, 1024, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	inner := m.Forward.(*qwen4.Model)
	if f := os.Getenv("GOLEM_QWEN4_MTP"); f != "" {
		if err := inner.OpenMTP(f); err != nil {
			t.Fatal(err)
		}
	}
	if err := m.UseVulkan(); err != nil {
		t.Fatal(err)
	}
	if !inner.Speculate() {
		t.Skip("no prediction block on the card")
	}
	prompts := []string{
		"Explain in a few sentences how a hash map handles collisions.",
		"Écris un court poème sur la mer en hiver.",
	}
	const n = 40
	logits := make([]float32, m.Vocabulary)
	greedy := func(l []float32) int32 {
		best := 0
		for i, v := range l {
			if v > l[best] {
				best = i
			}
		}
		return int32(best)
	}
	prefill := func(s int) (int32, int) {
		inner.UseSlot(s)
		inner.Reset()
		ids := m.Vocab.Encode(prompts[s], false, true)
		h := m.Forward.ForwardBatch(ids, 0)
		m.Forward.Logits(h[len(h)-1], logits)
		return greedy(logits), len(ids)
	}
	var want [2][]int32
	for s := range want {
		tok, pos := prefill(s)
		for range n {
			want[s] = append(want[s], tok)
			inner.UseSlot(s)
			h := m.Forward.ForwardBatch([]int32{tok}, pos)
			pos++
			m.Forward.Logits(h[0], logits)
			tok = greedy(logits)
		}
	}
	// turns is how many steps each slot takes before the other's turn.
	run := func(turns [2]int, peak bool) (kept, steps [2]int) {
		sp, err := inner.NewSpeculator()
		if err != nil {
			t.Fatal(err)
		}
		sp.SetPeak(peak)
		var got [2][]int32
		var tok [2]int32
		var pos [2]int
		for s := range tok {
			tok[s], pos[s] = prefill(s)
		}
		for len(got[0]) < n || len(got[1]) < n {
			for s, k := range turns {
				for range k {
					if len(got[s]) >= n {
						break
					}
					inner.UseSlot(s)
					ids, _, err := sp.Step(tok[s], nil, pos[s], greedy)
					if err != nil {
						t.Fatal(err)
					}
					got[s] = append(got[s], tok[s])
					got[s] = append(got[s], ids[:len(ids)-1]...)
					pos[s] += len(ids)
					tok[s] = ids[len(ids)-1]
					steps[s]++
					if len(ids) == 2 {
						kept[s]++
					}
				}
			}
		}
		for s := range got {
			for i := range want[s] {
				if got[s][i] != want[s][i] {
					t.Fatalf("turns %v: slot %d parts from its greedy tokens at %d: %d against %d", turns, s, i, got[s][i], want[s][i])
				}
			}
		}
		return kept, steps
	}
	keptAlone, stepsAlone := run([2]int{n, n}, false)
	keptTurns, stepsTurns := run([2]int{3, 2}, false)
	// The verifying peaks found on the card are the same tokens the logits
	// read back give.
	keptPeak, stepsPeak := run([2]int{3, 2}, true)
	if keptPeak != keptTurns || stepsPeak != stepsTurns {
		t.Fatalf("peaks on the card draft differently: %v of %v against %v of %v", keptPeak, stepsPeak, keptTurns, stepsTurns)
	}
	t.Logf("drafts kept per slot: %v of %v one after the other, %v of %v by turns", keptAlone, stepsAlone, keptTurns, stepsTurns)
	if keptAlone != keptTurns || stepsAlone != stepsTurns {
		t.Fatalf("a slot drafts differently by turns: %v of %v against %v of %v", keptTurns, stepsTurns, keptAlone, stepsAlone)
	}
}
