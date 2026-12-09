package qwen4_test

import (
	"fmt"
	"os"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/ThiraSoft/golem/engine"
	"github.com/ThiraSoft/golem/internal/heavy"
	"github.com/ThiraSoft/golem/qwen4"
)

// TestGenerationProfile is a measurement, not a check: greedy tokens after a
// short prompt, and where their time went.
func TestGenerationProfile(t *testing.T) {
	heavy.Skip(t, "it is a measurement")
	path := os.Getenv("GOLEM_MODEL_QWEN4")
	if path == "" {
		t.Skip("set GOLEM_MODEL_QWEN4")
	}
	// GOLEM_QWEN4_CTX past 2051 puts the indexer on the card.
	ctx := 2048
	if v, err := strconv.Atoi(os.Getenv("GOLEM_QWEN4_CTX")); err == nil {
		ctx = v
	}
	m, err := engine.Open(path, ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	inner := m.Forward.(*qwen4.Model)
	// GOLEM_QWEN4_SPEC drafts with the prediction block; without it the
	// card does not carry the block, as golem-cli without -draft.
	spec := os.Getenv("GOLEM_QWEN4_SPEC") != ""
	if !spec {
		inner.SkipDraftBlock()
	}
	// GOLEM_QWEN4_MTP is the prediction block's own file, for the plain
	// quants that publish it apart.
	if f := os.Getenv("GOLEM_QWEN4_MTP"); f != "" {
		if err := inner.OpenMTP(f); err != nil {
			t.Fatal(err)
		}
	}
	if v, err := strconv.Atoi(os.Getenv("GOLEM_QWEN4_DRAFTS")); err == nil {
		inner.SetDraftDepth(v)
	}
	if err := m.UseVulkan(); err != nil {
		t.Fatal(err)
	}
	text := "Write a short essay about the history of the bicycle, its inventors and its place in cities today."
	if os.Getenv("GOLEM_QWEN4_LONG") != "" {
		// llama_bench.py's prompt: 924 tokens.
		text = "Summarize the following notes in one paragraph.\n\n" + strings.Repeat("The bicycle is a human powered vehicle with two wheels attached to a frame, one behind the other. "+
			"Its history spans more than two centuries of invention, rivalry and slow refinement in many countries. ", 24)
	}
	if f := os.Getenv("GOLEM_QWEN4_PROMPT"); f != "" {
		b, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		text = string(b)
	}
	ids := m.Vocab.Encode(text, false, true)
	if os.Getenv("GOLEM_QWEN4_PRELOAD_WAIT") != "" {
		n, took := inner.WaitPreload()
		fmt.Printf("preload %d MiB in %v (%.2f GB/s)\n", n>>20, took, float64(n)/took.Seconds()/1e9)
	}
	pc0, ph0 := inner.Times()
	t0 := time.Now()
	h := m.Forward.ForwardBatch(ids, 0)
	prefill := time.Since(t0)
	pc1, ph1 := inner.Times()
	fmt.Printf("prefill: card %v, cache host %v\n", pc1-pc0, ph1-ph0)
	logits := make([]float32, m.Vocabulary)
	pos := len(ids)
	m.Forward.Logits(h[len(h)-1], logits)
	var ru0 syscall.Rusage
	syscall.Getrusage(syscall.RUSAGE_SELF, &ru0)
	card0, host0 := inner.Times()
	hits0, picks0 := inner.Hits()
	n := 128
	if v, err := strconv.Atoi(os.Getenv("GOLEM_QWEN4_TOKENS")); err == nil {
		n = v
	}
	// GOLEM_QWEN4_VERIFY=w times passes of w columns of prompt text instead,
	// what verifying w-1 drafts would cost.
	if w, err := strconv.Atoi(os.Getenv("GOLEM_QWEN4_VERIFY")); err == nil && w > 0 {
		t0 = time.Now()
		for i := 0; i < n; i++ {
			at := (i * w) % (len(ids) - w)
			m.Forward.ForwardBatch(ids[at:at+w], pos)
			pos += w
		}
		took := time.Since(t0)
		fmt.Printf("verify passes of %d: %v a pass\n", w, took/time.Duration(n))
		return
	}
	greedy := func(l []float32) int32 {
		best := 0
		for j, v := range l {
			if v > l[best] {
				best = j
			}
		}
		return int32(best)
	}
	var made []int32
	start := pos
	t0 = time.Now()
	if spec {
		sp, err := inner.NewSpeculator()
		if err != nil {
			t.Fatal(err)
		}
		tok := greedy(logits)
		for len(made) < n {
			made = append(made, tok)
			got, _, err := sp.Step(tok, nil, pos, greedy)
			if err != nil {
				t.Fatal(err)
			}
			pos += len(got)
			made = append(made, got[:len(got)-1]...)
			tok = got[len(got)-1]
		}
		made = made[:n]
		fmt.Printf("drafts kept %d of %d (%.1f%%)\n", sp.Accepted, sp.Drafted, 100*float64(sp.Accepted)/float64(sp.Drafted))
	} else {
		for i := 0; i < n; i++ {
			best := greedy(logits)
			made = append(made, best)
			h = m.Forward.ForwardBatch([]int32{best}, pos)
			pos++
			m.Forward.Logits(h[0], logits)
		}
	}
	gen := time.Since(t0)
	_ = start
	var ru1 syscall.Rusage
	syscall.Getrusage(syscall.RUSAGE_SELF, &ru1)
	fmt.Printf("major faults %d, minor %d, maxrss %d MiB\n", ru1.Majflt-ru0.Majflt, ru1.Minflt-ru0.Minflt, ru1.Maxrss>>10)
	cpu := time.Duration(ru1.Utime.Nano()-ru0.Utime.Nano()) + time.Duration(ru1.Stime.Nano()-ru0.Stime.Nano())
	fmt.Printf("generation cpu %v over %v wall: %.2f cores\n", cpu, gen, cpu.Seconds()/gen.Seconds())
	card, host := inner.Times()
	hits, picks := inner.Hits()
	if st, err := os.ReadFile("/proc/self/status"); err == nil {
		for _, l := range strings.Split(string(st), "\n") {
			if strings.HasPrefix(l, "Rss") || strings.HasPrefix(l, "VmRSS") {
				fmt.Println(l)
			}
		}
	}
	if mi, err := os.ReadFile("/proc/meminfo"); err == nil {
		for _, l := range strings.Split(string(mi), "\n")[:8] {
			fmt.Println(l)
		}
	}
	fmt.Printf("prefill %d tokens in %v (%.1f t/s)\n", len(ids), prefill, float64(len(ids))/prefill.Seconds())
	fmt.Printf("generation %d tokens in %v (%.2f t/s)\n", n, gen, float64(n)/gen.Seconds())
	fmt.Printf("per token: card %v, cache host %v, other %v\n", (card-card0)/time.Duration(n), (host-host0)/time.Duration(n), (gen-(card-card0)-(host-host0))/time.Duration(n))
	fmt.Printf("cache hits %.1f%% over generation (%d picks)\n", 100*float64(hits-hits0)/float64(picks-picks0), picks-picks0)
	// GOLEM_QWEN4_SPEC_CHECK runs the prompt again a token at a time and
	// says where the drafting run's tokens part from it.
	if spec && os.Getenv("GOLEM_QWEN4_SPEC_CHECK") != "" {
		inner.Reset()
		h := m.Forward.ForwardBatch(ids, 0)
		m.Forward.Logits(h[len(h)-1], logits)
		p := len(ids)
		for i := 0; i < n; i++ {
			best := greedy(logits)
			if best != made[i] {
				fmt.Printf("drafting parts from greedy at token %d of %d: %d against %d\n", i, n, made[i], best)
				break
			}
			h = m.Forward.ForwardBatch([]int32{best}, p)
			p++
			m.Forward.Logits(h[0], logits)
			if i == n-1 {
				fmt.Printf("drafting matches greedy over %d tokens\n", n)
			}
		}
	}
	// A server reads prompt after prompt: the second one is its steady state.
	if os.Getenv("GOLEM_QWEN4_AGAIN") != "" {
		second := "Answer briefly. " + text
		if f := os.Getenv("GOLEM_QWEN4_PROMPT2"); f != "" {
			b, err := os.ReadFile(f)
			if err != nil {
				t.Fatal(err)
			}
			second = string(b)
		}
		again := m.Vocab.Encode(second, false, true)
		inner.Reset()
		c0, h0 := inner.Times()
		t0 = time.Now()
		m.Forward.ForwardBatch(again, 0)
		took := time.Since(t0)
		c1, h1 := inner.Times()
		fmt.Printf("second prefill %d tokens in %v (%.1f t/s), card %v, cache host %v\n", len(again), took, float64(len(again))/took.Seconds(), c1-c0, h1-h0)
	}
}

// TestTokenProfile is the card's timeline of one generated token.
func TestTokenProfile(t *testing.T) {
	heavy.Skip(t, "it is a measurement")
	path := os.Getenv("GOLEM_MODEL_QWEN4")
	if path == "" {
		t.Skip("set GOLEM_MODEL_QWEN4")
	}
	m, err := engine.Open(path, 2048)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if err := m.UseVulkan(); err != nil {
		t.Fatal(err)
	}
	inner := m.Forward.(*qwen4.Model)
	ids := m.Vocab.Encode("The history of the bicycle begins", false, true)
	m.Forward.ForwardBatch(ids, 0)
	pos := len(ids)
	for i := 0; i < 32; i++ {
		m.Forward.ForwardBatch([]int32{ids[i%len(ids)]}, pos)
		pos++
	}
	report, err := inner.ProfileToken(ids[0], pos)
	if err != nil {
		t.Fatal(err)
	}
	fmt.Println(report)
}
