package qwen35

import (
	"os"
	"strings"
	"testing"

	"github.com/ThiraSoft/golem/internal/heavy"
	"github.com/ThiraSoft/golem/tensors"
	"github.com/ThiraSoft/golem/token/bytebpe"
)

// The prediction block of Qwen3.8 27B as unsloth publishes it, in a file of
// its own; Bonsai, a ternary Qwen3.8 27B, ships without one.
const qwenMTP = "/mnt/data/LLMs_models/unsloth/Qwen3.8-27B-GGUF/MTP/mtp-Qwen3.8-27B-Q4_0.gguf"

func needFiles(t *testing.T, paths ...string) {
	t.Helper()
	for _, p := range paths {
		if _, err := os.Stat(p); err != nil {
			t.Skipf("no %s", p)
		}
	}
}

func TestOpenMTPGivesBonsaiItsBlock(t *testing.T) {
	path := bonsaiDir + "Ternary-Bonsai-2-27B-PQ2_0.gguf"
	needFiles(t, path, qwenMTP)
	m, err := Open(path, 1024)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if m.HasMTP() {
		t.Fatal("the plain checkpoint already drafts")
	}
	if err := m.OpenMTP(qwenMTP); err != nil {
		t.Fatal(err)
	}
	if !m.HasMTP() || len(m.Cfg.Blocks) != 65 || m.Cfg.NextN != 1 || m.trunk() != 64 {
		t.Fatalf("HasMTP %v, %d blocks, NextN %d, trunk %d", m.HasMTP(), len(m.Cfg.Blocks), m.Cfg.NextN, m.trunk())
	}
	if m.W.MTP.EHProj.Rows != m.Cfg.Dim || m.W.Blocks[64].Q.Data == nil || m.W.Blocks[64].Gate.Data == nil {
		t.Fatalf("block 64 not bound: eh %d rows", m.W.MTP.EHProj.Rows)
	}
}

func TestOpenMTPRefusesGrafted(t *testing.T) {
	path := bonsaiDir + "Ternary-Bonsai-2-27B-PQ2_0-mtp.gguf"
	needFiles(t, path, qwenMTP)
	m, err := Open(path, 1024)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if err := m.OpenMTP(qwenMTP); err == nil || !strings.Contains(err.Error(), "already carries") {
		t.Fatalf("err %v", err)
	}
}

func TestOpenMTPRefusesWrongFile(t *testing.T) {
	path := bonsaiDir + "Ternary-Bonsai-2-27B-PQ2_0.gguf"
	proj := bonsaiDir + "Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf"
	needFiles(t, path, proj)
	m, err := Open(path, 1024)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if err := m.OpenMTP(proj); err == nil {
		t.Fatal("a projector taken as a prediction block")
	}
	if m.HasMTP() || len(m.Cfg.Blocks) != 64 {
		t.Fatalf("the refusal changed the model: %d blocks", len(m.Cfg.Blocks))
	}
}

// TestOpenMTPAcceptance holds unsloth's block, given to Bonsai from its own
// file, to the block grafted into Bonsai's file from the Q4_0 build: the
// same weights quantized another way, so close, not equal.
func TestOpenMTPAcceptance(t *testing.T) {
	heavy.Skip(t, "drafts against a 27B twice on the card")
	plain := bonsaiDir + "Ternary-Bonsai-2-27B-PQ2_0.gguf"
	grafted := bonsaiDir + "Ternary-Bonsai-2-27B-PQ2_0-mtp.gguf"
	needFiles(t, plain, grafted, qwenMTP)
	rate := func(path, assistant string) float64 {
		g, err := tensors.OpenGGUF(path)
		if err != nil {
			t.Fatal(err)
		}
		vocab, err := bytebpe.Load(g)
		if err != nil {
			t.Fatal(err)
		}
		m, err := New(g, 1024)
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		if assistant != "" {
			if err := m.OpenMTP(assistant); err != nil {
				t.Fatal(err)
			}
		}
		if err := m.UseVulkan(); err != nil {
			t.Fatalf("vulkan: %v", err)
		}
		if assistant != "" {
			if err := m.OpenMTP(assistant); err == nil {
				t.Fatal("a block opened once the model is on the card")
			}
		}
		return acceptance(t, m, vocab)
	}
	g, a := rate(grafted, ""), rate(plain, qwenMTP)
	t.Logf("drafts accepted: grafted %.1f%%, unsloth's block %.1f%%", 100*g, 100*a)
	if a < g-0.10 {
		t.Fatalf("unsloth's block accepts %.1f%%, the graft %.1f%%", 100*a, 100*g)
	}
}

// acceptance is how often the block's greedy draft is the model's own next
// token, over 48 tokens of an English answer (TestMTPAcceptance's loop).
func acceptance(t *testing.T, m *Model, vocab *bytebpe.Vocab) float64 {
	prompt := "<|im_start|>user\nWrite a short paragraph about the Mediterranean sea.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
	toks := vocab.Encode(prompt, false, true)
	hs := m.ForwardBatch(toks, 0)
	hidden := hs[len(hs)-1]
	logits := make([]float32, m.Cfg.Vocab)
	draft := make([]float32, m.Cfg.Vocab)
	pick := func(v []float32) int32 {
		best, bi := float32(-1e30), 0
		for i, x := range v {
			if x > best {
				best, bi = x, i
			}
		}
		return int32(bi)
	}
	pos := len(toks)
	m.Logits(hidden, logits)
	id := pick(logits)
	accepted, tried := 0, 0
	for n := 0; n < 48 && !vocab.IsEOG(id); n++ {
		m.ForwardMTP(id, hidden, pos, draft)
		guess := pick(draft)
		hidden = m.Forward(id, pos)
		pos++
		m.Logits(hidden, logits)
		truth := pick(logits)
		tried++
		if guess == truth {
			accepted++
		}
		id = truth
	}
	if tried == 0 {
		t.Fatal("nothing generated")
	}
	return float64(accepted) / float64(tried)
}
