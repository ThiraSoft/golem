package engine

import (
	"os"
	"strings"
	"testing"

	"github.com/ThiraSoft/golem/chat"
)

// The dispatch is the part worth testing without weights: a file that is not a
// GGUF, and an architecture nobody implements, must both say so.
func TestOpenRefusesWhatIsNotAModel(t *testing.T) {
	f, err := os.CreateTemp(t.TempDir(), "*.gguf")
	if err != nil {
		t.Fatal(err)
	}
	f.WriteString("not a gguf at all")
	f.Close()
	if _, err := Open(f.Name(), 128); err == nil {
		t.Fatal("a file that is not a GGUF should be refused")
	}
}

func TestUnknownArchitectureNamesWhatItFoundAndWhatItHas(t *testing.T) {
	err := unknownArchitecture("mamba")
	for _, want := range []string{"mamba", "gemma4", "qwen3"} {
		if !strings.Contains(err.Error(), want) {
			t.Fatalf("the error should name %s: %v", want, err)
		}
	}
}

// The real thing, when weights are on disk.
func TestOpenReadsARealModel(t *testing.T) {
	for _, key := range []string{"GOLEM_MODEL", "GOLEM_MODEL_QWEN"} {
		t.Run(key, func(t *testing.T) {
			path := os.Getenv(key)
			if path == "" {
				t.Skipf("%s is not set", key)
			}
			m, err := Open(path, 256)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			if m.Template == nil || m.Vocab == nil || m.Forward == nil {
				t.Fatalf("an incomplete model: %+v", m)
			}
			if m.Blocks == 0 || m.Vocabulary == 0 {
				t.Fatalf("blocks %d vocabulary %d", m.Blocks, m.Vocabulary)
			}
			text, err := m.Template.Render(
				[]chat.Message{{Role: "user", Content: "hi"}},
				chat.Options{AddGenerationPrompt: true})
			if err != nil {
				t.Fatal(err)
			}
			ids := m.Vocab.Encode(text, false, true)
			if len(ids) == 0 {
				t.Fatal("the rendered prompt encoded to nothing")
			}
			// Each engine's vocabulary is its own — SentencePiece for one,
			// byte-level BPE for the other — and loading the wrong one still
			// encodes something. What it does not do is give the text back.
			var back strings.Builder
			for _, id := range ids {
				back.WriteString(m.Vocab.Piece(id, true))
			}
			if back.String() != text {
				t.Fatalf("the prompt came back as\n%q\nfrom\n%q", back.String(), text)
			}
		})
	}
}

// Bonsai is published without a prediction block; -assistant gives it the
// one unsloth publishes apart for the Qwen3.8 27B it is a ternary copy of.
func TestOpenAssistantQwen35(t *testing.T) {
	const dir = "/mnt/data/LLMs_models/prism-ml/Ternary-Bonsai-2-27B-gguf/"
	const block = "/mnt/data/LLMs_models/unsloth/Qwen3.8-27B-GGUF/MTP/mtp-Qwen3.8-27B-Q4_0.gguf"
	for _, p := range []string{dir + "Ternary-Bonsai-2-27B-PQ2_0.gguf", block} {
		if _, err := os.Stat(p); err != nil {
			t.Skipf("no %s", p)
		}
	}
	m, err := Open(dir+"Ternary-Bonsai-2-27B-PQ2_0.gguf", 1024, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if err := m.OpenAssistant(block); err != nil {
		t.Fatal(err)
	}
	if m.Blocks != 65 {
		t.Fatalf("Blocks %d after the block, want 65", m.Blocks)
	}
}
