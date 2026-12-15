package qwen3tts

import (
	"context"
	"os"
	"slices"
	"testing"
)

var shared *Model

func model(t *testing.T, vulkan bool) *Model {
	t.Helper()
	if os.Getenv("GOLEM_QWEN3TTS") == "" && Locate() == "" {
		t.Skip("no Qwen3-TTS checkpoint")
	}
	if shared != nil {
		return shared
	}
	m, err := Open(Options{Dir: os.Getenv("GOLEM_QWEN3TTS"), Vulkan: vulkan, MaxFrames: 64})
	if err != nil {
		t.Fatal(err)
	}
	shared = m
	return m
}

func TestTokenizer(t *testing.T) {
	f := loadFixtures(t)
	m := model(t, false)
	if got, want := m.Tokenize(assistant(f.Text)), intsOf(t, "input_ids"); !slices.Equal(got, want) {
		t.Errorf("text ids %v, want %v", got, want)
	}
	if got, want := m.Tokenize(reference(f.RefText)), intsOf(t, "ref_ids"); !slices.Equal(got, want) {
		t.Errorf("reference ids %v, want %v", got, want)
	}
}

func TestPrompt(t *testing.T) {
	f := loadFixtures(t)
	m := model(t, false)
	prompt, trailing, err := m.Prompt(f.Text, fixtureVoice(t, f), "french")
	if err != nil {
		t.Fatal(err)
	}
	want := floatsOf(t, "prompt_embeds")
	if len(prompt)*len(prompt[0]) != len(want) {
		t.Fatalf("a prompt of %d rows, want %d", len(prompt), len(want)/len(prompt[0]))
	}
	checkClose(t, "prompt", slices.Concat(prompt...), want, 1e-5)
	checkClose(t, "trailing", slices.Concat(trailing...), floatsOf(t, "trailing"), 1e-5)
}

// The prefill on the processor, in bfloat16 weights and float32 activations
// as the reference, then twelve greedy frames.
func TestGreedyFrames(t *testing.T) {
	f := loadFixtures(t)
	m := model(t, false)
	prompt, trailing, err := m.Prompt(f.Text, fixtureVoice(t, f), "french")
	if err != nil {
		t.Fatal(err)
	}
	s := DefaultSettings()
	s.Greedy = true
	var got [][Groups]int32
	steps := len(f.Generated)
	_, _, err = m.generate(context.Background(), prompt, trailing, s, steps, func(c [Groups]int32) error {
		got = append(got, c)
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	want := framesOf(intsOf(t, "gen_codes"))
	for i := range want {
		if i >= len(got) || got[i] != want[i] {
			t.Fatalf("frame %d: %v, want %v", i, got[min(i, len(got)-1)], want[i])
		}
	}
}

func TestPrefillLogits(t *testing.T) {
	f := loadFixtures(t)
	m := model(t, false)
	prompt, _, err := m.Prompt(f.Text, fixtureVoice(t, f), "french")
	if err != nil {
		t.Fatal(err)
	}
	m.talker.Reset()
	hidden := m.talker.ForwardEmbeddings(prompt, runOf(m, len(prompt)))
	last := hidden[len(prompt)-1]
	checkClose(t, "block 0", m.talker.BlockOutput(0), floatsOf(t, "prefill_block0_last"), 1e-4)
	checkClose(t, "hidden", last, floatsOf(t, "prefill_hidden_last"), 1e-3)
	logits := make([]float32, m.cfg.Talker.Vocab)
	product(m.w.codecHead, last, logits)
	checkClose(t, "logits", logits, floatsOf(t, "prefill_logits"), 1e-3)
}

func runOf(m *Model, n int) []qwenPlace { return qwenRun(m.talker.Cache(), 0, n) }

func TestSpeaker(t *testing.T) {
	f := loadFixtures(t)
	m := model(t, false)
	wav := floatsOf(t, "ref_wav")
	mels := Mel(wav)
	checkClose(t, "mel", slices.Concat(mels...), floatsOf(t, "spk_mel"), 1e-4)
	v, err := m.NewVoice(wav, f.RefText)
	if err != nil {
		t.Fatal(err)
	}
	checkClose(t, "speaker", v.Speaker, floatsOf(t, "spk_embedding"), 1e-3)
}
