package qwen3tts

import (
	"context"
	"os"
	"testing"
	"time"
)

// The two stacks on the card in Q8_0. Not the reference's arithmetic, so the
// logits are held to a looser bound and the frames are counted, not required.
func TestVulkanGreedy(t *testing.T) {
	if os.Getenv("GOLEM_VULKAN") == "" {
		t.Skip("GOLEM_VULKAN unset")
	}
	f := loadFixtures(t)
	m, err := Open(Options{Dir: os.Getenv("GOLEM_QWEN3TTS"), Vulkan: true, MaxFrames: 64})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	prompt, trailing, err := m.Prompt(f.Text, fixtureVoice(t, f), "french")
	if err != nil {
		t.Fatal(err)
	}
	m.talker.Reset()
	hidden := m.talker.ForwardEmbeddings(prompt, runOf(m, len(prompt)))
	logits := make([]float32, m.cfg.Talker.Vocab)
	product(m.w.codecHead, hidden[len(prompt)-1], logits)
	checkClose(t, "logits", logits, floatsOf(t, "prefill_logits"), 3e-2)

	s := DefaultSettings()
	s.Greedy = true
	var got [][Groups]int32
	start := time.Now()
	_, _, err = m.generate(context.Background(), prompt, trailing, s, len(f.Generated), func(c [Groups]int32) error {
		if len(got) == 0 {
			t.Logf("first frame after %v", time.Since(start))
			start = time.Now()
		}
		got = append(got, c)
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%d frames after the first in %v, %.1f ms a frame", len(got)-1, time.Since(start),
		float64(time.Since(start).Milliseconds())/float64(len(got)-1))
	want := framesOf(intsOf(t, "gen_codes"))
	same := 0
	for i := range want {
		for g := 0; g < Groups; g++ {
			if i < len(got) && got[i][g] == want[i][g] {
				same++
			}
		}
	}
	t.Logf("%d codes of %d as the reference's", same, len(want)*Groups)
	if got[0][0] != want[0][0] {
		t.Errorf("first code %d, want %d", got[0][0], want[0][0])
	}
}

// The talker teacher-forced on the reference's frames, on the card: each
// step's logits against the reference's, so that a gap does not compound.
func TestVulkanForced(t *testing.T) {
	if os.Getenv("GOLEM_VULKAN") == "" {
		t.Skip("GOLEM_VULKAN unset")
	}
	f := loadFixtures(t)
	m, err := Open(Options{Dir: os.Getenv("GOLEM_QWEN3TTS"), Vulkan: true, MaxFrames: 64})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	forced(t, m, f, 3e-2)
}

func TestForced(t *testing.T) {
	f := loadFixtures(t)
	forced(t, model(t, false), f, 2e-3)
}

func forced(t *testing.T, m *Model, f *fixtureSet, rel float64) {
	prompt, trailing, err := m.Prompt(f.Text, fixtureVoice(t, f), "french")
	if err != nil {
		t.Fatal(err)
	}
	want := framesOf(intsOf(t, "gen_codes"))
	wantLogits := floatsOf(t, "gen_logits")
	vocab := m.cfg.Talker.Vocab
	m.talker.Reset()
	hidden := m.talker.ForwardEmbeddings(prompt, runOf(m, len(prompt)))
	last := append([]float32(nil), hidden[len(prompt)-1]...)
	logits := make([]float32, vocab)
	for i := range want {
		product(m.w.codecHead, last, logits)
		checkClose(t, "step logits", logits, wantLogits[i*vocab:(i+1)*vocab], rel)
		if i == 0 {
			// The predictor's fifteen heads, forced on the reference's codes.
			cl := floatsOf(t, "cp_logits0")
			w, p := m.w, m.predictor
			x0, x1 := make([]float32, w.cpProj.Rows), make([]float32, w.cpProj.Rows)
			product(w.cpProj, last, x0)
			product(w.cpProj, m.codecRow(want[0][0]), x1)
			p.Reset()
			h := p.ForwardEmbeddings([][]float32{x0, x1}, qwenRun(p.Cache(), 0, 2))
			pl := make([]float32, w.cpHead[0].Rows)
			row := make([]float32, w.cpEmbed[0].Cols)
			cur := append([]float32(nil), h[1]...)
			for g := 0; g < Groups-1; g++ {
				product(w.cpHead[g], cur, pl)
				checkClose(t, "predictor logits", pl, cl[g*len(pl):(g+1)*len(pl)], rel)
				if g == Groups-2 {
					break
				}
				w.cpEmbed[g].Row(int(want[0][g+1]), row)
				product(w.cpProj, row, x0)
				h = p.ForwardEmbeddings([][]float32{x0}, qwenRun(p.Cache(), 2+g, 1))
				copy(cur, h[0])
			}
		}
		text := m.ttsPad
		if i < len(trailing) {
			text = trailing[i]
		}
		h := m.talker.ForwardEmbeddings([][]float32{add(m.frameEmbedding(want[i]), text)}, qwenRun(m.talker.Cache(), len(prompt)+i, 1))
		copy(last, h[0])
	}
}
