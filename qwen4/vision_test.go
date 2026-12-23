package qwen4_test

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ThiraSoft/golem/engine"
	"github.com/ThiraSoft/golem/qwen35"
)

// A picture against llama.cpp v1.1.1, recorded on the plain Q4_K_M with the
// projector published beside it by testdata/qwen4/record_llama_vision.py. The
// answer llama.cpp drew is read here a token at a time, and each token has to
// be golem's own first choice nearly everywhere, at nearly the same
// probability: 46 of 48 and 0.06, 46 of 48 and 0.05, where text alone gives 44
// and 0.09. The long prompt puts 3,000 positions before the answer, past what
// an attention reads whole, so the indexer has pooled the picture.
//
// The long one's picture is already the size the tower reads. The same prompt
// with shapes.png in it is no reference: llama.cpp opens its answer with "I" at
// -0.60 or at -3.08 as its own tower runs on the card or on the processor.
func TestPictureAgainstLlamaCpp(t *testing.T) {
	path, projector := os.Getenv("GOLEM_MODEL_QWEN4"), os.Getenv("GOLEM_MMPROJ_QWEN4")
	if path == "" || projector == "" {
		t.Skip("set GOLEM_MODEL_QWEN4 to the first Q4_K_M shard and GOLEM_MMPROJ_QWEN4 to its projector")
	}
	if strings.Contains(path, "UD-") {
		t.Skip("the picture was recorded on the plain Q4_K_M")
	}
	if os.Getenv("GOLEM_TEST_QWEN4_VULKAN") == "" {
		t.Skip("set GOLEM_TEST_QWEN4_VULKAN to enable GPU validation")
	}
	m, err := engine.Open(path, 8192)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	m.SkipDraftBlock()
	if err := m.UseVulkan(); err != nil {
		t.Fatal(err)
	}
	if err := m.OpenProjector(projector); err != nil {
		t.Fatal(err)
	}
	eyes, ok := m.Media()
	if !ok {
		t.Fatal("a projector was opened and the model does not see")
	}
	for _, name := range []string{"llama_vision_plain.json", "llama_vision_long_plain.json"} {
		t.Run(name, func(t *testing.T) {
			raw, err := os.ReadFile("../testdata/qwen4/" + name)
			if err != nil {
				t.Fatal(err)
			}
			var ref struct {
				Picture, Before, Question, Text string
				Tokens                          int
				IDs                             []int32
				Top                             [][][2]float64
			}
			if err := json.Unmarshal(raw, &ref); err != nil {
				t.Fatal(err)
			}
			picture, err := os.ReadFile(filepath.Join("..", "testdata", ref.Picture))
			if err != nil {
				t.Fatal(err)
			}
			rows, err := eyes.EncodeImage(picture)
			if err != nil {
				t.Fatal(err)
			}
			ids := m.Vocab.Encode("<|im_start|>user\n"+ref.Before+"<|vision_start|><|vision_end|>"+ref.Question+
				"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", false, true)
			p, err := eyes.Prompt(ids, [][][]float32{rows}, nil)
			if err != nil {
				t.Fatal(err)
			}
			if p.Len() != ref.Tokens {
				t.Errorf("a prompt of %d positions, llama.cpp's is %d", p.Len(), ref.Tokens)
			}
			// In passes that cut the picture, as a server reads it.
			m.Forward.Reset()
			var h [][]float32
			for from := 0; from < p.Len(); from += 100 {
				h = eyes.ForwardPrompt(p.Slice(from, min(from+100, p.Len())), from)
			}
			logits := make([]float32, m.Vocabulary)
			top, off := 0, 0.0
			for i, want := range ref.IDs {
				m.Forward.Logits(h[len(h)-1], logits)
				best, peak := 0, float32(math.Inf(-1))
				for j, v := range logits {
					if v > peak {
						best, peak = j, v
					}
				}
				var z float64
				for _, v := range logits {
					z += math.Exp(float64(v - peak))
				}
				if int32(best) == want {
					top++
				} else {
					t.Logf("token %d: %q, llama.cpp drew %q", i, m.Vocab.Piece(int32(best), true), m.Vocab.Piece(want, true))
				}
				off += math.Abs(float64(logits[want]-peak) - math.Log(z) - ref.Top[i][0][1])
				h = m.Forward.ForwardBatch([]int32{want}, p.Len()+i)
			}
			off /= float64(len(ref.IDs))
			t.Logf("llama.cpp's token first at %d of %d, log-probability off by %.4f on average", top, len(ref.IDs), off)
			if top < len(ref.IDs)-5 || off > 0.12 {
				t.Fatalf("%d of %d, %.4f", top, len(ref.IDs), off)
			}
		})
	}
}

// The tower alone against llama.cpp's on the card: one row in thirty-two of
// shapes.png, which has to be resized. llama.cpp's own two backends are 0.066
// apart; the position table stretched the way it used to be was 0.57.
func TestTowerAgainstLlamaCpp(t *testing.T) {
	projector := os.Getenv("GOLEM_MMPROJ_QWEN4")
	if projector == "" {
		t.Skip("set GOLEM_MMPROJ_QWEN4 to the Q8_0 projector")
	}
	raw, err := os.ReadFile("../testdata/qwen4/llama_tower_rows.bin")
	if err != nil {
		t.Fatal(err)
	}
	picture, err := os.ReadFile("../testdata/gemma/shapes.png")
	if err != nil {
		t.Fatal(err)
	}
	var eyes qwen35.Eyes
	if err := eyes.OpenEyes(projector, 2048); err != nil {
		t.Fatal(err)
	}
	defer eyes.CloseEyes()
	rows, err := eyes.EncodeImage(picture)
	if err != nil {
		t.Fatal(err)
	}
	if len(rows) != 260 {
		t.Fatalf("%d rows, want 260", len(rows))
	}
	var gap, scale float64
	for i := 0; i < len(raw)/4; i++ {
		want := float64(math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:])))
		d := float64(rows[i/2048*32][i%2048]) - want
		gap, scale = gap+d*d, scale+want*want
	}
	off := math.Sqrt(gap / scale)
	t.Logf("%.4f of the reference's size away", off)
	if off > 0.1 {
		t.Fatalf("%.4f away from llama.cpp", off)
	}
}
