package voxtral

import (
	"fmt"
	"os"
	"testing"

	"github.com/ThiraSoft/golem/qwen"
)

// What a pass costs by how many steps it carries, which is what guessing the
// pads is worth, for each of the two stacks.
func BenchmarkPass(b *testing.B) {
	m, err := Open(Options{Weights: modelPath(b)})
	if err != nil {
		b.Fatal(err)
	}
	defer m.Close()
	if os.Getenv("VOXTRAL_VULKAN") != "" {
		if err := m.UseVulkan(); err != nil {
			b.Fatal(err)
		}
	}
	for _, s := range []struct {
		name  string
		model *qwen.Model
		at    int
		sizes []int
	}{
		{"decoder", m.decoder, 200, []int{1, 2, 3, 4, 6, 8}},
		{"encoder", m.encoder, 800, []int{4, 8, 16, 32}},
	} {
		for _, n := range s.sizes {
			in, at := make([][]float32, n), make([]qwen.Place, n)
			for i := range in {
				in[i] = make([]float32, s.model.Cfg.Dim)
				for j := range in[i] {
					in[i][j] = float32((i*j)%7) * 0.01
				}
				at[i] = qwen.Place{Cache: s.model.Cache(), Pos: s.at + i}
			}
			b.Run(fmt.Sprintf("%s-%d", s.name, n), func(b *testing.B) {
				for i := 0; i < b.N; i++ {
					hidden := s.model.ForwardEmbeddings(in, at)
					if s.model == m.decoder {
						(&Live{m: m}).best(hidden)
					}
				}
			})
		}
	}
}
