package qwen35

import (
	"fmt"

	"github.com/ThiraSoft/golem/tensors"
)

// OpenMTP gives the model the prediction block it was published without,
// from a file of its own: Bonsai, a ternary Qwen3.8 27B, drafts with the
// block of Qwen3.8 27B that unsloth publishes apart
// (MTP/mtp-Qwen3.8-27B-*.gguf). Such a file is a qwen35 checkpoint of one
// block more than the trunk, holding only that block (and a head and
// embedding of its own, which are not read: the draft goes through the
// model's). The block reads the trunk's hidden state through its own norm
// and projection, so a ternary, rotated trunk takes a plain one.
//
// It comes before the card is set up, and a model that already carries a
// block refuses a second one rather than lose either without a word.
func (m *Model) OpenMTP(path string) error {
	if m.gpuPipe != nil {
		return fmt.Errorf("qwen35: the prediction block is opened before the card is set up")
	}
	if m.HasMTP() {
		return fmt.Errorf("qwen35: the model already carries a prediction block; %s would replace it", path)
	}
	g, err := tensors.OpenGGUF(path)
	if err != nil {
		return err
	}
	bc, err := m.mtpBlockConfig(g)
	if err != nil {
		g.Close()
		return fmt.Errorf("qwen35: %s: %w", path, err)
	}

	cfg := *m.Cfg
	cfg.Blocks = append(append([]BlockConfig(nil), m.Cfg.Blocks...), bc)
	cfg.NextN = 1
	w := *m.W
	w.Blocks = append(append([]BlockWeights(nil), m.W.Blocks...), BlockWeights{})
	w.MTP = MTPWeights{}
	loadBlock(g, len(cfg.Blocks)-1, bc, &cfg, &w.Blocks[len(cfg.Blocks)-1])
	loadMTP(g, &cfg, &w)
	if !w.MTP.HasMTP || w.MTP.EHProj.Data == nil {
		g.Close()
		return fmt.Errorf("qwen35: %s: the prediction block's weights are not all there", path)
	}

	*m.Cfg, *m.W = cfg, w
	// Every cache and scratch was sized for the trunk alone.
	m.cache = NewCache(m.Cfg)
	if len(m.caches) > 0 {
		for i := range m.caches {
			m.caches[i] = NewCache(m.Cfg)
		}
		m.cache = m.caches[m.slot]
	}
	m.scratch = NewScratch(m.Cfg)
	m.scratch.floatInputs = m.W.floatInputs()
	m.mtp = nil
	m.mtpFile = g
	return nil
}

// mtpBlockConfig is the configuration of the block g holds past the trunk,
// once g is shown to be the trunk's own: a qwen35 file of one prediction
// block, of the trunk's width and one block deeper.
func (m *Model) mtpBlockConfig(g *tensors.GGUF) (BlockConfig, error) {
	cfg, err := LoadConfig(g, m.Cfg.MaxContext)
	if err != nil {
		return BlockConfig{}, err
	}
	switch {
	case cfg.NextN != 1:
		return BlockConfig{}, fmt.Errorf("it declares %d prediction blocks, not one", cfg.NextN)
	case cfg.Dim != m.Cfg.Dim:
		return BlockConfig{}, fmt.Errorf("its width is %d, the model's %d", cfg.Dim, m.Cfg.Dim)
	case len(cfg.Blocks) != len(m.Cfg.Blocks)+1:
		return BlockConfig{}, fmt.Errorf("it counts %d blocks, where the model's %d and one prediction block make %d",
			len(cfg.Blocks), len(m.Cfg.Blocks), len(m.Cfg.Blocks)+1)
	}
	last := len(cfg.Blocks) - 1
	if _, ok := g.Tensors[fmt.Sprintf("blk.%d.nextn.eh_proj.weight", last)]; !ok {
		return BlockConfig{}, fmt.Errorf("it holds no prediction block (blk.%d.nextn)", last)
	}
	return cfg.Blocks[last], nil
}
