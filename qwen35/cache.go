// Package qwen35 runs Qwen3.8 from a GGUF file, in Go, with no cgo. The file
// declares general.architecture = "qwen35" — llama.cpp's own models/qwen35.cpp
// does the same — and the package is named for what the file says rather than
// for what the model is called.
//
// What separates it from qwen: three blocks in four are gated delta nets, which
// keep a recurrent state rather than a ring of keys, and the checkpoint carries
// a sixty-fifth block that drafts the token after next. See mtp.go and
// speculate.go for that half.
//
// Positions here have three axes. The file declares rope.dimension_sections
// and llama.cpp turns this architecture with interleaved M-RoPE, so a token's
// angle comes from a time, a height and a width rather than from one number.
// Text sets the three to the same value and the rotation collapses into the
// ordinary one, which is why a scalar position served until a picture needed
// to hold several tokens at one time while the cache index went on rising.
// place.go holds the two apart, and nn.PrepareMulti is the rotation itself.
package qwen35

// BlockCache holds either a KV cache (a full-attention block) or the recurrent
// state of a gated delta net.
type BlockCache struct {
	// Full Attention KV cache
	Keys   []float32
	Values []float32
	// Qwen4 stores its selected attention rows in FP16.
	HalfKeys, HalfValues []uint16

	// Gated Delta Net recurrent states.
	//
	// ConvState is the causal convolution's window: SSMConvKernel-1 positions
	// of the convolution's own width, which is the queries, the keys and the
	// values laid end to end — SSMGroupCount*SSMStateSize*2 + SSMInnerSize.
	ConvState []float32
	// SSMState is one state matrix per head: SSMTimeStepRank of them, each
	// SSMStateSize by SSMStateSize — 48 of 128 by 128 on the 27B.
	SSMState []float32
}

type Cache struct {
	Blocks []BlockCache
	// used says a pass on the processor has written to the cache since it
	// was last cleared. A model on the card never writes here, and clearing
	// what nobody wrote is not free: a full attention's keys and values are
	// float32, four and a half gigabytes a conversation at 32768 positions on
	// the 27B, reserved and never touched until a clear writes every page.
	// golem-server holding two conversations sat at twenty-three gigabytes
	// resident and spent two seconds restarting a slot for exactly that.
	used bool
}

func NewCache(cfg *Config) *Cache {
	c := &Cache{
		Blocks: make([]BlockCache, len(cfg.Blocks)),
	}
	for i, bc := range cfg.Blocks {
		newBlockCacheInto(&c.Blocks[i], cfg, bc)
	}
	return c
}

func newBlockCache(cfg *Config, bc BlockConfig) *BlockCache {
	b := &BlockCache{}
	return newBlockCacheInto(b, cfg, bc)
}

func newBlockCacheInto(b *BlockCache, cfg *Config, bc BlockConfig) *BlockCache {
	if bc.Type == BlockFullAttn {
		b.Keys = make([]float32, cfg.MaxContext*bc.KVHeads*bc.HeadDim)
		b.Values = make([]float32, cfg.MaxContext*bc.KVHeads*bc.HeadDim)
		return b
	}
	convDim := bc.SSMGroupCount*bc.SSMStateSize*2 + bc.SSMInnerSize
	b.ConvState = make([]float32, (bc.SSMConvKernel-1)*convDim)
	b.SSMState = make([]float32, bc.SSMTimeStepRank*bc.SSMStateSize*bc.SSMStateSize)
	return b
}

func (c *Cache) Reset() {
	if !c.used {
		return
	}
	c.used = false
	for i := range c.Blocks {
		b := &c.Blocks[i]
		clear(b.Keys)
		clear(b.Values)
		clear(b.ConvState)
		clear(b.SSMState)
	}
}
