package speech

import (
	"crypto/sha256"
	"encoding/binary"
	"math"
)

// keptClones is how many cloned voices an engine keeps: a page speaking a
// reply sentence by sentence sends the same clip with each, and cloning it
// again for each costs more than the sentence.
const keptClones = 4

// clones keeps the last few voices cloned from clips, keyed by the clip's
// samples, the one used last kept longest.
type clones[V any] struct {
	max   int
	keys  [][32]byte // oldest first
	voice map[[32]byte]V
}

func newClones[V any](max int) *clones[V] {
	return &clones[V]{max: max, voice: map[[32]byte]V{}}
}

// get is the voice of clip, cloned by clone the first time.
func (c *clones[V]) get(clip []float32, clone func() (V, error)) (V, error) {
	h := sha256.New()
	var b [4]byte
	for _, s := range clip {
		binary.LittleEndian.PutUint32(b[:], math.Float32bits(s))
		h.Write(b[:])
	}
	var k [32]byte
	h.Sum(k[:0])
	if v, ok := c.voice[k]; ok {
		c.touch(k)
		return v, nil
	}
	v, err := clone()
	if err != nil {
		return v, err
	}
	if len(c.keys) == c.max {
		delete(c.voice, c.keys[0])
		c.keys = c.keys[1:]
	}
	c.voice[k] = v
	c.keys = append(c.keys, k)
	return v, nil
}

// touch makes k the newest.
func (c *clones[V]) touch(k [32]byte) {
	for i, x := range c.keys {
		if x == k {
			c.keys = append(append(c.keys[:i:i], c.keys[i+1:]...), k)
			return
		}
	}
}
