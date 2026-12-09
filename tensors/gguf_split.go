package tensors

import (
	"fmt"
	"strings"
)

// OpenGGUFModel opens a standalone model or a numbered set starting with
// shard one. Tensor slices continue to reference their original mappings.
func OpenGGUFModel(path string) (*GGUF, error) {
	g, err := OpenGGUF(path)
	if err != nil {
		return nil, err
	}
	if _, ok := g.Meta["split.count"]; ok {
		if err := g.loadParts(path); err != nil {
			g.Close()
			return nil, err
		}
	}
	return g, nil
}

func (g *GGUF) loadParts(path string) error {
	count, err := g.Uint32("split.count")
	if err != nil || count == 0 || count > 99999 {
		return fmt.Errorf("%s: invalid split.count", path)
	}
	no, err := g.Uint32("split.no")
	if err != nil || no != 0 {
		return fmt.Errorf("%s: open the first GGUF shard", path)
	}
	total, err := g.Uint32("split.tensors.count")
	if err != nil {
		return err
	}
	if count > 1 {
		suffix := fmt.Sprintf("-00001-of-%05d.gguf", count)
		prefix, ok := strings.CutSuffix(path, suffix)
		if !ok {
			return fmt.Errorf("%s: expected suffix %s", path, suffix)
		}
		for i := uint32(1); i < count; i++ {
			name := fmt.Sprintf("%s-%05d-of-%05d.gguf", prefix, i+1, count)
			part, err := OpenGGUF(name)
			if err != nil {
				return err
			}
			g.parts = append(g.parts, part.m)
			index, e1 := part.Uint32("split.no")
			n, e2 := part.Uint32("split.count")
			nt, e3 := part.Uint32("split.tensors.count")
			if e1 != nil || e2 != nil || e3 != nil || index != i || n != count || nt != total {
				return fmt.Errorf("%s: inconsistent split metadata", name)
			}
			for key, t := range part.Tensors {
				if _, ok := g.Tensors[key]; ok {
					return fmt.Errorf("%s: duplicate tensor %q", name, key)
				}
				g.Tensors[key] = t
			}
		}
	}
	if uint64(len(g.Tensors)) != uint64(total) {
		return fmt.Errorf("%s: found %d tensors, expected %d", path, len(g.Tensors), total)
	}
	return nil
}
