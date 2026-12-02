package ugm

// The same vocabulary read out of SentencePiece's own model file instead of a
// GGUF: umT5's, which ComfyUI's text encoder checkpoint carries as a tensor of
// bytes (spiece_model). The file is a protobuf message; four of its fields
// are wanted, and protobuf reads without a library.

import (
	"encoding/binary"
	"fmt"
	"math"
	"sort"
)

// FromModel reads a SentencePiece unigram model (a tokenizer.model file's
// bytes): its pieces, scores and types, and its normalizer's character map
// and flags. EOS is appended, as T5's tokenizers do; there is no BOS.
func FromModel(data []byte) (*Tokenizer, error) {
	t := &Tokenizer{
		BOS: -1, EOS: 1, Unknown: 2,
		addBOS: false, addEOS: true,
		addSpacePrefix: true, removeExtraSpaces: true, escapeSpaces: true,
	}
	var charsmap []byte
	r := pbReader{data: data}
	for !r.done() {
		num, v, block, err := r.field()
		if err != nil {
			return nil, fmt.Errorf("ugm: model: %w", err)
		}
		switch num {
		case 1: // a piece
			var text string
			score, kind := float32(0), int32(typeNormal)
			p := pbReader{data: block}
			for !p.done() {
				n, pv, pb, err := p.field()
				if err != nil {
					return nil, fmt.Errorf("ugm: model piece: %w", err)
				}
				switch n {
				case 1:
					text = string(pb)
				case 2:
					score = math.Float32frombits(uint32(pv))
				case 3:
					kind = int32(pv)
				}
			}
			t.pieces = append(t.pieces, text)
			t.scores = append(t.scores, score)
			t.types = append(t.types, kind)
		case 3: // normalizer_spec
			p := pbReader{data: block}
			for !p.done() {
				n, pv, pb, err := p.field()
				if err != nil {
					return nil, fmt.Errorf("ugm: model normalizer: %w", err)
				}
				switch n {
				case 2:
					charsmap = pb
				case 3:
					t.addSpacePrefix = pv != 0
				case 4:
					t.removeExtraSpaces = pv != 0
				case 5:
					t.escapeSpaces = pv != 0
				}
			}
		}
		_ = v
	}
	if len(t.pieces) == 0 {
		return nil, fmt.Errorf("ugm: model has no pieces")
	}
	if len(charsmap) > 0 {
		var err error
		if t.charsmap, err = parseCharsmap(charsmap); err != nil {
			return nil, err
		}
	}
	minScore := math.Inf(1)
	for i, p := range t.pieces {
		switch t.types[i] {
		case typeNormal:
			minScore = math.Min(minScore, float64(t.scores[i]))
			t.trie.insert(p, i)
		case typeUserDefined:
			t.trie.insert(p, i)
			t.userDefined.insert(p, i)
		case typeUnused:
			t.trie.insert(p, i)
		}
		switch t.types[i] {
		case typeControl, typeUnknown, typeUserDefined:
			if p != "" {
				t.special = append(t.special, i)
			}
		}
	}
	t.unknownScore = minScore - 10
	sort.SliceStable(t.special, func(a, b int) bool {
		return len(t.pieces[t.special[a]]) > len(t.pieces[t.special[b]])
	})
	return t, nil
}

// pbReader walks a protobuf message a field at a time.
type pbReader struct {
	data []byte
	pos  int
}

func (r *pbReader) done() bool { return r.pos >= len(r.data) }

func (r *pbReader) field() (int, uint64, []byte, error) {
	key, n := binary.Uvarint(r.data[r.pos:])
	if n <= 0 {
		return 0, 0, nil, fmt.Errorf("unreadable key at %d", r.pos)
	}
	r.pos += n
	num := int(key >> 3)
	switch key & 7 {
	case 0:
		v, n := binary.Uvarint(r.data[r.pos:])
		if n <= 0 {
			return 0, 0, nil, fmt.Errorf("unreadable varint at %d", r.pos)
		}
		r.pos += n
		return num, v, nil, nil
	case 1:
		if r.pos+8 > len(r.data) {
			return 0, 0, nil, fmt.Errorf("truncated fixed64 at %d", r.pos)
		}
		v := binary.LittleEndian.Uint64(r.data[r.pos:])
		r.pos += 8
		return num, v, nil, nil
	case 2:
		size, n := binary.Uvarint(r.data[r.pos:])
		if n <= 0 || r.pos+n+int(size) > len(r.data) {
			return 0, 0, nil, fmt.Errorf("unreadable block at %d", r.pos)
		}
		r.pos += n
		b := r.data[r.pos : r.pos+int(size)]
		r.pos += int(size)
		return num, 0, b, nil
	case 5:
		if r.pos+4 > len(r.data) {
			return 0, 0, nil, fmt.Errorf("truncated fixed32 at %d", r.pos)
		}
		v := binary.LittleEndian.Uint32(r.data[r.pos:])
		r.pos += 4
		return num, uint64(v), nil, nil
	}
	return 0, 0, nil, fmt.Errorf("unsupported wire type %d", key&7)
}
