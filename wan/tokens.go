package wan

// The prompt's tokens: umT5's SentencePiece vocabulary, which the encoder's
// checkpoint carries as a tensor of bytes (spiece_model), read the way
// ComfyUI's UMT5XXlTokenizer reads it: no start token, the end token, then
// pads up to 512.

import (
	"fmt"

	"github.com/ThiraSoft/golem/tensors"
	"github.com/ThiraSoft/golem/token/ugm"
)

// TextLen is what a prompt is padded to (UMT5XXlTokenizer's min_length): the
// DiT's cross attention always sees 512 tokens, zeros past the prompt's.
const TextLen = 512

// Tokenizer turns a prompt into umT5's ids.
type Tokenizer struct{ t *ugm.Tokenizer }

// OpenTokenizer reads the vocabulary out of the text encoder's checkpoint.
func OpenTokenizer(encoderPath string) (*Tokenizer, error) {
	m, err := tensors.Open(encoderPath)
	if err != nil {
		return nil, fmt.Errorf("wan: %s: %w", encoderPath, err)
	}
	defer m.Close()
	t, err := m.Get("spiece_model")
	if err != nil {
		return nil, fmt.Errorf("wan: %s carries no tokenizer: %w", encoderPath, err)
	}
	u, err := ugm.FromModel(append([]byte(nil), t.Raw...))
	if err != nil {
		return nil, fmt.Errorf("wan: %s: %w", encoderPath, err)
	}
	return &Tokenizer{u}, nil
}

// Encode is the prompt's ids, the end token last, at most TextLen of them.
func (k *Tokenizer) Encode(text string) []int32 {
	ids := k.t.Encode(text, true, false)
	if len(ids) > TextLen {
		ids = append(ids[:TextLen-1:TextLen-1], ids[len(ids)-1])
	}
	return ids
}
