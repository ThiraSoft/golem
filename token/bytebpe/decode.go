package bytebpe

// Turning identifiers back into text.
//
// A normal piece gives its bytes back through the alphabet. A control piece
// gives nothing at all unless the caller asks to see it — which is what makes
// a transcript readable and a debug dump complete.

import "strings"

// Piece is the text of one identifier. special decides whether the control and
// unknown pieces are rendered or dropped.
func (v *Vocab) Piece(id int32, special bool) string {
	text := v.Text(id)
	if text == "" {
		return ""
	}
	switch v.Kind(id) {
	case Control, Unknown:
		if !special && !v.shown[id] {
			return ""
		}
		return text
	case UserDefined:
		// Written as it stands: these are the markers a template writes, and
		// they were never put through the alphabet.
		return text
	default:
		bytes, err := decodeBytes(text)
		if err != nil {
			// A normal piece that is not in the alphabet cannot be turned into
			// text at all. Load checks the whole vocabulary, so reaching here
			// means the file changed under us.
			return ""
		}
		return string(bytes)
	}
}

// Show makes Piece write these control pieces even when special is false.
// Qwen4's file declares its template markers (<tool_call>, <think>) as
// control pieces, where Qwen3's had them user-defined: dropped, the answer
// loses the markers the template reads calls and reasoning by. Only decoding
// changes; the encoder still reads them as plain text unless asked, so a
// message cannot forge a call. Texts the vocabulary lacks are ignored.
func (v *Vocab) Show(texts ...string) {
	if v.shown == nil {
		v.shown = make(map[int32]bool, len(texts))
	}
	for _, text := range texts {
		if id, ok := v.ID(text); ok {
			v.shown[id] = true
		}
	}
}

// Decode reconstructs the text of a sequence.
func (v *Vocab) Decode(ids []int32, special bool) string {
	var b strings.Builder
	for _, id := range ids {
		b.WriteString(v.Piece(id, special))
	}
	return b.String()
}
