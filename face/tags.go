package face

import (
	"strings"
	"unicode/utf8"
)

// A model can say itself what it feels: it puts a tag such as [joy] before
// each sentence. It knows the whole conversation, where the embeddings see
// one sentence alone, so its tag is read first and the embeddings only fill
// in for a sentence without one. The tags are never shown nor spoken.

// maxTag is the most a tag can hold, brackets included: past it, an open
// bracket is ordinary text.
const maxTag = 24

// Instructions is what a system prompt tells a model about the tags.
func Instructions() string {
	names := make([]string, len(Emotions))
	for i, e := range Emotions {
		names[i] = "[" + e.Name + "]"
	}
	return "## Your face\n\n" +
		"Begin each sentence with a tag in square brackets naming the emotion you say it with, " +
		"taken from this list and nowhere else: " + strings.Join(names, ", ") + ". " +
		"For example: \"[amusement] You really believe that? [tenderness] I'm only teasing, come here.\" " +
		"The tags are neither read aloud nor shown: they only set the expression on your face. " +
		"Pick the one that fits what you truly feel as you say the sentence, given the whole conversation. " +
		"Write nothing else in square brackets."
}

// Tag takes the tags out of a sentence. It returns the index in Emotions of
// the first one it knows, or -1, and the sentence without any tag.
func Tag(sentence string) (int, string) {
	found := -1
	var out strings.Builder
	rest := sentence
	for {
		open := strings.IndexByte(rest, '[')
		if open < 0 {
			break
		}
		end := strings.IndexByte(rest[open:], ']')
		if end < 0 || end+1 > maxTag {
			out.WriteString(rest[:open+1])
			rest = rest[open+1:]
			continue
		}
		out.WriteString(rest[:open])
		if i := Lookup(rest[open+1 : open+end]); found < 0 {
			found = i
		}
		rest = strings.TrimLeft(rest[open+end+1:], " ")
	}
	out.WriteString(rest)
	return found, strings.Join(strings.Fields(out.String()), " ")
}

// Lookup finds an emotion by its name or its label, whatever the case: its
// index in Emotions, or -1.
func Lookup(tag string) int {
	tag = strings.ToLower(strings.TrimSpace(tag))
	for i, e := range Emotions {
		if tag == e.Name || (e.Label != "" && tag == e.Label) {
			return i
		}
	}
	return -1
}

// Tagged is the mood a tag says: mostly its emotion, clear enough to take the
// face at once, the model having weighed the conversation already.
func Tagged(i int) Mood {
	m := neutral()
	if Emotions[i].Label == "" {
		return m
	}
	for j := range m {
		m[j] *= 0.2
	}
	m[i] = 0.8
	return m
}

// Stripper takes the tags out of text that streams in, a tag possibly cut
// across two pieces.
type Stripper struct {
	held string // an open bracket and what followed, until it closes
	last rune   // the last character let through
}

// Push returns what of text can be shown now.
func (s *Stripper) Push(text string) string {
	var out strings.Builder
	for _, r := range text {
		switch {
		case s.held != "":
			s.held += string(r)
			if r == ']' {
				s.held = ""
				continue
			}
			if len(s.held) > maxTag {
				s.emit(&out, s.held)
				s.held = ""
			}
		case r == '[':
			s.held = "["
		case r == ' ' && (s.last == 0 || s.last == ' ' || s.last == '\n'):
			// the space after a tag, or before one
		default:
			s.emit(&out, string(r))
		}
	}
	return out.String()
}

// Flush returns what was held back once the text is complete.
func (s *Stripper) Flush() string {
	h := s.held
	s.held = ""
	return h
}

func (s *Stripper) emit(out *strings.Builder, text string) {
	out.WriteString(text)
	s.last, _ = utf8.DecodeLastRuneInString(text)
}
