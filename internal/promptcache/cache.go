// Package promptcache keeps one immutable host-side encoding per prompt slot.
package promptcache

type Entry struct {
	text   string
	values []float32
	tokens int
	valid  bool
}

// Get is used by a single pipeline, serialized like the encoder itself.
func (e *Entry) Get(text string, encode func() ([]float32, int, error)) ([]float32, int, error) {
	if e.valid && text == e.text {
		return e.values, e.tokens, nil
	}
	v, n, err := encode()
	if err == nil {
		*e = Entry{text, v, n, true}
	}
	return v, n, err
}
