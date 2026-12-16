package promptcache

import (
	"errors"
	"testing"
)

func TestReuse(t *testing.T) {
	var e Entry
	calls := 0
	encode := func() ([]float32, int, error) { calls++; return []float32{42}, 3, nil }
	for _, s := range []string{"", "", "cat", "cat"} {
		v, n, err := e.Get(s, encode)
		if err != nil || n != 3 || v[0] != 42 {
			t.Fatal(v, n, err)
		}
	}
	if calls != 2 {
		t.Fatal(calls)
	}
	_, _, err := e.Get("dog", func() ([]float32, int, error) { return nil, 0, errors.New("failed") })
	if err == nil {
		t.Fatal("missing error")
	}
	e.Get("dog", encode)
	if calls != 3 {
		t.Fatal("cached error")
	}
}
