package studio

import (
	"context"
	"path/filepath"
	"slices"
	"testing"
)

// A model that lives in the page cache gets the pages of the models put away;
// another model drops nothing, and a file both read stays.
func TestMakeRoom(t *testing.T) {
	var dropped []string
	old := dropPages
	dropPages = func(p string) { dropped = append(dropped, filepath.Base(p)) }
	t.Cleanup(func() { dropPages = old })

	s := newFakeSupervisor(t)
	load := func(id string, pageCache bool, files ...string) {
		t.Helper()
		e := fakeEntry(t, id)
		e.PageCache = pageCache
		for _, f := range files {
			e.Files = append(e.Files, File{Dest: f})
		}
		// As a member, the way a group carries its files.
		g := Entry{ID: id, Family: "group", Args: e.Args, Members: []Entry{e}}
		if err := s.Load(context.Background(), g); err != nil {
			t.Fatal(err)
		}
	}
	load("a", false, "a.gguf", "shared.gguf")
	load("b", false, "b.gguf")
	if len(dropped) != 0 {
		t.Fatalf("dropped %v for a model that did not ask", dropped)
	}
	load("big", true, "big.gguf", "shared.gguf")
	slices.Sort(dropped)
	if !slices.Equal(dropped, []string{"a.gguf", "b.gguf"}) {
		t.Fatalf("dropped %v", dropped)
	}
	dropped = nil
	load("a", false, "a.gguf")
	load("big", true, "big.gguf")
	slices.Sort(dropped)
	if !slices.Equal(dropped, []string{"a.gguf", "shared.gguf"}) {
		t.Fatalf("dropped %v the second time", dropped)
	}
}

func TestQwen4WantsThePageCache(t *testing.T) {
	e, ok := Embedded().Find("qwen4-35b")
	if !ok || !e.PageCache {
		t.Fatalf("qwen4-35b: found %v, page cache %v", ok, e.PageCache)
	}
}
