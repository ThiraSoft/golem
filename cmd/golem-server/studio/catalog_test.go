package studio

import (
	"reflect"
	"strings"
	"testing"
)

func TestEmbeddedCatalogValid(t *testing.T) {
	c := Embedded()
	families := map[string]int{}
	for _, e := range c.Entries {
		families[e.Family]++
	}
	if families["chat"] == 0 || families["image"] == 0 {
		t.Fatalf("families %v: want at least one chat and one image entry", families)
	}
}

const goodURL = "https://huggingface.co/owner/repo/resolve/0123456789abcdef0123456789abcdef01234567/file.gguf"
const goodHash = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"

func entryJSON(id, family, url, dest, size, hash, args string) string {
	return `{"id":"` + id + `","family":"` + family + `","name":"n","args":` + args +
		`,"files":[{"url":"` + url + `","dest":"` + dest + `","size":` + size + `,"sha256":"` + hash + `"}]}`
}

func TestLoadRefuses(t *testing.T) {
	good := entryJSON("a", "chat", goodURL, "gguf/a.gguf", "10", goodHash, `["-model","{dest:gguf/a.gguf}"]`)
	if _, err := Load([]byte(`{"entries":[` + good + `]}`)); err != nil {
		t.Fatalf("a valid entry refused: %v", err)
	}
	for name, e := range map[string]string{
		"duplicate": good + "," + good,
		"family":    entryJSON("a", "poetry", goodURL, "gguf/a.gguf", "10", goodHash, `["-x"]`),
		"dotdot":    entryJSON("a", "chat", goodURL, "../x", "10", goodHash, `["-x"]`),
		"absolute":  entryJSON("a", "chat", goodURL, "/abs", "10", goodHash, `["-x"]`),
		"unpinned":  entryJSON("a", "chat", "https://huggingface.co/owner/repo/resolve/main/f", "gguf/a.gguf", "10", goodHash, `["-x"]`),
		"size":      entryJSON("a", "chat", goodURL, "gguf/a.gguf", "0", goodHash, `["-x"]`),
		"hash":      entryJSON("a", "chat", goodURL, "gguf/a.gguf", "10", "abc", `["-x"]`),
		"args":      entryJSON("a", "chat", goodURL, "gguf/a.gguf", "10", goodHash, `[]`),
	} {
		_, err := Load([]byte(`{"entries":[` + e + `]}`))
		if err == nil {
			t.Errorf("%s: accepted", name)
		} else if !strings.Contains(err.Error(), `"a"`) {
			t.Errorf("%s: error %q does not name the entry", name, err)
		}
	}
}

func TestCommand(t *testing.T) {
	e := Entry{Args: []string{"-krea2", "{root}", "-krea2-keep"}}
	if got, want := e.Command("/m", Overrides{}), []string{"-krea2", "/m", "-krea2-keep"}; !reflect.DeepEqual(got, want) {
		t.Errorf("got %q want %q", got, want)
	}
	e = Entry{Args: []string{"-model", "{dest:gguf/a.gguf}", "-vulkan"}}
	if got, want := e.Command("/m", Overrides{NoVulkan: true}), []string{"-model", "/m/gguf/a.gguf"}; !reflect.DeepEqual(got, want) {
		t.Errorf("got %q want %q", got, want)
	}
	e = Entry{Args: []string{"-model", "x"}, Options: []string{"context"}}
	got := e.Command("/m", Overrides{Context: 8192, Parallel: 4})
	if want := []string{"-model", "x", "-context", "8192"}; !reflect.DeepEqual(got, want) {
		t.Errorf("got %q want %q", got, want)
	}
}
