package studio

import (
	"reflect"
	"slices"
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

// The speech tab draws its controls from these fields: an entry that can
// neither name a voice nor clone one would draw nothing usable.
func TestEmbeddedSpeechEntries(t *testing.T) {
	want := map[string]bool{"pocket-tts-fr": false, "pocket-tts-fr-clone": true, "pocket-tts-en": false,
		"pocket-tts-en-clone": true, "pocket-tts-es": false, "pocket-tts-es-clone": true, "qwen3-tts": true}
	for _, e := range Embedded().Entries {
		if e.Family != "speech" {
			continue
		}
		clone, ok := want[e.ID]
		if !ok {
			t.Errorf("unexpected speech entry %q", e.ID)
			continue
		}
		delete(want, e.ID)
		if e.Clone != clone || len(e.Languages) == 0 {
			t.Errorf("%s: clone %v, languages %v", e.ID, e.Clone, e.Languages)
		}
		if e.Clone && e.ClipSeconds[0] != 5 {
			t.Errorf("%s: clip seconds %v", e.ID, e.ClipSeconds)
		}
		if !e.Clone && (len(e.Voices) == 0 || e.DefaultVoice == "") {
			t.Errorf("%s: no voice to speak with", e.ID)
		}
		// The voice the page shows as the default is the one the child
		// takes for a request that names none.
		if i := slices.Index(e.Args, "-tts-voice"); e.DefaultVoice != "" && (i < 0 || i+1 >= len(e.Args) || e.Args[i+1] != e.DefaultVoice) {
			t.Errorf("%s: default voice %q not passed to the child: %v", e.ID, e.DefaultVoice, e.Args)
		}
		if e.ID == "qwen3-tts" && (!e.NeedsVoiceText || e.Args[len(e.Args)-1] != "-vulkan") {
			t.Errorf("qwen3-tts: %+v", e)
		}
	}
	for id := range want {
		t.Errorf("missing speech entry %q", id)
	}
}

func TestBonsaiEntry(t *testing.T) {
	e, ok := Embedded().Find("bonsai-2-27b")
	if !ok {
		t.Fatal("no bonsai-2-27b")
	}
	args := strings.Join(e.Args, " ")
	if e.Family != "chat" || len(e.Files) != 3 || !strings.Contains(args, "-assistant {dest:") || !strings.Contains(args, "-mmproj {dest:") {
		t.Fatalf("%+v", e)
	}
}
