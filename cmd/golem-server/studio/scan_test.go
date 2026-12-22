package studio

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/ThiraSoft/golem/tensors"
)

func writeSized(t *testing.T, path string, n int) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, make([]byte, n), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestScanPresentMissingWrongSize(t *testing.T) {
	root := t.TempDir()
	e := Entry{ID: "x", Files: []File{{Dest: "a/ok", Size: 4}, {Dest: "a/absent", Size: 7}, {Dest: "short", Size: 9}}}
	writeSized(t, filepath.Join(root, "a/ok"), 4)
	writeSized(t, filepath.Join(root, "short"), 3)
	s := Scan(root, e)
	if s.Present || s.ID != "x" || len(s.Missing) != 2 || s.Missing[0] != "a/absent" || s.Missing[1] != "short" || s.MissingBytes != 16 {
		t.Fatalf("%+v", s)
	}
	writeSized(t, filepath.Join(root, "a/absent"), 7)
	writeSized(t, filepath.Join(root, "short"), 9)
	if s := Scan(root, e); !s.Present || len(s.Missing) != 0 || s.MissingBytes != 0 {
		t.Fatalf("all there: %+v", s)
	}
}

func TestVerifyNamesBadFile(t *testing.T) {
	root := t.TempDir()
	writeSized(t, filepath.Join(root, "good"), 3)
	writeSized(t, filepath.Join(root, "bad"), 3)
	zeros3 := "709e80c88487a2411e1ee4dfb9f22a861492d20c4765150c0c794abd70f8147c" // sha256 of three zero bytes
	e := Entry{Files: []File{{Dest: "good", Size: 3, SHA256: zeros3}, {Dest: "bad", Size: 3, SHA256: strings.Repeat("0", 64)}}}
	_, err := Verify(root, e)
	if err == nil || !strings.Contains(err.Error(), "bad") {
		t.Fatalf("err %v", err)
	}
	e.Files = e.Files[:1]
	if n, err := Verify(root, e); err != nil || n != 1 {
		t.Fatal(n, err)
	}
}

func TestFoundGGUF(t *testing.T) {
	root := t.TempDir()
	c := &Catalog{Entries: []Entry{{ID: "known", Files: []File{{Dest: "gguf/known.gguf", Size: 1}}}}}
	if err := os.MkdirAll(filepath.Join(root, "gguf"), 0o755); err != nil {
		t.Fatal(err)
	}
	for name, arch := range map[string]string{"known.gguf": "qwen3", "mine.gguf": "qwen3", "zbig-00001-of-00002.gguf": "qwen4exp", "proj.gguf": "clip"} {
		if err := tensors.WriteGGUF(filepath.Join(root, "gguf", name), map[string]any{"general.architecture": arch}, nil); err != nil {
			t.Fatal(err)
		}
	}
	writeSized(t, filepath.Join(root, "gguf", "garbage.gguf"), 10)
	found := FoundGGUF(root, c)
	if len(found) != 2 {
		t.Fatalf("found %+v", found)
	}
	f := found[0]
	if big := found[1]; f.PageCache || !big.PageCache {
		t.Fatalf("page cache: %v for qwen3, %v for qwen4exp", f.PageCache, big.PageCache)
	}
	s := NewSupervisor("", root, Overrides{}, nil)
	files, pageCache := s.filesOf(found[1])
	want := filepath.Join(root, "gguf", "zbig-00002-of-00002.gguf")
	if !pageCache || len(files) != 2 || files[1] != want {
		t.Fatalf("files %v, page cache %v", files, pageCache)
	}
	if f.Family != "chat" || f.Name != "mine.gguf" || f.ID != "found:mine.gguf" || len(f.Files) != 1 || f.Files[0].Dest != "gguf/mine.gguf" {
		t.Fatalf("%+v", f)
	}
	if got := strings.Join(f.Command("/m", Overrides{}), " "); got != "-model /m/gguf/mine.gguf -vulkan" {
		t.Fatalf("command %q", got)
	}
	if !Scan(root, f).Present {
		t.Fatal("a found file is not present")
	}
}

// A GGUF's header is read once while the file does not change: listing the
// models every two seconds must not reopen every file.
func TestFoundGGUFReadsHeaderOnce(t *testing.T) {
	root := t.TempDir()
	if err := os.MkdirAll(filepath.Join(root, "gguf"), 0o755); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(root, "gguf", "m.gguf")
	if err := tensors.WriteGGUF(path, map[string]any{"general.architecture": "qwen3"}, nil); err != nil {
		t.Fatal(err)
	}
	opens := 0
	old := readArch
	readArch = func(p string) (string, error) { opens++; return old(p) }
	defer func() { readArch = old }()
	for i := 0; i < 3; i++ {
		if n := len(FoundGGUF(root, &Catalog{})); n != 1 {
			t.Fatalf("found %d", n)
		}
	}
	if opens != 1 {
		t.Fatalf("header read %d times", opens)
	}
	// A rewritten file is read again.
	future := time.Now().Add(time.Hour)
	os.Chtimes(path, future, future)
	FoundGGUF(root, &Catalog{})
	if opens != 2 {
		t.Fatalf("a changed file was not read again (%d)", opens)
	}
}
