package studio

import (
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"testing"
)

const hfRev = "0123456789abcdef0123456789abcdef01234567"

func sumOf(b []byte) string {
	s := sha256.Sum256(b)
	return hex.EncodeToString(s[:])
}

// hfFile lays a file out as Hugging Face's cache does: the content in
// blobs/<name>, and snapshots/<rev>/<path> a relative link to it. name is the
// SHA-256 for a large file, the git hash for a small one.
func hfFile(t *testing.T, cache, repo, path, name string, body []byte) {
	t.Helper()
	dir := filepath.Join(cache, "models--"+repo)
	blob := filepath.Join(dir, "blobs", name)
	snap := filepath.Join(dir, "snapshots", hfRev, filepath.FromSlash(path))
	for _, d := range []string{filepath.Dir(blob), filepath.Dir(snap)} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(blob, body, 0o644); err != nil {
		t.Fatal(err)
	}
	rel, _ := filepath.Rel(filepath.Dir(snap), blob)
	if err := os.Symlink(rel, snap); err != nil {
		t.Fatal(err)
	}
}

func hfURL(repo, path string) string {
	return "https://huggingface.co/" + repo + "/resolve/" + hfRev + "/" + path
}

// repo is "owner--name" in the cache and "owner/name" in a URL.
func TestCachedFileByBlob(t *testing.T) {
	cache, body := t.TempDir(), randomBody(4096)
	hfFile(t, cache, "o--r", "big.safetensors", sumOf(body), body)
	f := File{URL: hfURL("o/r", "big.safetensors"), Dest: "models/big.safetensors", Size: 4096, SHA256: sumOf(body)}
	got, ok := CachedFile(cache, f)
	want := filepath.Join(cache, "models--o--r", "blobs", sumOf(body))
	if !ok || got != want {
		t.Fatalf("got %q %v, want %q", got, ok, want)
	}
}

// A small file's blob is named by its git hash: only its content says
// whether it is the catalogue's.
func TestCachedFileSmallSnapshotHashed(t *testing.T) {
	cache, body := t.TempDir(), []byte(`{"a": 1}`)
	hfFile(t, cache, "o--r", "sub/config.json", "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b", body)
	f := File{URL: hfURL("o/r", "sub/config.json"), Dest: "hf/o/r/sub/config.json", Size: int64(len(body)), SHA256: sumOf(body)}
	got, ok := CachedFile(cache, f)
	if !ok || filepath.Base(got) != "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b" || !filepath.IsAbs(got) {
		t.Fatalf("got %q %v, want the blob's absolute path", got, ok)
	}
}

func TestCachedFileWrongHashRefused(t *testing.T) {
	cache, body := t.TempDir(), []byte(`{"a": 1}`)
	hfFile(t, cache, "o--r", "config.json", "deadbeef", body)
	f := File{URL: hfURL("o/r", "config.json"), Dest: "c.json", Size: int64(len(body)), SHA256: sumOf([]byte(`{"a": 2}`))}
	if got, ok := CachedFile(cache, f); ok {
		t.Fatalf("a file of another content was taken: %q", got)
	}
}

// Past 64 MiB a snapshot file is not hashed (a listing would read
// gigabytes): only a blob named by the hash is taken.
func TestCachedFileLargeSnapshotNotHashed(t *testing.T) {
	cache := t.TempDir()
	const size = 64<<20 + 1
	dir := filepath.Join(cache, "models--o--r")
	blob := filepath.Join(dir, "blobs", "gitname")
	snap := filepath.Join(dir, "snapshots", hfRev, "big.bin")
	os.MkdirAll(filepath.Dir(blob), 0o755)
	os.MkdirAll(filepath.Dir(snap), 0o755)
	fh, err := os.Create(blob)
	if err != nil {
		t.Fatal(err)
	}
	fh.Truncate(size)
	fh.Close()
	os.Symlink("../../blobs/gitname", snap)
	zeros := sha256.New()
	buf := make([]byte, 1<<20)
	for n := int64(0); n < size; n += int64(len(buf)) {
		zeros.Write(buf[:min(int64(len(buf)), size-n)])
	}
	f := File{URL: hfURL("o/r", "big.bin"), Dest: "big.bin", Size: size, SHA256: hex.EncodeToString(zeros.Sum(nil))}
	if got, ok := CachedFile(cache, f); ok {
		t.Fatalf("a large file was taken without its blob: %q", got)
	}
}

func TestCachedFileNotHF(t *testing.T) {
	cache, body := t.TempDir(), randomBody(64)
	hfFile(t, cache, "o--r", "f", sumOf(body), body)
	f := File{URL: "https://github.com/o/r/raw/" + hfRev + "/f", Dest: "f", Size: 64, SHA256: sumOf(body)}
	if _, ok := CachedFile(cache, f); ok {
		t.Fatal("a GitHub file was looked up in the Hugging Face cache")
	}
	if _, ok := CachedFile("", File{URL: hfURL("o/r", "f"), Size: 64, SHA256: sumOf(body)}); ok {
		t.Fatal("no cache, yet found")
	}
}

func TestHFCacheDirOrder(t *testing.T) {
	home := t.TempDir()
	hub := filepath.Join(home, "hfhome", "hub")
	def := filepath.Join(home, ".cache", "huggingface", "hub")
	os.MkdirAll(hub, 0o755)
	os.MkdirAll(def, 0o755)
	env := map[string]string{"HF_HUB_CACHE": filepath.Join(home, "missing"), "HF_HOME": filepath.Join(home, "hfhome")}
	get := func(k string) string { return env[k] }
	if got := HFCacheDir(get, home); got != hub {
		t.Fatalf("got %q, want HF_HOME/hub (HF_HUB_CACHE does not exist)", got)
	}
	env = map[string]string{}
	if got := HFCacheDir(get, home); got != def {
		t.Fatalf("got %q, want the default", got)
	}
	if got := HFCacheDir(get, filepath.Join(home, "nobody")); got != "" {
		t.Fatalf("got %q, want none", got)
	}
}

func TestLinkMakesSymlinkInsideRoot(t *testing.T) {
	root, target := t.TempDir(), filepath.Join(t.TempDir(), "blob")
	os.WriteFile(target, []byte("x"), 0o644)
	if err := Link(root, File{Dest: "models/a/f"}, target); err != nil {
		t.Fatal(err)
	}
	if got, err := os.Readlink(filepath.Join(root, "models", "a", "f")); err != nil || got != target {
		t.Fatalf("link %q %v", got, err)
	}
	if err := Link(root, File{Dest: "../x"}, target); err == nil {
		t.Fatal("a dest outside the root was linked")
	}
}

// The cache was emptied: the link is broken, the entry absent, and the next
// link replaces it.
func TestLinkReplacesBrokenLink(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	os.Symlink(filepath.Join(dir, "gone"), filepath.Join(root, "f"))
	target := filepath.Join(dir, "blob")
	os.WriteFile(target, []byte("x"), 0o644)
	if err := Link(root, File{Dest: "f"}, target); err != nil {
		t.Fatal(err)
	}
	if got, _ := os.Readlink(filepath.Join(root, "f")); got != target {
		t.Fatalf("link %q", got)
	}
}

// Two entries share a file: the second link finds the first.
func TestLinkTwiceIsFine(t *testing.T) {
	root, target := t.TempDir(), filepath.Join(t.TempDir(), "blob")
	os.WriteFile(target, []byte("x"), 0o644)
	for i := 0; i < 2; i++ {
		if err := Link(root, File{Dest: "f"}, target); err != nil {
			t.Fatalf("link %d: %v", i, err)
		}
	}
}

func TestLinkRefusesRegularFile(t *testing.T) {
	root, target := t.TempDir(), filepath.Join(t.TempDir(), "blob")
	os.WriteFile(target, []byte("x"), 0o644)
	os.WriteFile(filepath.Join(root, "f"), []byte("mine"), 0o644)
	if err := Link(root, File{Dest: "f"}, target); err == nil {
		t.Fatal("a file of the user's was replaced by a link")
	}
	if b, _ := os.ReadFile(filepath.Join(root, "f")); string(b) != "mine" {
		t.Fatal("the user's file changed")
	}
}

func TestScanBrokenLinkAbsent(t *testing.T) {
	root := t.TempDir()
	os.Symlink(filepath.Join(t.TempDir(), "gone"), filepath.Join(root, "f"))
	if Scan(root, Entry{ID: "a", Files: []File{{Dest: "f", Size: 1}}}).Present {
		t.Fatal("a broken link reads present")
	}
}

func TestCacheStatusCounts(t *testing.T) {
	cache, root, body := t.TempDir(), t.TempDir(), randomBody(100)
	hfFile(t, cache, "o--r", "a", sumOf(body), body)
	e := Entry{ID: "e", Files: []File{
		{URL: hfURL("o/r", "a"), Dest: "a", Size: 100, SHA256: sumOf(body)},
		{URL: hfURL("o/r", "b"), Dest: "b", Size: 50, SHA256: sumOf([]byte("b"))},
	}}
	s := Scan(root, e)
	CacheStatus(cache, root, e, &s)
	if s.CachedFiles != 1 || s.CachedBytes != 100 {
		t.Fatalf("cached %d files, %d bytes", s.CachedFiles, s.CachedBytes)
	}
}
