package studio

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/ThiraSoft/golem/engine"
	"github.com/ThiraSoft/golem/tensors"
)

// Status is what of an entry is on disk.
type Status struct {
	ID           string   `json:"id"`
	Present      bool     `json:"present"`
	Missing      []string `json:"missing,omitempty"` // dests
	MissingBytes int64    `json:"missing_bytes"`
	// Of the missing, what the Hugging Face cache holds: linked, not fetched.
	CachedFiles int   `json:"cached_files,omitempty"`
	CachedBytes int64 `json:"cached_bytes,omitempty"`
}

// Scan checks sizes only: hashing tens of gigabytes at every listing would
// take minutes. Verify hashes.
func Scan(root string, e Entry) Status {
	s := Status{ID: e.ID}
	for _, f := range e.Files {
		st, err := os.Stat(filepath.Join(root, filepath.FromSlash(f.Dest)))
		if err != nil || !st.Mode().IsRegular() || st.Size() != f.Size {
			s.Missing = append(s.Missing, f.Dest)
			s.MissingBytes += f.Size
		}
	}
	s.Present = len(s.Missing) == 0
	return s
}

// Verify hashes every file that has a catalogued hash and says how many
// it checked: none for a GGUF found on disk, which has no hash to match.
func Verify(root string, e Entry) (checked int, err error) {
	for _, f := range e.Files {
		if f.SHA256 == "" {
			continue
		}
		got, err := hashFile(filepath.Join(root, filepath.FromSlash(f.Dest)))
		if err != nil {
			return checked, fmt.Errorf("%s: %w", f.Dest, err)
		}
		if got != f.SHA256 {
			return checked, fmt.Errorf("%s: SHA-256 %s, catalogue says %s", f.Dest, got, f.SHA256)
		}
		checked++
	}
	return checked, nil
}

func hashFile(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// FoundGGUF lists the GGUFs under root/gguf that no entry of c names and
// that engine.Open takes, as chat entries with no download.
func FoundGGUF(root string, c *Catalog) []Entry {
	known := map[string]bool{}
	for _, e := range c.Entries {
		for _, f := range e.Files {
			known[f.Dest] = true
		}
	}
	paths, _ := filepath.Glob(filepath.Join(root, "gguf", "*.gguf"))
	sort.Strings(paths)
	var out []Entry
	for _, p := range paths {
		name := filepath.Base(p)
		dest := "gguf/" + name
		if known[dest] || strings.HasPrefix(name, ".") {
			continue
		}
		st, err := os.Stat(p)
		if err != nil || !st.Mode().IsRegular() {
			continue
		}
		arch := archOf(p)
		if !engine.Supports(arch) {
			continue
		}
		out = append(out, Entry{
			ID: "found:" + name, Family: "chat", Name: name,
			Args:    []string{"-model", "{dest:" + dest + "}", "-vulkan"},
			Options: []string{"context", "parallel"},
			Files:   []File{{Dest: dest, Size: st.Size()}},
			// Qwen4's experts come from the page cache, as the catalogue's do.
			PageCache: arch == "qwen4exp",
		})
	}
	return out
}

// readArch reads a GGUF's general.architecture; a test counts the calls.
var readArch = func(path string) (string, error) {
	g, err := tensors.OpenGGUF(path)
	if err != nil {
		return "", err
	}
	defer g.Close()
	return g.String("general.architecture")
}

type archKey struct {
	path  string
	size  int64
	mtime time.Time
}

// archs remembers the architecture of each file as long as it does not
// change, so that listing the models does not reopen them all.
var archs = struct {
	sync.Mutex
	m map[archKey]string
}{m: map[archKey]string{}}

// archOf is the architecture the GGUF at path names, "" for a file that is
// no GGUF.
func archOf(path string) string {
	st, err := os.Stat(path)
	if err != nil {
		return ""
	}
	k := archKey{path, st.Size(), st.ModTime()}
	archs.Lock()
	arch, ok := archs.m[k]
	archs.Unlock()
	if !ok {
		arch, _ = readArch(path)
		archs.Lock()
		archs.m[k] = arch
		archs.Unlock()
	}
	return arch
}
