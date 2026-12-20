package studio

// A model already in the local Hugging Face cache is not fetched again: the
// download links it into the models root. A link is made only to content
// known to be the catalogue's. Large files are stored in the cache under
// their SHA-256, so the name proves it; small ones under their git hash, so
// they are hashed, which a 64 MiB cap keeps cheap. The cache is only read.

import (
	"errors"
	"fmt"
	"io/fs"
	"net/url"
	"os"
	"path/filepath"
	"strings"
)

// maxHashedFromCache bounds what a listing hashes to recognise a small file.
const maxHashedFromCache = 64 << 20

// HFCacheDir is the Hugging Face hub cache, as the hub library finds it:
// HF_HUB_CACHE, HF_HOME/hub, XDG_CACHE_HOME/huggingface/hub, then
// ~/.cache/huggingface/hub. The first that exists; "" when none does.
func HFCacheDir(getenv func(string) string, home string) string {
	var tries []string
	if d := getenv("HF_HUB_CACHE"); d != "" {
		tries = append(tries, d)
	}
	if d := getenv("HF_HOME"); d != "" {
		tries = append(tries, filepath.Join(d, "hub"))
	}
	if d := getenv("XDG_CACHE_HOME"); filepath.IsAbs(d) {
		tries = append(tries, filepath.Join(d, "huggingface", "hub"))
	}
	if home != "" {
		tries = append(tries, filepath.Join(home, ".cache", "huggingface", "hub"))
	}
	for _, d := range tries {
		if st, err := os.Stat(d); err == nil && st.IsDir() {
			return d
		}
	}
	return ""
}

// hfLocation splits https://huggingface.co/<owner>/<repo>/resolve/<rev>/<path>.
func hfLocation(raw string) (repo, path string, ok bool) {
	u, err := url.Parse(raw)
	if err != nil || u.Scheme != "https" || u.Host != "huggingface.co" {
		return "", "", false
	}
	parts := strings.SplitN(strings.TrimPrefix(u.Path, "/"), "/", 5)
	if len(parts) != 5 || parts[2] != "resolve" || parts[4] == "" {
		return "", "", false
	}
	return parts[0] + "--" + parts[1], parts[4], true
}

// CachedFile finds f in the cache: the blob named by its SHA-256 at its size,
// or a snapshot of its path, small enough to hash, whose hash matches. It
// returns the content's absolute path, links resolved.
func CachedFile(cache string, f File) (string, bool) {
	if cache == "" || f.SHA256 == "" {
		return "", false
	}
	repo, path, ok := hfLocation(f.URL)
	if !ok {
		return "", false
	}
	dir := filepath.Join(cache, "models--"+repo)
	blob := filepath.Join(dir, "blobs", f.SHA256)
	if st, err := os.Stat(blob); err == nil && st.Mode().IsRegular() && st.Size() == f.Size {
		if abs, err := filepath.Abs(blob); err == nil {
			return abs, true
		}
	}
	if f.Size > maxHashedFromCache {
		return "", false
	}
	snaps, _ := filepath.Glob(filepath.Join(dir, "snapshots", "*", filepath.FromSlash(path)))
	for _, s := range snaps {
		real, err := filepath.EvalSymlinks(s)
		if err != nil {
			continue
		}
		st, err := os.Stat(real)
		if err != nil || !st.Mode().IsRegular() || st.Size() != f.Size {
			continue
		}
		if sum, err := hashFile(real); err == nil && sum == f.SHA256 {
			if abs, err := filepath.Abs(real); err == nil {
				return abs, true
			}
		}
	}
	return "", false
}

// Link puts at f's dest a symbolic link to target. A link already there is
// replaced (a broken one after the cache was emptied, or the same one made
// for another entry); a regular file is the user's and is left alone.
func Link(root string, f File, target string) error {
	if !SafeDest(f.Dest) {
		return fmt.Errorf("%s: not a path inside the models root", f.Dest)
	}
	dest := filepath.Join(root, filepath.FromSlash(f.Dest))
	if err := os.MkdirAll(filepath.Dir(dest), 0o755); err != nil {
		return err
	}
	if st, err := os.Lstat(dest); err == nil {
		if st.Mode()&fs.ModeSymlink == 0 {
			return fmt.Errorf("%s: a file is already there", f.Dest)
		}
		if err := os.Remove(dest); err != nil {
			return err
		}
	} else if !errors.Is(err, fs.ErrNotExist) {
		return err
	}
	return os.Symlink(target, dest)
}

// CacheStatus counts what of s's missing files the cache holds.
func CacheStatus(cache, root string, e Entry, s *Status) {
	missing := map[string]bool{}
	for _, m := range s.Missing {
		missing[m] = true
	}
	for _, f := range e.Files {
		if !missing[f.Dest] {
			continue
		}
		if _, ok := CachedFile(cache, f); ok {
			s.CachedFiles++
			s.CachedBytes += f.Size
		}
	}
}
