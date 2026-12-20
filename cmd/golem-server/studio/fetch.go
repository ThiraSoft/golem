package studio

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"hash"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

// Progress is told how many bytes of a file are on disk.
type Progress func(done, total int64)

// GatedError is a file the server refused: a licence to accept, a token to
// set.
type GatedError struct {
	URL    string
	Status int
}

func (e *GatedError) Error() string {
	return fmt.Sprintf("%s: HTTP %d, the licence must be accepted on Hugging Face and HF_TOKEN set", e.URL, e.Status)
}

// The only place a token goes: huggingface.co over HTTPS. Tests point
// them at a local server.
var (
	tokenScheme = "https"
	tokenHost   = "huggingface.co"
	tokenPort   = ""
)

func sendsToken(u *url.URL) bool {
	return u.Scheme == tokenScheme && u.Hostname() == tokenHost && (tokenPort == "" || u.Port() == tokenPort)
}

// wrapPart lets a test fail the writes to a part.
var wrapPart func(io.Writer) io.Writer

// Fetch brings one file into root: into <dest>.part first, resumed when a
// part is there, renamed into place only once its size and SHA-256 match.
func Fetch(ctx context.Context, client *http.Client, root string, f File, token string, p Progress) error {
	if !SafeDest(f.Dest) {
		return fmt.Errorf("%s: not a path inside the models root", f.Dest)
	}
	target := filepath.Join(root, filepath.FromSlash(f.Dest))
	part := target + ".part"
	if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
		return err
	}

	// A part is resumed only if the hash it was started for is the one the
	// catalogue asks for now: a part of another revision is not its start.
	label := part + ".sha256"
	if b, err := os.ReadFile(label); err != nil || string(b) != f.SHA256 {
		os.Remove(part)
		if err := os.WriteFile(label, []byte(f.SHA256), 0o644); err != nil {
			return err
		}
	}
	h := sha256.New()
	have, err := resumePart(part, f.Size, h)
	if err != nil {
		return err
	}
	if have == f.Size {
		// Whole already: the process stopped before the rename. Asking for
		// the bytes after the end would get a 416.
		return finish(part, target, f, h)
	}

	c := *client
	c.CheckRedirect = func(req *http.Request, via []*http.Request) error {
		if len(via) >= 10 {
			return fmt.Errorf("%s: too many redirects", f.URL)
		}
		if !sendsToken(req.URL) {
			req.Header.Del("Authorization")
		}
		return nil
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, f.URL, nil)
	if err != nil {
		return err
	}
	if token != "" && sendsToken(req.URL) {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	if have > 0 {
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-", have))
	}
	resp, err := c.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	switch {
	case resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden:
		return &GatedError{URL: f.URL, Status: resp.StatusCode}
	case resp.StatusCode == http.StatusPartialContent && have > 0:
		if !rangeStarts(resp.Header.Get("Content-Range"), have) {
			// Another piece than the one asked for: start the part over
			// rather than append bytes that do not follow it.
			resp.Body.Close()
			if err := os.Remove(part); err != nil {
				return err
			}
			return Fetch(ctx, client, root, f, token, p)
		}
	case resp.StatusCode == http.StatusOK:
		// The server ignored the range: start over.
		have = 0
		h.Reset()
	default:
		return fmt.Errorf("%s: HTTP %d", f.URL, resp.StatusCode)
	}

	flag := os.O_WRONLY | os.O_CREATE
	if have == 0 {
		flag |= os.O_TRUNC
	} else {
		flag |= os.O_APPEND
	}
	out, err := os.OpenFile(part, flag, 0o644)
	if err != nil {
		return err
	}
	var w io.Writer = out
	if wrapPart != nil {
		w = wrapPart(out)
	}
	pw := &progressWriter{done: have, total: f.Size, p: p}
	_, copyErr := io.Copy(io.MultiWriter(w, h, pw), resp.Body)
	closeErr := out.Close()
	if copyErr != nil {
		return fmt.Errorf("%s: %w", f.Dest, copyErr)
	}
	if closeErr != nil {
		return fmt.Errorf("%s: %w", f.Dest, closeErr)
	}
	if p != nil {
		p(pw.done, f.Size)
	}

	if pw.done != f.Size {
		if pw.done > f.Size {
			os.Remove(part)
			os.Remove(part + ".sha256")
		}
		return fmt.Errorf("%s: %d bytes, the catalogue says %d", f.Dest, pw.done, f.Size)
	}
	return finish(part, target, f, h)
}

// finish renames a part of the right size into place if its hash is the
// catalogue's, and removes it if not.
func finish(part, target string, f File, h hash.Hash) error {
	if sum := hex.EncodeToString(h.Sum(nil)); sum != f.SHA256 {
		os.Remove(part)
		os.Remove(part + ".sha256")
		return fmt.Errorf("%s: SHA-256 %s, the catalogue says %s", f.Dest, sum, f.SHA256)
	}
	if err := os.Rename(part, target); err != nil {
		return err
	}
	os.Remove(part + ".sha256")
	return nil
}

// resumePart hashes what a part already holds and returns its length; a part
// longer than the file cannot be its beginning and is removed.
func resumePart(part string, size int64, h hash.Hash) (int64, error) {
	in, err := os.Open(part)
	if os.IsNotExist(err) {
		return 0, nil
	}
	if err != nil {
		return 0, err
	}
	defer in.Close()
	st, err := in.Stat()
	if err != nil {
		return 0, err
	}
	if st.Size() > size {
		in.Close()
		return 0, os.Remove(part)
	}
	n, err := io.Copy(h, in)
	if err != nil {
		return 0, err
	}
	return n, nil
}

type progressWriter struct {
	done, total int64
	p           Progress
	last        time.Time
}

func (w *progressWriter) Write(b []byte) (int, error) {
	w.done += int64(len(b))
	if w.p != nil && time.Since(w.last) >= 250*time.Millisecond {
		w.last = time.Now()
		w.p(w.done, w.total)
	}
	return len(b), nil
}

// rangeStarts says a Content-Range ("bytes 100-199/200", or "/*" when the
// total is unknown) begins at at.
func rangeStarts(cr string, at int64) bool {
	rest, ok := strings.CutPrefix(cr, "bytes ")
	if !ok {
		return false
	}
	first, _, ok := strings.Cut(rest, "-")
	start, err := strconv.ParseInt(first, 10, 64)
	return ok && err == nil && start == at
}
