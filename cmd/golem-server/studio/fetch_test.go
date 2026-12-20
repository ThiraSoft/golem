package studio

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"io"
	"math/rand"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

// origin serves body at any path, with Range, and records each request's
// Range and Authorization headers.
type origin struct {
	body   []byte
	status int // when set, every answer
	mu     sync.Mutex
	ranges []string
	auths  []string
	gets   int
}

func (o *origin) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	o.mu.Lock()
	o.ranges = append(o.ranges, r.Header.Get("Range"))
	o.auths = append(o.auths, r.Header.Get("Authorization"))
	o.gets++
	o.mu.Unlock()
	if o.status != 0 {
		w.WriteHeader(o.status)
		return
	}
	http.ServeContent(w, r, "f", time.Time{}, strings.NewReader(string(o.body)))
}

func randomBody(n int) []byte {
	b := make([]byte, n)
	rand.New(rand.NewSource(1)).Read(b)
	return b
}

func fileFor(srvURL string, body []byte, dest string) File {
	sum := sha256.Sum256(body)
	return File{URL: srvURL + "/f", Dest: dest, Size: int64(len(body)), SHA256: hex.EncodeToString(sum[:])}
}

func TestFetchWhole(t *testing.T) {
	o := &origin{body: randomBody(3 << 20)}
	srv := httptest.NewServer(o)
	defer srv.Close()
	root := t.TempDir()
	var last int64
	if err := Fetch(context.Background(), srv.Client(), root, fileFor(srv.URL, o.body, "m/f.bin"), "", func(done, total int64) { last = done }); err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(filepath.Join(root, "m/f.bin"))
	if err != nil || string(got) != string(o.body) {
		t.Fatalf("content differs (%v)", err)
	}
	if _, err := os.Stat(filepath.Join(root, "m/f.bin.part")); !os.IsNotExist(err) {
		t.Fatal("part left behind")
	}
	if last != int64(len(o.body)) {
		t.Fatalf("last progress %d", last)
	}
}

func TestFetchResumes(t *testing.T) {
	o := &origin{body: randomBody(3 << 20)}
	srv := httptest.NewServer(o)
	defer srv.Close()
	root := t.TempDir()
	f := fileFor(srv.URL, o.body, "f")
	writeBytes(t, filepath.Join(root, "f.part"), o.body[:1<<20])
	writeBytes(t, filepath.Join(root, "f.part.sha256"), []byte(f.SHA256))
	if err := Fetch(context.Background(), srv.Client(), root, f, "", nil); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(root, "f.part.sha256")); !os.IsNotExist(err) {
		t.Fatal("hash file left behind")
	}
	if o.ranges[0] != "bytes=1048576-" {
		t.Fatalf("range %q", o.ranges[0])
	}
	got, _ := os.ReadFile(filepath.Join(root, "f"))
	if string(got) != string(o.body) {
		t.Fatal("content differs")
	}
}

func TestFetchHashMismatch(t *testing.T) {
	o := &origin{body: randomBody(1000)}
	srv := httptest.NewServer(o)
	defer srv.Close()
	root := t.TempDir()
	f := fileFor(srv.URL, o.body, "dir/f")
	f.SHA256 = strings.Repeat("0", 64)
	err := Fetch(context.Background(), srv.Client(), root, f, "", nil)
	if err == nil || !strings.Contains(err.Error(), "dir/f") {
		t.Fatalf("err %v", err)
	}
	for _, p := range []string{"dir/f", "dir/f.part"} {
		if _, err := os.Stat(filepath.Join(root, p)); !os.IsNotExist(err) {
			t.Errorf("%s left behind", p)
		}
	}
}

func TestFetchDiscardsOversizedPart(t *testing.T) {
	o := &origin{body: randomBody(1000)}
	srv := httptest.NewServer(o)
	defer srv.Close()
	root := t.TempDir()
	writeBytes(t, filepath.Join(root, "f.part"), make([]byte, 1010))
	if err := Fetch(context.Background(), srv.Client(), root, fileFor(srv.URL, o.body, "f"), "", nil); err != nil {
		t.Fatal(err)
	}
	if o.ranges[0] != "" {
		t.Fatalf("range %q on an oversized part", o.ranges[0])
	}
}

func TestFetchGated(t *testing.T) {
	o := &origin{status: http.StatusForbidden}
	srv := httptest.NewServer(o)
	defer srv.Close()
	err := Fetch(context.Background(), srv.Client(), t.TempDir(), fileFor(srv.URL, []byte("x"), "f"), "", nil)
	var g *GatedError
	if !errors.As(err, &g) || g.Status != http.StatusForbidden {
		t.Fatalf("err %v", err)
	}
}

func TestFetchTokenNotLeaked(t *testing.T) {
	cdn := &origin{body: randomBody(100)}
	cdnSrv := httptest.NewServer(cdn)
	defer cdnSrv.Close()
	hub := http.NewServeMux()
	var hubAuth string
	hub.HandleFunc("/f", func(w http.ResponseWriter, r *http.Request) {
		hubAuth = r.Header.Get("Authorization")
		http.Redirect(w, r, cdnSrv.URL+"/f", http.StatusFound)
	})
	hubSrv := httptest.NewServer(hub)
	defer hubSrv.Close()
	u, _ := url.Parse(hubSrv.URL)
	old := tokenHost
	tokenHost = u.Hostname()
	defer func() { tokenHost = old }()
	// Both test servers are 127.0.0.1: tell them apart by port.
	tokenPort = u.Port()
	defer func() { tokenPort = "" }()
	tokenScheme = "http"
	defer func() { tokenScheme = "https" }()

	if err := Fetch(context.Background(), http.DefaultClient, t.TempDir(), fileFor(hubSrv.URL, cdn.body, "f"), "secret", nil); err != nil {
		t.Fatal(err)
	}
	if hubAuth != "Bearer secret" {
		t.Fatalf("hub saw %q", hubAuth)
	}
	if cdn.auths[0] != "" {
		t.Fatalf("CDN saw %q", cdn.auths[0])
	}
}

// failingAfter fails every write once n bytes went through.
type failingAfter struct {
	w io.Writer
	n int
}

func (f *failingAfter) Write(p []byte) (int, error) {
	if f.n <= 0 {
		return 0, errors.New("no space left on device")
	}
	if len(p) > f.n {
		p = p[:f.n]
	}
	n, err := f.w.Write(p)
	f.n -= n
	if err == nil && f.n <= 0 {
		err = errors.New("no space left on device")
	}
	return n, err
}

func TestFetchWriteErrorKeepsPart(t *testing.T) {
	o := &origin{body: randomBody(1 << 20)}
	srv := httptest.NewServer(o)
	defer srv.Close()
	root := t.TempDir()
	wrapPart = func(w io.Writer) io.Writer { return &failingAfter{w: w, n: 4096} }
	defer func() { wrapPart = nil }()
	err := Fetch(context.Background(), srv.Client(), root, fileFor(srv.URL, o.body, "f"), "", nil)
	if err == nil || !strings.Contains(err.Error(), "no space") {
		t.Fatalf("err %v", err)
	}
	if st, err := os.Stat(filepath.Join(root, "f.part")); err != nil || st.Size() != 4096 {
		t.Fatalf("part: %v %v", st, err)
	}
	if _, err := os.Stat(filepath.Join(root, "f")); !os.IsNotExist(err) {
		t.Fatal("target written")
	}
}

func TestFetchRefusesEscape(t *testing.T) {
	o := &origin{body: []byte("x")}
	srv := httptest.NewServer(o)
	defer srv.Close()
	parent := t.TempDir()
	root := filepath.Join(parent, "root")
	if err := Fetch(context.Background(), srv.Client(), root, fileFor(srv.URL, o.body, "../x"), "", nil); err == nil {
		t.Fatal("accepted")
	}
	if _, err := os.Stat(filepath.Join(parent, "x")); !os.IsNotExist(err) {
		t.Fatal("wrote outside the root")
	}
	if o.gets != 0 {
		t.Fatal("asked the server")
	}
}

func writeBytes(t *testing.T, path string, b []byte) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, b, 0o644); err != nil {
		t.Fatal(err)
	}
}

// A part already whole (the process stopped before the rename) is checked
// and moved without asking the server, which would answer 416 to its range.
func TestFetchCompletePart(t *testing.T) {
	o := &origin{body: randomBody(1000)}
	srv := httptest.NewServer(o)
	defer srv.Close()
	root := t.TempDir()
	f := fileFor(srv.URL, o.body, "f")
	writeBytes(t, filepath.Join(root, "f.part"), o.body)
	writeBytes(t, filepath.Join(root, "f.part.sha256"), []byte(f.SHA256))
	if err := Fetch(context.Background(), srv.Client(), root, f, "", nil); err != nil {
		t.Fatal(err)
	}
	if o.gets != 0 {
		t.Fatalf("%d requests for a whole part", o.gets)
	}
}

// A part left by another revision of the file (the catalogue's hash has
// changed since) cannot be its beginning: it is dropped before any request.
func TestFetchDiscardsPartOfOtherHash(t *testing.T) {
	o := &origin{body: randomBody(3 << 20)}
	srv := httptest.NewServer(o)
	defer srv.Close()
	root := t.TempDir()
	writeBytes(t, filepath.Join(root, "f.part"), o.body[:1<<20])
	writeBytes(t, filepath.Join(root, "f.part.sha256"), []byte(strings.Repeat("1", 64)))
	if err := Fetch(context.Background(), srv.Client(), root, fileFor(srv.URL, o.body, "f"), "", nil); err != nil {
		t.Fatal(err)
	}
	if o.ranges[0] != "" {
		t.Fatalf("resumed a part of another revision: %q", o.ranges[0])
	}
}

// A part with no hash beside it comes from nobody knows where: dropped.
func TestFetchDiscardsPartWithoutHash(t *testing.T) {
	o := &origin{body: randomBody(3 << 20)}
	srv := httptest.NewServer(o)
	defer srv.Close()
	root := t.TempDir()
	writeBytes(t, filepath.Join(root, "f.part"), o.body[:1<<20])
	if err := Fetch(context.Background(), srv.Client(), root, fileFor(srv.URL, o.body, "f"), "", nil); err != nil {
		t.Fatal(err)
	}
	if o.ranges[0] != "" {
		t.Fatalf("resumed an unlabelled part: %q", o.ranges[0])
	}
}

// The token goes over HTTPS only, even to the right host.
func TestFetchTokenNotOverHTTP(t *testing.T) {
	o := &origin{body: randomBody(100)}
	srv := httptest.NewServer(o)
	defer srv.Close()
	u, _ := url.Parse(srv.URL)
	oldHost := tokenHost
	tokenHost, tokenPort = u.Hostname(), u.Port()
	defer func() { tokenHost, tokenPort = oldHost, "" }()
	tokenScheme = "https"
	if err := Fetch(context.Background(), srv.Client(), t.TempDir(), fileFor(srv.URL, o.body, "f"), "secret", nil); err != nil {
		t.Fatal(err)
	}
	if o.auths[0] != "" {
		t.Fatalf("token sent over http: %q", o.auths[0])
	}
}

// A 206 for another range than the one asked is not appended to the part.
func TestFetchWrongRangeRestarts(t *testing.T) {
	body := randomBody(3000)
	var ranges []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		ranges = append(ranges, r.Header.Get("Range"))
		if r.Header.Get("Range") != "" {
			w.Header().Set("Content-Range", "bytes 0-2999/3000")
			w.WriteHeader(http.StatusPartialContent)
			w.Write(body)
			return
		}
		w.Write(body)
	}))
	defer srv.Close()
	root := t.TempDir()
	f := fileFor(srv.URL, body, "f")
	writeBytes(t, filepath.Join(root, "f.part"), body[:1000])
	writeBytes(t, filepath.Join(root, "f.part.sha256"), []byte(f.SHA256))
	if err := Fetch(context.Background(), srv.Client(), root, f, "", nil); err != nil {
		t.Fatal(err)
	}
	if len(ranges) != 2 || ranges[1] != "" {
		t.Fatalf("requests %q: want a ranged one, then the whole file", ranges)
	}
}
