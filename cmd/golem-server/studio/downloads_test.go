package studio

import (
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

// slowOrigin serves a body slowly, so that a test can see a download run.
type slowOrigin struct {
	origin
	delay time.Duration
}

func (o *slowOrigin) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	time.Sleep(o.delay)
	o.origin.ServeHTTP(w, r)
}

func waitState(t *testing.T, d *Downloads, id, state string) DownloadState {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		for _, s := range d.States() {
			if s.ID == id && s.State == state {
				return s
			}
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("%s never %s: %+v", id, state, d.States())
	return DownloadState{}
}

func catalogOf(entries ...Entry) *Catalog { return &Catalog{Entries: entries} }

func TestDownloadsQueueOrder(t *testing.T) {
	o := &slowOrigin{origin: origin{body: randomBody(1000)}, delay: 100 * time.Millisecond}
	srv := httptest.NewServer(o)
	defer srv.Close()
	root := t.TempDir()
	a := Entry{ID: "a", Files: []File{fileFor(srv.URL, o.body, "a")}}
	b := Entry{ID: "b", Files: []File{fileFor(srv.URL, o.body, "b")}}
	d := NewDownloads(root, catalogOf(a, b), NewHub(), srv.Client(), "")
	defer d.Close()
	if err := d.Start("a"); err != nil {
		t.Fatal(err)
	}
	if err := d.Start("b"); err != nil {
		t.Fatal(err)
	}
	waitState(t, d, "a", "running")
	waitState(t, d, "b", "queued")
	waitState(t, d, "a", "done")
	waitState(t, d, "b", "done")
	if !Scan(root, a).Present || !Scan(root, b).Present {
		t.Fatal("not on disk")
	}
}

func TestDownloadsSharedFileOnce(t *testing.T) {
	o := &origin{body: randomBody(1000)}
	srv := httptest.NewServer(o)
	defer srv.Close()
	shared := fileFor(srv.URL, o.body, "shared")
	a := Entry{ID: "a", Files: []File{shared}}
	b := Entry{ID: "b", Files: []File{shared}}
	d := NewDownloads(t.TempDir(), catalogOf(a, b), NewHub(), srv.Client(), "")
	defer d.Close()
	d.Start("a")
	d.Start("b")
	waitState(t, d, "b", "done")
	if o.gets != 1 {
		t.Fatalf("%d GETs for one shared file", o.gets)
	}
}

func TestDownloadsCancelKeepsPart(t *testing.T) {
	// A body that arrives in pieces: the cancel lands in the middle.
	var once sync.Once
	started := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Length", "2000")
		w.Write(make([]byte, 1000))
		w.(http.Flusher).Flush()
		once.Do(func() { close(started) })
		<-r.Context().Done()
	}))
	defer srv.Close()
	root := t.TempDir()
	a := Entry{ID: "a", Files: []File{{URL: srv.URL + "/f", Dest: "f", Size: 2000, SHA256: strings.Repeat("0", 64)}}}
	d := NewDownloads(root, catalogOf(a), NewHub(), srv.Client(), "")
	defer d.Close()
	d.Start("a")
	<-started
	time.Sleep(50 * time.Millisecond)
	d.Cancel("a")
	waitState(t, d, "a", "cancelled")
	if st, err := os.Stat(filepath.Join(root, "f.part")); err != nil || st.Size() != 1000 {
		t.Fatalf("part %v %v", st, err)
	}
}

func TestDownloadsNoSpace(t *testing.T) {
	a := Entry{ID: "a", Files: []File{{URL: "http://x/f", Dest: "f", Size: 10 << 30, SHA256: strings.Repeat("0", 64)}}}
	d := NewDownloads(t.TempDir(), catalogOf(a), NewHub(), http.DefaultClient, "")
	defer d.Close()
	d.freeSpace = func(string) (uint64, error) { return 5 << 30, nil }
	err := d.Start("a")
	if !errors.Is(err, ErrNoSpace) || !strings.Contains(err.Error(), "GB") {
		t.Fatalf("err %v", err)
	}
}

func TestDownloadsUnknown(t *testing.T) {
	d := NewDownloads(t.TempDir(), catalogOf(), NewHub(), http.DefaultClient, "")
	defer d.Close()
	if err := d.Start("nope"); !errors.Is(err, ErrUnknown) {
		t.Fatalf("err %v", err)
	}
}

func TestDownloadsGatedSetsLicence(t *testing.T) {
	o := &origin{status: http.StatusUnauthorized}
	srv := httptest.NewServer(o)
	defer srv.Close()
	a := Entry{ID: "a", Licence: Licence{URL: "https://example/licence", Gated: true}, Files: []File{fileFor(srv.URL, []byte("x"), "f")}}
	d := NewDownloads(t.TempDir(), catalogOf(a), NewHub(), srv.Client(), "")
	defer d.Close()
	d.Start("a")
	s := waitState(t, d, "a", "failed")
	if s.LicenceURL != "https://example/licence" || s.Error == "" {
		t.Fatalf("%+v", s)
	}
}

// The space a download needs counts what the queue before it will take,
// so that the second of two big downloads is refused now, not after hours.
func TestDownloadsNoSpaceCountsQueue(t *testing.T) {
	block := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { <-block }))
	defer srv.Close()
	defer close(block)
	big := func(id string) Entry {
		return Entry{ID: id, Files: []File{{URL: srv.URL + "/" + id, Dest: id, Size: 10 << 30, SHA256: strings.Repeat("0", 64)}}}
	}
	d := NewDownloads(t.TempDir(), catalogOf(big("a"), big("b")), NewHub(), srv.Client(), "")
	defer d.Close()
	d.freeSpace = func(string) (uint64, error) { return 15 << 30, nil }
	if err := d.Start("a"); err != nil {
		t.Fatal(err)
	}
	if err := d.Start("b"); !errors.Is(err, ErrNoSpace) {
		t.Fatalf("second 10 GB on 15 GB free: %v", err)
	}
}

// A part already on disk is space already taken.
func TestDownloadsSpaceCountsParts(t *testing.T) {
	root := t.TempDir()
	a := Entry{ID: "a", Files: []File{{URL: "http://127.0.0.1:1/a", Dest: "a", Size: 10 << 30, SHA256: strings.Repeat("0", 64)}}}
	part, err := os.Create(filepath.Join(root, "a.part"))
	if err != nil {
		t.Fatal(err)
	}
	part.Truncate(9 << 30) // sparse: no real space
	part.Close()
	d := NewDownloads(root, catalogOf(a), NewHub(), http.DefaultClient, "")
	defer d.Close()
	d.freeSpace = func(string) (uint64, error) { return 3 << 30, nil }
	if err := d.Start("a"); err != nil {
		t.Fatalf("1 GB left to fetch on 3 GB free: %v", err)
	}
}

// A part left beside a complete file is not credited: the space needed
// cannot go below zero and refuse every download.
func TestDownloadsStrayPartNotCredited(t *testing.T) {
	root := t.TempDir()
	sparse := func(name string, n int64) {
		f, err := os.Create(filepath.Join(root, name))
		if err != nil {
			t.Fatal(err)
		}
		f.Truncate(n)
		f.Close()
	}
	done := File{URL: "http://127.0.0.1:1/x", Dest: "x", Size: 10 << 30, SHA256: strings.Repeat("0", 64)}
	missing := File{URL: "http://127.0.0.1:1/y", Dest: "y", Size: 1 << 20, SHA256: strings.Repeat("0", 64)}
	sparse("x", 10<<30)     // complete
	sparse("x.part", 9<<30) // left from before it completed
	d := NewDownloads(root, catalogOf(Entry{ID: "a", Files: []File{done, missing}}), NewHub(), http.DefaultClient, "")
	defer d.Close()
	d.freeSpace = func(string) (uint64, error) { return 2 << 30, nil }
	if err := d.Start("a"); err != nil {
		t.Fatalf("1 MB on 2 GB free: %v", err)
	}
}

// A file the Hugging Face cache holds is linked; the origin serves only the
// other one.
func TestDownloadsLinksFromCache(t *testing.T) {
	o := &origin{body: randomBody(1000)}
	srv := httptest.NewServer(o)
	defer srv.Close()
	cache, root, held := t.TempDir(), t.TempDir(), randomBody(500)
	hfFile(t, cache, "o--r", "held.bin", sumOf(held), held)
	a := Entry{ID: "a", Files: []File{
		{URL: hfURL("o/r", "held.bin"), Dest: "models/held.bin", Size: 500, SHA256: sumOf(held)},
		fileFor(srv.URL, o.body, "models/fetched.bin"),
	}}
	d := NewDownloads(root, catalogOf(a), NewHub(), srv.Client(), "")
	defer d.Close()
	d.UseCache(cache)
	if err := d.Start("a"); err != nil {
		t.Fatal(err)
	}
	waitState(t, d, "a", "done")
	if o.gets != 1 {
		t.Fatalf("%d GETs, want 1 (the cached file is linked)", o.gets)
	}
	if st, err := os.Lstat(filepath.Join(root, "models", "held.bin")); err != nil || st.Mode()&os.ModeSymlink == 0 {
		t.Fatalf("not a link: %v %v", st, err)
	}
	if !Scan(root, a).Present {
		t.Fatal("not present after the link")
	}
}

// Linked bytes take no space: an entry whose large file is cached passes
// the free-space check on what it fetches.
func TestDownloadsCachedNotCountedAgainstSpace(t *testing.T) {
	cache, root, held := t.TempDir(), t.TempDir(), randomBody(500)
	hfFile(t, cache, "o--r", "held.bin", sumOf(held), held)
	big := File{URL: hfURL("o/r", "held.bin"), Dest: "held.bin", Size: 500, SHA256: sumOf(held)}
	small := File{URL: "http://127.0.0.1:1/s", Dest: "s", Size: 1 << 20, SHA256: strings.Repeat("0", 64)}
	a := Entry{ID: "a", Files: []File{big, small}}
	d := NewDownloads(root, catalogOf(a), NewHub(), http.DefaultClient, "")
	defer d.Close()
	d.UseCache(cache)
	d.freeSpace = func(string) (uint64, error) { return spaceMargin + 1<<20 + 100, nil }
	if err := d.Start("a"); err != nil {
		t.Fatalf("refused though only 1 MiB is fetched: %v", err)
	}
}

// A file the cache holds is linked, so a part of it left by a cancelled
// download is no credit: counted twice, the need went below zero and the
// check refused everything.
func TestDownloadsCachedPartNotCreditedTwice(t *testing.T) {
	cache, root, held := t.TempDir(), t.TempDir(), randomBody(500)
	hfFile(t, cache, "o--r", "held.bin", sumOf(held), held)
	a := Entry{ID: "a", Files: []File{{URL: hfURL("o/r", "held.bin"), Dest: "held.bin", Size: 500, SHA256: sumOf(held)}}}
	os.WriteFile(filepath.Join(root, "held.bin.part"), held[:400], 0o644)
	d := NewDownloads(root, catalogOf(a), NewHub(), http.DefaultClient, "")
	defer d.Close()
	d.UseCache(cache)
	d.freeSpace = func(string) (uint64, error) { return spaceMargin + 10, nil }
	if err := d.Start("a"); err != nil {
		t.Fatalf("a link refused: %v", err)
	}
	waitState(t, d, "a", "done")
	for _, leftover := range []string{"held.bin.part", "held.bin.part.sha256"} {
		if _, err := os.Stat(filepath.Join(root, leftover)); err == nil {
			t.Errorf("%s left beside the link", leftover)
		}
	}
}

// An entry that will only be linked takes no space: queued, it does not
// count against the download behind it.
func TestDownloadsQueuedLinkTakesNoSpace(t *testing.T) {
	block := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { <-block }))
	defer srv.Close()
	defer close(block) // before srv.Close, which waits for the handler
	cache, root, held := t.TempDir(), t.TempDir(), randomBody(500)
	hfFile(t, cache, "o--r", "held.bin", sumOf(held), held)
	first := Entry{ID: "first", Files: []File{{URL: srv.URL + "/f", Dest: "f", Size: 100, SHA256: strings.Repeat("0", 64)}}}
	linked := Entry{ID: "linked", Files: []File{{URL: hfURL("o/r", "held.bin"), Dest: "held.bin", Size: 1 << 30, SHA256: sumOf(held)}}}
	last := Entry{ID: "last", Files: []File{{URL: srv.URL + "/g", Dest: "g", Size: 100, SHA256: strings.Repeat("0", 64)}}}
	// held.bin's catalogued size is 1 GiB, its blob 500 bytes: make the blob
	// the right size so that the cache holds it.
	blob := filepath.Join(cache, "models--o--r", "blobs", sumOf(held))
	os.Truncate(blob, 1<<30)
	d := NewDownloads(root, catalogOf(first, linked, last), NewHub(), srv.Client(), "")
	defer d.Close()
	d.UseCache(cache)
	d.freeSpace = func(string) (uint64, error) { return spaceMargin + 1000, nil }
	if err := d.Start("first"); err != nil {
		t.Fatal(err)
	}
	waitState(t, d, "first", "running")
	if err := d.Start("linked"); err != nil {
		t.Fatal(err)
	}
	if err := d.Start("last"); err != nil {
		t.Fatalf("refused behind a link-only entry: %v", err)
	}
}
