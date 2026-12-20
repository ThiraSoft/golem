package studio

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/ThiraSoft/golem/tensors"
)

func TestDownloadsAllowed(t *testing.T) {
	for addr, want := range map[string]bool{
		"127.0.0.1:8080":  true,
		"127.1.2.3:80":    true,
		"[::1]:80":        true,
		"localhost:1":     true,
		"0.0.0.0:8080":    false,
		":8080":           false,
		"100.64.1.2:9000": false,
	} {
		if got := DownloadsAllowed(addr, false); got != want {
			t.Errorf("%s: %v", addr, got)
		}
	}
	if !DownloadsAllowed("0.0.0.0:1", true) {
		t.Error("forced refused")
	}
}

type apiFixture struct {
	h    http.Handler
	root string
	f    *routerFixture
}

func newAPIFixture(t *testing.T, downloads bool) *apiFixture {
	t.Helper()
	return newAPIFixtureOn(t, downloads, newRouterFixture(t, time.Minute))
}

func newAPIFixtureOn(t *testing.T, downloads bool, f *routerFixture) *apiFixture {
	t.Helper()
	hub := NewHub()
	d := NewDownloads(f.s.root, f.r.cat, hub, http.DefaultClient, "")
	t.Cleanup(d.Close)
	cfg := Config{Addr: "127.0.0.1:0", Root: f.s.root, Downloads: downloads}
	return &apiFixture{h: Handler(cfg, f.r.cat, d, f.s, f.r, hub), root: f.s.root, f: f}
}

func do(t *testing.T, h http.Handler, method, path, body string) *httptest.ResponseRecorder {
	t.Helper()
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(method, path, strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	h.ServeHTTP(rec, req)
	return rec
}

func TestDownloadRoute403WhenNotAllowed(t *testing.T) {
	a := newAPIFixture(t, false)
	if rec := do(t, a.h, "POST", "/studio/api/download", `{"id":"c"}`); rec.Code != http.StatusForbidden {
		t.Fatalf("%d %s", rec.Code, rec.Body)
	}
}

func TestLoadRoute(t *testing.T) {
	a := newAPIFixture(t, true)
	if rec := do(t, a.h, "POST", "/studio/api/load", `{"id":"nope"}`); rec.Code != http.StatusNotFound {
		t.Errorf("unknown: %d", rec.Code)
	}
	if rec := do(t, a.h, "POST", "/studio/api/load", `{"id":"c"}`); rec.Code != http.StatusFailedDependency {
		t.Errorf("absent: %d", rec.Code)
	}
	rec := do(t, a.h, "POST", "/studio/api/load", `{"id":"a"}`)
	var st ChildState
	if json.Unmarshal(rec.Body.Bytes(), &st); rec.Code != http.StatusOK || st.ID != "a" || st.State != "ready" {
		t.Fatalf("%d %s", rec.Code, rec.Body)
	}
	if rec := do(t, a.h, "POST", "/studio/api/stop", ``); rec.Code != http.StatusOK || a.f.s.State().State != "stopped" {
		t.Fatalf("stop: %d %+v", rec.Code, a.f.s.State())
	}
}

func TestCatalogRouteListsFound(t *testing.T) {
	a := newAPIFixture(t, true)
	if err := os.MkdirAll(filepath.Join(a.root, "gguf"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := tensors.WriteGGUF(filepath.Join(a.root, "gguf", "stray.gguf"), map[string]any{"general.architecture": "gemma4"}, nil); err != nil {
		t.Fatal(err)
	}
	rec := do(t, a.h, "GET", "/studio/api/catalog", "")
	var got struct {
		Entries []struct {
			ID     string `json:"id"`
			Status Status `json:"status"`
		} `json:"entries"`
		DownloadsAllowed bool   `json:"downloads_allowed"`
		Root             string `json:"root"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	ids := []string{}
	for _, e := range got.Entries {
		ids = append(ids, e.ID)
	}
	if strings.Join(ids, ",") != "a,b,c,found:stray.gguf" || !got.DownloadsAllowed || got.Root != a.root {
		t.Fatalf("%s", rec.Body)
	}
	if !got.Entries[0].Status.Present || got.Entries[2].Status.Present {
		t.Fatalf("statuses %s", rec.Body)
	}
}

func TestStaticServed(t *testing.T) {
	a := newAPIFixture(t, true)
	rec := do(t, a.h, "GET", "/", "")
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), "<title>golem studio</title>") {
		t.Fatalf("%d", rec.Code)
	}
}

func TestModelRoutesGoThroughRouter(t *testing.T) {
	a := newAPIFixture(t, true)
	if rec := do(t, a.h, "POST", "/v1/chat/completions", `{"model":"a"}`); rec.Header().Get("X-Fake-Entry") != "a" {
		t.Fatalf("%d %s", rec.Code, rec.Body)
	}
	if rec := do(t, a.h, "GET", "/v1/models", ""); !strings.Contains(rec.Body.String(), `"loaded":true`) {
		t.Fatalf("%s", rec.Body)
	}
}

// A page of another site must not start downloads or swap models: a POST
// from it carries its own Origin, or comes as text/plain to dodge the
// preflight.
func TestStudioAPIRefusesOtherOrigin(t *testing.T) {
	a := newAPIFixture(t, true)
	req := httptest.NewRequest("POST", "/studio/api/download", strings.NewReader(`{"id":"c"}`))
	req.Host = "127.0.0.1:8080"
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Origin", "https://evil.example")
	rec := httptest.NewRecorder()
	a.h.ServeHTTP(rec, req)
	if rec.Code != http.StatusForbidden {
		t.Fatalf("other origin: %d", rec.Code)
	}
	req = httptest.NewRequest("POST", "/studio/api/stop", strings.NewReader(`{}`))
	req.Header.Set("Content-Type", "text/plain")
	rec = httptest.NewRecorder()
	a.h.ServeHTTP(rec, req)
	if rec.Code != http.StatusUnsupportedMediaType {
		t.Fatalf("text/plain: %d", rec.Code)
	}
	req = httptest.NewRequest("POST", "/studio/api/stop", strings.NewReader(`{}`))
	req.Host = "127.0.0.1:8080"
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Origin", "http://127.0.0.1:8080")
	rec = httptest.NewRecorder()
	a.h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("same origin: %d %s", rec.Code, rec.Body)
	}
}

// A model with no catalogued hash (a GGUF found on disk) is not reported
// verified: there was nothing to check it against.
func TestVerifyFoundHasNothingToCheck(t *testing.T) {
	a := newAPIFixture(t, true)
	if err := os.MkdirAll(filepath.Join(a.root, "gguf"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := tensors.WriteGGUF(filepath.Join(a.root, "gguf", "stray.gguf"), map[string]any{"general.architecture": "qwen3"}, nil); err != nil {
		t.Fatal(err)
	}
	a.f.r.Rescan()
	rec := do(t, a.h, "POST", "/studio/api/verify/found:stray.gguf", `{}`)
	var got struct {
		OK      bool `json:"ok"`
		Checked int  `json:"checked"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &got); err != nil || !got.OK || got.Checked != 0 {
		t.Fatalf("%d %s", rec.Code, rec.Body)
	}
	if !strings.Contains(rec.Body.String(), `"checked":0`) {
		t.Fatalf("checked count missing: %s", rec.Body)
	}
}

// The page's cancel reaches the child, and the change that waited goes on.
func TestBusyCancelRoute(t *testing.T) {
	a := newAPIFixtureOn(t, true, newRouterFixtureArgs(t, time.Minute, []string{"-fake-busy", "1m"}, nil))
	srv := httptest.NewServer(a.h)
	defer srv.Close()
	defer a.f.r.Stop()
	call(t, a.f.r, "/v1/chat/completions", `{"model":"a"}`)
	got := postAsync(srv.URL+"/v1/images/generations", `{"model":"b"}`)
	waitWaiting(t, a.f.r)
	if rec := do(t, a.h, "POST", "/studio/api/busy/cancel", ``); rec.Code != http.StatusOK {
		t.Fatalf("%d %s", rec.Code, rec.Body)
	}
	select {
	case resp := <-got:
		if resp == nil || resp.Header.Get("X-Fake-Entry") != "b" {
			t.Fatalf("b: %v", resp)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("the change still waits after the cancel")
	}
}

// A page opened while a change waits learns it from the first events.
func TestSnapshotTellsBusy(t *testing.T) {
	f := newRouterFixtureArgs(t, time.Minute, []string{"-fake-busy", "1m"}, nil)
	srv := httptest.NewServer(f.r)
	defer srv.Close()
	defer f.r.Stop()
	call(t, f.r, "/v1/chat/completions", `{"model":"a"}`)
	postAsync(srv.URL+"/v1/images/generations", `{"model":"b"}`)
	waitWaiting(t, f.r)
	for _, e := range snapshot(f.s, nil, f.r) {
		if st, ok := e.Data.(BusyState); ok && e.Kind == "busy" && st.Why == "1 song running" {
			return
		}
	}
	t.Fatal("no busy event in the snapshot")
}

func TestCatalogRouteShowsCached(t *testing.T) {
	f := newRouterFixture(t, time.Minute)
	cache, held := t.TempDir(), randomBody(300)
	hfFile(t, cache, "o--r", "held.bin", sumOf(held), held)
	f.r.cat.Entries = append(f.r.cat.Entries, Entry{ID: "h", Family: "embed", Files: []File{
		{URL: hfURL("o/r", "held.bin"), Dest: "gguf/held.bin", Size: 300, SHA256: sumOf(held)}}})
	hub := NewHub()
	d := NewDownloads(f.s.root, f.r.cat, hub, http.DefaultClient, "")
	t.Cleanup(d.Close)
	h := Handler(Config{Addr: "127.0.0.1:0", Root: f.s.root, Downloads: true, HFCache: cache}, f.r.cat, d, f.s, f.r, hub)
	rec := do(t, h, "GET", "/studio/api/catalog", "")
	var got struct {
		Entries []struct {
			ID     string `json:"id"`
			Status Status `json:"status"`
		} `json:"entries"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	for _, e := range got.Entries {
		if e.ID == "h" {
			if e.Status.CachedBytes != 300 || e.Status.CachedFiles != 1 {
				t.Fatalf("status %+v", e.Status)
			}
			return
		}
	}
	t.Fatalf("no entry h: %s", rec.Body)
}
