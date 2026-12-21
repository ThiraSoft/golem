package studio

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ThiraSoft/golem/tensors"
)

// groupFixture adds to routerFixture's a (chat) and b (image) a chat a2, an
// embed d and a listen e, all on disk.
type groupFixture struct {
	*routerFixture
	a2, d, e Entry
}

func newGroupFixture(t *testing.T) *groupFixture {
	t.Helper()
	s := newFakeSupervisor(t)
	root := s.root
	mk := func(id, family string) Entry {
		e := fakeEntry(t, id)
		e.Family = family
		e.Files = []File{{Dest: "files/" + id, Size: 1}}
		writeSized(t, filepath.Join(root, "files", id), 1)
		return e
	}
	a, b := mk("a", "chat"), mk("b", "image")
	a2, d, e := mk("a2", "chat"), mk("d", "embed"), mk("e", "listen")
	c := fakeEntry(t, "c")
	c.Family = "video"
	c.Files = []File{{Dest: "files/c", Size: 1}}
	r := NewRouter(root, catalogOf(a, b, c, a2, d, e), s, NewHub(), time.Minute)
	r.busyEvery = 50 * time.Millisecond
	return &groupFixture{routerFixture: &routerFixture{r: r, s: s, a: a, b: b, c: c}, a2: a2, d: d, e: e}
}

func TestGroupAsArray(t *testing.T) {
	f := newGroupFixture(t)
	rec := call(t, f.r, "/v1/chat/completions", `{"model":["a","d"]}`)
	if rec.Code != http.StatusOK || rec.Header().Get("X-Fake-Entry") != "a+d" || f.s.State().ID != "a+d" {
		t.Fatalf("%d %q %s; state %+v", rec.Code, rec.Header().Get("X-Fake-Entry"), rec.Body, f.s.State())
	}
}

func TestGroupAsPlusString(t *testing.T) {
	f := newGroupFixture(t)
	rec := call(t, f.r, "/v1/chat/completions", `{"model":"d+a"}`)
	if rec.Code != http.StatusOK || rec.Header().Get("X-Fake-Entry") != "a+d" {
		t.Fatalf("%d %q %s", rec.Code, rec.Header().Get("X-Fake-Entry"), rec.Body)
	}
}

func TestGroupDuplicateMember(t *testing.T) {
	f := newGroupFixture(t)
	e, err := f.r.Resolve("/v1/chat/completions", []byte(`{"model":"a+a+d"}`))
	if err != nil || e.ID != "a+d" || len(e.Members) != 2 {
		t.Fatalf("%+v %v", e, err)
	}
}

func TestGroupUnknownMember(t *testing.T) {
	f := newGroupFixture(t)
	rec := call(t, f.r, "/v1/chat/completions", `{"model":"a+zz"}`)
	if rec.Code != http.StatusNotFound || !strings.Contains(rec.Body.String(), "zz") {
		t.Fatalf("%d %s", rec.Code, rec.Body)
	}
}

func TestGroupMemberNotDownloaded(t *testing.T) {
	f := newGroupFixture(t)
	rec := call(t, f.r, "/v1/chat/completions", `{"model":"a+c"}`)
	if rec.Code != http.StatusNotFound || !strings.Contains(rec.Body.String(), "not downloaded") {
		t.Fatalf("%d %s", rec.Code, rec.Body)
	}
}

func TestGroupSameFamilyRefused(t *testing.T) {
	f := newGroupFixture(t)
	rec := call(t, f.r, "/v1/chat/completions", `{"model":"a+a2"}`)
	body := rec.Body.String()
	if rec.Code != http.StatusBadRequest || !strings.Contains(body, `\"a\"`) && !strings.Contains(body, " a ") || !strings.Contains(body, "a2") {
		t.Fatalf("%d %s", rec.Code, body)
	}
	if st := f.s.State(); st.State != "stopped" {
		t.Fatalf("a child started: %+v", st)
	}
	var same *ErrSameFamily
	if _, err := f.r.Resolve("/v1/chat/completions", []byte(`{"model":["a2","a"]}`)); !errors.As(err, &same) || same.Family != "chat" {
		t.Fatalf("%v", err)
	}
}

func TestGroupRouteNotServed(t *testing.T) {
	f := newGroupFixture(t)
	rec := call(t, f.r, "/v1/chat/completions", `{"model":"d+e"}`)
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("%d %s", rec.Code, rec.Body)
	}
}

func TestGroupCommand(t *testing.T) {
	f := newGroupFixture(t)
	x := Entry{ID: "x", Family: "chat", Args: []string{"-model", "{dest:m.gguf}", "-vulkan"}, Options: []string{"context", "parallel"}, Files: []File{{Dest: "m.gguf", Size: 1}}}
	y := Entry{ID: "y", Family: "embed", Args: []string{"-embed", "{dest:e.gguf}"}, Options: []string{"parallel"}, Files: []File{{Dest: "e.gguf", Size: 1}}}
	z := Entry{ID: "z", Family: "listen", Args: []string{"-stt", "{dest:s}", "-vulkan"}, Files: []File{{Dest: "s", Size: 1}}}
	g, err := f.r.group([]string{"z", "x", "y"}, []Entry{x, y, z})
	if err != nil {
		t.Fatal(err)
	}
	got := strings.Join(g.Command("/m", Overrides{Context: 4096, Parallel: 2}), " ")
	if want := "-model /m/m.gguf -embed /m/e.gguf -stt /m/s -vulkan -context 4096 -parallel 2"; got != want {
		t.Fatalf("command %q\nwant    %q", got, want)
	}
	if g.ID != "x+y+z" || !g.Serves("chat") || !g.Serves("decide") || !g.Serves("listen") || g.Serves("image") {
		t.Fatalf("%+v", g)
	}
	if got := strings.Join(g.Command("/m", Overrides{NoVulkan: true}), " "); strings.Contains(got, "-vulkan") {
		t.Fatalf("NoVulkan kept it: %q", got)
	}
}

func TestFoundNameWithPlus(t *testing.T) {
	f := newGroupFixture(t)
	dir := filepath.Join(f.s.root, "gguf")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := tensors.WriteGGUF(filepath.Join(dir, "x+y.gguf"), map[string]any{"general.architecture": "qwen3"}, nil); err != nil {
		t.Fatal(err)
	}
	f.r.Rescan()
	e, err := f.r.Resolve("/v1/chat/completions", []byte(`{"model":"found:x+y.gguf"}`))
	if err != nil || e.ID != "found:x+y.gguf" {
		t.Fatalf("%+v %v", e, err)
	}
}

func TestCatalogRefusesPlusInID(t *testing.T) {
	e := Entry{ID: "a+b", Family: "chat", Name: "x", Args: []string{"-model", "{dest:m}"}, Files: []File{{URL: "https://huggingface.co/x/y/resolve/0123456789012345678901234567890123456789/m", Dest: "m", Size: 1, SHA256: strings.Repeat("0", 64)}}}
	if err := e.check(); err == nil || !strings.Contains(err.Error(), "+") {
		t.Fatalf("%v", err)
	}
}

func TestMemberOfLoadedGroupDoesNotReload(t *testing.T) {
	f := newGroupFixture(t)
	if rec := call(t, f.r, "/v1/chat/completions", `{"model":"a+d"}`); rec.Code != http.StatusOK {
		t.Fatalf("%d %s", rec.Code, rec.Body)
	}
	pid := pidOf(t, f.d) // the group's child writes its last member's pidfile
	for _, c := range []struct{ path, body string }{
		{"/v1/embeddings", `{"model":"d"}`},
		{"/v1/chat/completions", `{"model":"a"}`},
		{"/v1/chat/completions", `{"model":"d+a"}`},
		{"/v1/embeddings", `{}`},
	} {
		rec := call(t, f.r, c.path, c.body)
		if rec.Code != http.StatusOK || rec.Header().Get("X-Fake-Entry") != "a+d" {
			t.Fatalf("%s %s: %d %q %s", c.path, c.body, rec.Code, rec.Header().Get("X-Fake-Entry"), rec.Body)
		}
		if got := pidOf(t, f.d); got != pid || f.s.State().ID != "a+d" {
			t.Fatalf("%s %s reloaded: pid %d → %d, state %+v", c.path, c.body, pid, got, f.s.State())
		}
	}
}

func TestOtherSetLoadsExactlyIt(t *testing.T) {
	f := newGroupFixture(t)
	call(t, f.r, "/v1/chat/completions", `{"model":"a+d"}`)
	rec := call(t, f.r, "/v1/chat/completions", `{"model":"a+e"}`)
	if rec.Code != http.StatusOK || f.s.State().ID != "a+e" {
		t.Fatalf("%d %s %+v", rec.Code, rec.Body, f.s.State())
	}
}

func TestGroupRefusedByChild(t *testing.T) {
	f := newGroupFixture(t)
	bad := fakeEntry(t, "bad", "-fake-fail")
	bad.Family = "image"
	bad.Files = []File{{Dest: "files/bad", Size: 1}}
	writeSized(t, filepath.Join(f.s.root, "files/bad"), 1)
	f.r.cat.Entries = append(f.r.cat.Entries, bad)
	f.r.Rescan()
	rec := call(t, f.r, "/v1/chat/completions", `{"model":"a+bad"}`)
	if rec.Code != http.StatusBadGateway || !strings.Contains(rec.Body.String(), "cannot open the model") {
		t.Fatalf("%d %s", rec.Code, rec.Body)
	}
	if st := f.s.State(); st.State != "failed" {
		t.Fatalf("%+v", st)
	}
	if rec := call(t, f.r, "/v1/chat/completions", `{"model":"a"}`); rec.Code != http.StatusOK {
		t.Fatalf("after a failed group: %d %s", rec.Code, rec.Body)
	}
}

func TestModelsMarksMembers(t *testing.T) {
	f := newGroupFixture(t)
	call(t, f.r, "/v1/chat/completions", `{"model":"a+d"}`)
	rec := httptest.NewRecorder()
	f.r.Models(rec, httptest.NewRequest("GET", "/v1/models", nil))
	var out struct {
		Data []struct {
			ID     string `json:"id"`
			Loaded bool   `json:"loaded"`
		} `json:"data"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	loaded := map[string]bool{}
	for _, d := range out.Data {
		loaded[d.ID] = d.Loaded
	}
	if !loaded["a"] || !loaded["d"] || loaded["b"] || loaded["e"] {
		t.Fatalf("%s", rec.Body)
	}
}

func TestStateMembers(t *testing.T) {
	f := newGroupFixture(t)
	call(t, f.r, "/v1/chat/completions", `{"model":"a+d"}`)
	if m := f.s.State().Members; strings.Join(m, ",") != "a,d" {
		t.Fatalf("group: %v", m)
	}
	call(t, f.r, "/v1/images/generations", `{"model":"b"}`)
	if m := f.s.State().Members; strings.Join(m, ",") != "b" {
		t.Fatalf("single: %v", m)
	}
	f.s.Stop()
	if m := f.s.State().Members; m == nil || len(m) != 0 {
		t.Fatalf("stopped: %#v", m)
	}
}

// The studio's load takes a group as a request's model does, so that a
// client can put its models in the card before its first request.
func TestLoadRouteTakesAGroup(t *testing.T) {
	f := newGroupFixture(t)
	a := newAPIFixtureOn(t, false, f.routerFixture)
	rec := do(t, a.h, "POST", "/studio/api/load", `{"id":"d+a"}`)
	if rec.Code != http.StatusOK || f.s.State().ID != "a+d" {
		t.Fatalf("%d %s %+v", rec.Code, rec.Body, f.s.State())
	}
	if rec := do(t, a.h, "POST", "/studio/api/load", `{"id":"a+a2"}`); rec.Code != http.StatusBadRequest {
		t.Fatalf("same family: %d %s", rec.Code, rec.Body)
	}
	if rec := do(t, a.h, "POST", "/studio/api/load", `{"id":"a+zz"}`); rec.Code != http.StatusNotFound {
		t.Fatalf("unknown member: %d %s", rec.Code, rec.Body)
	}
}

// The service's journal shows each child's output, under the models it
// holds, and each start: a reload between two requests is seen there.
func TestChildOutputReachesTheJournal(t *testing.T) {
	f := newGroupFixture(t)
	var out syncBuffer
	f.s.out = &out
	call(t, f.r, "/v1/chat/completions", `{"model":"a+d"}`)
	got := out.String()
	if !strings.Contains(got, "loading a+d") || !strings.Contains(got, "a+d: fake child starting") {
		t.Fatalf("journal:\n%s", got)
	}
	f.s.Stop()
	if got := out.String(); !strings.Contains(got, "putting a+d away") {
		t.Fatalf("journal:\n%s", got)
	}
}

type syncBuffer struct {
	mu sync.Mutex
	b  strings.Builder
}

func (s *syncBuffer) Write(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.Write(p)
}

func (s *syncBuffer) String() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.String()
}

// An id that names no model, once split, is refused: it never puts away
// the model in the card for a child of nothing.
func TestLoadRouteRefusesEmptyGroup(t *testing.T) {
	f := newGroupFixture(t)
	a := newAPIFixtureOn(t, false, f.routerFixture)
	call(t, f.r, "/v1/chat/completions", `{"model":"a"}`)
	for _, id := range []string{"zz+", "+", "a++zz"} {
		if rec := do(t, a.h, "POST", "/studio/api/load", `{"id":"`+id+`"}`); rec.Code != http.StatusNotFound {
			t.Errorf("%q: %d %s", id, rec.Code, rec.Body)
		}
	}
	if st := f.s.State(); st.ID != "a" || st.State != "ready" {
		t.Fatalf("the card changed: %+v", st)
	}
}

// Loading one model of the group in the card keeps the group.
func TestLoadRouteKeepsTheGroup(t *testing.T) {
	f := newGroupFixture(t)
	a := newAPIFixtureOn(t, false, f.routerFixture)
	call(t, f.r, "/v1/chat/completions", `{"model":"a+d"}`)
	pid := pidOf(t, f.d)
	if rec := do(t, a.h, "POST", "/studio/api/load", `{"id":"d"}`); rec.Code != http.StatusOK || f.s.State().ID != "a+d" || pidOf(t, f.d) != pid {
		t.Fatalf("%d %+v", rec.Code, f.s.State())
	}
}

// A found GGUF with a + in its name can be a member of a group, named in an
// array or in the joined string, and the group is known as loaded.
func TestGroupWithPlusInAFoundName(t *testing.T) {
	f := newGroupFixture(t)
	dir := filepath.Join(f.s.root, "gguf")
	os.MkdirAll(dir, 0o755)
	if err := tensors.WriteGGUF(filepath.Join(dir, "x+y.gguf"), map[string]any{"general.architecture": "qwen3"}, nil); err != nil {
		t.Fatal(err)
	}
	f.r.Rescan()
	for _, body := range []string{`{"model":["found:x+y.gguf","d"]}`, `{"model":"found:x+y.gguf+d"}`, `{"model":"d+found:x+y.gguf"}`} {
		e, err := f.r.Resolve("/v1/chat/completions", []byte(body))
		if err != nil || e.ID != "d+found:x+y.gguf" {
			t.Fatalf("%s: %+v %v", body, e.ID, err)
		}
	}
	// Loaded (by the fake, which takes no -model), a member alone is the group.
	g, _ := f.r.Resolve("/v1/chat/completions", []byte(`{"model":["found:x+y.gguf","d"]}`))
	g.Args = append([]string{"-fake-entry", "d+found:x+y.gguf"}, g.Args...)
	if err := f.s.Load(context.Background(), g); err != nil {
		t.Fatal(err)
	}
	e, err := f.r.Resolve("/v1/embeddings", []byte(`{"model":"d"}`))
	if err != nil || e.ID != "d+found:x+y.gguf" {
		t.Fatalf("member of the loaded group: %+v %v", e.ID, err)
	}
}
