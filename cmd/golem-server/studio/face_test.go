package studio

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/coder/websocket"
)

func TestFaceEntry(t *testing.T) {
	e, ok := Embedded().Find("tha3")
	if !ok {
		t.Fatal("no tha3")
	}
	args := strings.Join(e.Args, " ")
	if e.Family != "face" || !strings.Contains(args, "-face {dest:") || !strings.Contains(args, "-vulkan") {
		t.Fatalf("%+v", e)
	}
	names := map[string]bool{}
	for _, f := range e.Files {
		if len(f.SHA256) != 64 || f.Size == 0 || !strings.HasPrefix(f.URL, "https://github.com/ThiraSoft/golem/releases/download/face-assets/") {
			t.Fatalf("file %+v", f)
		}
		names[filepath.Base(f.Dest)] = true
	}
	for _, n := range append([]string{"editor.safetensors", "face_morpher.safetensors", "two_algo_face_body_rotator.safetensors",
		"eyebrow_decomposer.safetensors", "eyebrow_morphing_combiner.safetensors", "eye_upscaler.safetensors"}, faceAssets...) {
		if !names[n] {
			t.Fatalf("no %s among %v", n, names)
		}
	}
}

func TestFaceRoutesResolve(t *testing.T) {
	for _, p := range []string{"/v1/face/live", "/v1/face/emotions"} {
		if f := FamilyOf(p); f != "face" {
			t.Errorf("FamilyOf(%q) = %q", p, f)
		}
	}
}

// faceFixture is routerFixture with a face entry f on disk beside a (chat).
func faceFixture(t *testing.T) (*routerFixture, Entry) {
	f := newRouterFixture(t, time.Minute)
	e := fakeEntry(t, "f")
	e.Family = "face"
	e.Files = []File{{Dest: "files/f", Size: 1}}
	writeSized(t, filepath.Join(f.s.root, "files/f"), 1)
	f.r.cat.Entries = append(f.r.cat.Entries, e)
	f.r.Rescan()
	return f, e
}

func dialFace(t *testing.T, srv *httptest.Server, model string) *websocket.Conn {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	c, _, err := websocket.Dial(ctx, "ws"+strings.TrimPrefix(srv.URL, "http")+"/v1/face/live?model="+model, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.CloseNow() })
	return c
}

func readFrame(c *websocket.Conn, within time.Duration) (string, error) {
	ctx, cancel := context.WithTimeout(context.Background(), within)
	defer cancel()
	_, b, err := c.Read(ctx)
	return string(b), err
}

// An open face does not keep another family from the card: the change
// goes ahead at once, and the face's socket closes.
func TestFaceSocketDoesNotHoldTheCard(t *testing.T) {
	f, _ := faceFixture(t)
	srv := httptest.NewServer(f.r)
	defer srv.Close()
	c := dialFace(t, srv, "f")
	if fr, err := readFrame(c, 2*time.Second); err != nil || !strings.HasPrefix(fr, "f frame") {
		t.Fatalf("%q %v", fr, err)
	}
	done := make(chan *http.Response, 1)
	go func() {
		resp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(`{"model":"a"}`))
		if err != nil {
			done <- nil
			return
		}
		done <- resp
	}()
	select {
	case resp := <-done:
		if resp == nil || resp.Header.Get("X-Fake-Entry") != "a" {
			t.Fatalf("chat: %v", resp)
		}
		resp.Body.Close()
	case <-time.After(5 * time.Second):
		t.Fatal("the chat model waits for the open face")
	}
	for {
		if _, err := readFrame(c, 3*time.Second); err != nil {
			if strings.Contains(err.Error(), "deadline") {
				t.Fatal("the face's socket stays open after its child was put away")
			}
			break
		}
	}
}

// What the client sends keeps the child; the frames alone do not.
func TestFaceMessagesCountAsActivity(t *testing.T) {
	f, _ := faceFixture(t)
	srv := httptest.NewServer(f.r)
	defer srv.Close()
	c := dialFace(t, srv, "f")
	go func() {
		for {
			if _, _, err := c.Read(context.Background()); err != nil {
				return
			}
		}
	}()
	startIdle(t, f.r, 300*time.Millisecond)
	for range 10 {
		if err := c.Write(context.Background(), websocket.MessageText, []byte(`{"type":"thinking","on":true}`)); err != nil {
			t.Fatal(err)
		}
		time.Sleep(100 * time.Millisecond)
	}
	if st := f.s.State(); st.State != "ready" {
		t.Fatalf("put away while the client talks: %+v", st)
	}
	time.Sleep(time.Second)
	if st := f.s.State(); st.State != "stopped" {
		t.Fatalf("kept by its frames alone: %+v", st)
	}
}

func TestFaceJoinsAGroup(t *testing.T) {
	f, _ := faceFixture(t)
	e, err := f.r.resolve("/v1/face/live", []string{"a+f"})
	if err != nil || len(e.Members) != 2 || !e.Serves("face") || !e.Serves("chat") {
		t.Fatalf("%+v %v", e, err)
	}
}

func TestFaceAssetsServed(t *testing.T) {
	root := t.TempDir()
	dir := filepath.Join(root, filepath.FromSlash(faceAssetDir))
	os.MkdirAll(dir, 0o755)
	os.WriteFile(filepath.Join(dir, "morgane.png"), []byte("\x89PNG\r\n\x1a\nfake"), 0o644)
	os.WriteFile(filepath.Join(dir, "nyx.wav"), []byte("RIFF\x00\x00\x00\x00WAVEfmt "), 0o644)
	os.WriteFile(filepath.Join(dir, "editor.safetensors"), []byte("x"), 0o644)
	h := faceAssetHandler(root)
	for path, want := range map[string]int{
		"/studio/face/morgane.png":        200,
		"/studio/face/nyx.wav":            200,
		"/studio/face/morgane_hd.png":     404, // not downloaded
		"/studio/face/editor.safetensors": 404,
		"/studio/face/..%2fx":             404,
	} {
		rec := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodGet, path, nil)
		req.SetPathValue("name", strings.TrimPrefix(req.URL.Path, "/studio/face/"))
		h(rec, req)
		if rec.Code != want {
			body, _ := io.ReadAll(rec.Body)
			t.Errorf("%s: %d %s, want %d", path, rec.Code, body, want)
		}
	}
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodGet, "/studio/face/nyx.wav", nil)
	req.SetPathValue("name", "nyx.wav")
	h(rec, req)
	if ct := rec.Header().Get("Content-Type"); ct != "audio/wav" && ct != "audio/x-wav" {
		t.Errorf("nyx.wav served as %q", ct)
	}
}

// Another site's page cannot open a face: browsers send the socket's
// upgrade without asking, so the studio checks where it comes from.
func TestFaceRefusesOtherSites(t *testing.T) {
	f, _ := faceFixture(t)
	srv := httptest.NewServer(f.r)
	defer srv.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	ws := "ws" + strings.TrimPrefix(srv.URL, "http") + "/v1/face/live?model=f"
	_, resp, err := websocket.Dial(ctx, ws, &websocket.DialOptions{HTTPHeader: http.Header{"Origin": {"https://elsewhere.example"}}})
	if err == nil || resp == nil || resp.StatusCode != http.StatusForbidden {
		t.Fatalf("another site's face: %v %v", resp, err)
	}
	if st := f.s.State(); st.State != "stopped" {
		t.Fatalf("another site's face loaded %+v", st)
	}
	c, _, err := websocket.Dial(ctx, ws, &websocket.DialOptions{HTTPHeader: http.Header{"Origin": {srv.URL}}})
	if err != nil {
		t.Fatalf("the studio's own page: %v", err)
	}
	c.CloseNow()
}
