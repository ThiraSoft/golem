package studio

import (
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestListLoRAs(t *testing.T) {
	root := t.TempDir()
	dir := filepath.Join(root, "models", "loras")
	os.MkdirAll(filepath.Join(dir, "sub"), 0o755)
	os.WriteFile(filepath.Join(dir, "b.safetensors"), make([]byte, 20), 0o644)
	os.WriteFile(filepath.Join(dir, "A.safetensors"), make([]byte, 10), 0o644)
	os.WriteFile(filepath.Join(dir, "put_loras_here"), nil, 0o644)
	os.WriteFile(filepath.Join(dir, "sub", "c.safetensors"), nil, 0o644)
	other := filepath.Join(t.TempDir(), "linked.safetensors")
	os.WriteFile(other, make([]byte, 5), 0o644)
	os.Symlink(other, filepath.Join(dir, "linked.safetensors"))
	got, err := ListLoRAs(root)
	if err != nil {
		t.Fatal(err)
	}
	want := []LoRAFile{{"A.safetensors", 10}, {"b.safetensors", 20}, {"linked.safetensors", 5}}
	if len(got) != len(want) {
		t.Fatalf("got %+v", got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("got %+v, want %+v", got, want)
		}
	}
}

func TestListLoRAsNoDir(t *testing.T) {
	got, err := ListLoRAs(t.TempDir())
	if err != nil || len(got) != 0 {
		t.Fatalf("%+v %v", got, err)
	}
}

func TestLoRAsRoute(t *testing.T) {
	a := newAPIFixtureOn(t, true, newRouterFixture(t, time.Minute))
	dir := filepath.Join(a.root, "models", "loras")
	os.MkdirAll(dir, 0o755)
	os.WriteFile(filepath.Join(dir, "x.safetensors"), make([]byte, 3), 0o644)
	rec := do(t, a.h, "GET", "/studio/api/loras", "")
	if rec.Code != http.StatusOK {
		t.Fatalf("%d %s", rec.Code, rec.Body)
	}
	var got struct {
		LoRAs []LoRAFile `json:"loras"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &got); err != nil || len(got.LoRAs) != 1 || got.LoRAs[0].Name != "x.safetensors" {
		t.Fatalf("%s (%v)", rec.Body, err)
	}
}
