package wan

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/ThiraSoft/golem/vk"
)

func device(t testing.TB) *vk.Device {
	t.Helper()
	d, err := vk.Open()
	if err != nil {
		t.Skipf("no Vulkan device: %v", err)
	}
	t.Cleanup(d.Close)
	return d
}

func needFile(t testing.TB, path string) {
	t.Helper()
	if _, err := os.Stat(path); err != nil {
		t.Skipf("no %s", path)
	}
}

// The conditioning of each recorded prompt. ComfyUI runs umT5 in fp16 on the
// CPU, this in float32 with fp8 weights read as they are: they part by fp16's
// rounding carried through twenty-four layers.
func TestEncoderMatchesComfyUI(t *testing.T) {
	f := loadFixtures(t)
	o := Default()
	needFile(t, o.Encoder)
	tok, err := OpenTokenizer(o.Encoder)
	if err != nil {
		t.Fatal(err)
	}
	e, err := OpenEncoder(device(t), o.Encoder)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	for _, name := range []string{"prompt", "negative", "empty"} {
		raw, err := os.ReadFile(filepath.Join(f.dir, "tokens", name+".json"))
		if err != nil {
			t.Fatal(err)
		}
		var rec struct{ Text string }
		json.Unmarshal(raw, &rec)
		start := time.Now()
		cond, err := e.Encode(tok.Encode(rec.Text))
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("%s: %v", name, time.Since(start))
		compareRMS(t, name, cond, f.read(t, "text/"+name+"/cond"), 0.01)
	}
}
