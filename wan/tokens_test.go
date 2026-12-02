package wan

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestTokens(t *testing.T) {
	path := Default().Encoder
	if _, err := os.Stat(path); err != nil {
		t.Skipf("no encoder: %v", err)
	}
	tok, err := OpenTokenizer(path)
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"prompt", "negative", "empty"} {
		raw, err := os.ReadFile(filepath.Join("..", "testdata", "wan", "tokens", name+".json"))
		if err != nil {
			t.Skipf("no recording: %v", err)
		}
		var rec struct {
			Text string
			IDs  []int32
		}
		if err := json.Unmarshal(raw, &rec); err != nil {
			t.Fatal(err)
		}
		want := rec.IDs
		for len(want) > 0 && want[len(want)-1] == 0 {
			want = want[:len(want)-1]
		}
		got := tok.Encode(rec.Text)
		if !slices.Equal(got, want) {
			t.Errorf("%s: got %v\nwant %v", name, got, want)
		}
	}
}
