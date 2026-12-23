package imageio

import (
	"crypto/sha256"
	"fmt"
	"os"
	"testing"
)

// Byte for byte what Pillow's resize(size, BICUBIC) gives, smaller and larger,
// of which only the digests are kept.
func TestResizeBicubicIsPillows(t *testing.T) {
	f, err := os.Open("../testdata/gemma/shapes.png")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	im, err := Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		w, h int
		sum  string
	}{
		{640, 416, "9de9f73ad07259f31ebb12e0229d70abf66957fee6b6cbabb969cceb82c10ac5"},
		{224, 160, "8f9a72ea95db4dae179e08d9119f2895475e7911df3637d95fb43014170e6c9d"},
		{1024, 704, "5dcc8d64cb502c2a53224f68d738b6929f10706c76a032690ab235516f81b264"},
		{640, 96, "f68dd7fde8b98395110afee75c416a67fdbd0db4a9df3d306f343e0fc468bf0f"},
	} {
		got := im.ResizeBicubic(c.w, c.h)
		if sum := fmt.Sprintf("%x", sha256.Sum256(got.Pix)); sum != c.sum {
			t.Errorf("%dx%d is not Pillow's: %s", c.w, c.h, sum)
		}
	}
}
