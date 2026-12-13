package krea2

import (
	"fmt"
	"image"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestSigmasDenoise(t *testing.T) {
	for _, d := range []float64{0, 1, 0.99995} {
		if got := SigmasDenoise(8, d); !slices.Equal(got, Sigmas(8)) {
			t.Errorf("denoise %g: %v, want the whole schedule %v", d, got, Sigmas(8))
		}
	}
	// int(8 / 0.7) is 11: the last nine of eleven steps' sigmas.
	if got, want := SigmasDenoise(8, 0.7), Sigmas(11)[3:]; !slices.Equal(got, want) {
		t.Errorf("denoise 0.7: %v, want %v", got, want)
	}
	// Python's 8 / 0.8 is 10, not 9.999…: the denoise stays a float64.
	if got := SigmasDenoise(8, 0.8); len(got) != 9 || got[0] != Sigmas(10)[2] {
		t.Errorf("denoise 0.8: %v, want the last nine of Sigmas(10)", got)
	}
}

// readInput is the picture a recorded run started from, and what LoadImage
// made of it.
func readInput(t *testing.T, f *fixtures, tag string) image.Image {
	t.Helper()
	path := filepath.Join(f.dir, tag, "input.png")
	r, err := os.Open(path)
	if err != nil {
		t.Skipf("no %s: see ref/krea2/README.md", path)
	}
	defer r.Close()
	img, err := png.Decode(r)
	if err != nil {
		t.Fatal(err)
	}
	return img
}

func TestImg2ImgSigmasMatchComfyUI(t *testing.T) {
	f := loadFixtures(t)
	f.shape(t, "img2img/sigmas")
	compare(t, "sigmas", SigmasDenoise(8, 0.7), f.read(t, "img2img/sigmas"), 1e-6)
}

func TestScaleImageIsLoadImage(t *testing.T) {
	f := loadFixtures(t)
	want := f.read(t, "img2img/pixels")
	img := readInput(t, f, "img2img")
	b := img.Bounds()
	compare(t, "pixels", ScaleImage(img, b.Dx(), b.Dy()), want, 0)
}

// The sampler's start from ComfyUI's own encode: process_latent_in, then the
// noise at the first sigma of the tail.
func TestImg2ImgStartMatchesComfyUI(t *testing.T) {
	f := loadFixtures(t)
	enc := f.read(t, "img2img/encoded")
	LatentIn(enc)
	x := TorchCPURandn(7, len(enc))
	compare(t, "init", x, f.read(t, "img2img/init"), 1e-5)
	NoiseScaling(x, enc, f.read(t, "img2img/sigmas")[0])
	compare(t, "x0", x, f.read(t, "img2img/x0"), 1e-5)
}

// The sampler on the shorter schedule, the model's recorded answers played
// back to it.
func TestImg2ImgERSDEReplaysComfyUI(t *testing.T) {
	f := loadFixtures(t)
	replayERSDE(t, f, "img2img", 7)
}

func replayERSDE(t *testing.T, f *fixtures, tag string, seed uint64) {
	sigmas := f.read(t, tag+"/sigmas")
	steps := len(sigmas) - 1
	x0 := f.read(t, tag+"/x0")
	var seen int
	d := func(step int, x []float32, sigma float32) ([]float32, error) {
		compare(t, fmt.Sprintf("x%d", step), x, f.read(t, fmt.Sprintf("%s/x%d", tag, step)), 1e-4)
		seen++
		return f.read(t, fmt.Sprintf("%s/denoised%d", tag, step)), nil
	}
	out, err := SampleERSDE(d, x0, sigmas, NewCUDARandn(seed), nil)
	if err != nil {
		t.Fatal(err)
	}
	if seen != steps {
		t.Fatalf("%d model calls, want %d", seen, steps)
	}
	LatentOut(out)
	compare(t, "latent", out, f.read(t, tag+"/latent"), 1e-4)
}

// The encode of the recorded picture. ComfyUI encodes in fp16.
func TestVAEEncodeMatchesComfyUI(t *testing.T) {
	f := loadFixtures(t)
	needFile(t, VAEPath())
	shape := f.shape(t, "img2img/encoded")
	h, w := shape[3], shape[4]
	v, err := OpenVAE(device(t), VAEPath(), h*w)
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()
	got, err := v.Encode(f.read(t, "img2img/pixels"), h, w)
	if err != nil {
		t.Fatal(err)
	}
	compareRMS(t, "latent", got, f.read(t, "img2img/encoded"), 1e-2)
	compare(t, "latent", got, f.read(t, "img2img/encoded"), 5e-2)
	// The decoder still decodes after the encoder has had the card.
	v.Trim()
	rgb, err := v.Decode(f.read(t, "vae/z"), h, w)
	if err != nil {
		t.Fatal(err)
	}
	compareRMS(t, "decode after encode", rgb, f.read(t, "sample/image"), 1e-2)
}

func TestParametersSayTheDenoise(t *testing.T) {
	r := Request{Prompt: "a cat", Steps: 8, CFG: 1, Seed: 1, Width: 64, Height: 64}
	if s := r.Parameters("m"); strings.Contains(s, "Denoising") {
		t.Errorf("from text: %q", s)
	}
	r.Denoise = 0.7
	if s := r.Parameters("m"); strings.Contains(s, "Denoising") {
		t.Errorf("a denoise without a picture: %q", s)
	}
	r.Image = image.NewNRGBA(image.Rect(0, 0, 64, 64))
	if s := r.Parameters("m"); !strings.Contains(s, ", Denoising strength: 0.7") {
		t.Errorf("from a picture: %q", s)
	}
}

func TestStartSize(t *testing.T) {
	for _, c := range []struct{ w, h, max, ww, wh int }{
		{768, 1024, 1 << 20, 768, 1024},
		{770, 1030, 1 << 20, 768, 1024},
		{4160, 3120, 1 << 20, 1182 / 16 * 16, 886 / 16 * 16},
		{20, 20, 1 << 20, 64, 64},
	} {
		w, h := StartSize(image.NewNRGBA(image.Rect(0, 0, c.w, c.h)), c.max)
		if w != c.ww || h != c.wh || w*h > c.max {
			t.Errorf("%d × %d: %d × %d, want %d × %d", c.w, c.h, w, h, c.ww, c.wh)
		}
	}
}

func TestCheckRefusesWhatTheScheduleCannotBe(t *testing.T) {
	p := &Pipeline{o: Options{MaxPixels: 1 << 20}}
	img := image.NewNRGBA(image.Rect(0, 0, 64, 64))
	ok := Request{Prompt: "a cat", Width: 64, Height: 64, Steps: 8, CFG: 1, Image: img, Denoise: 0.7}
	if err := p.Check(ok); err != nil {
		t.Fatal(err)
	}
	for _, d := range []float64{1e-20, 1e-4, math.NaN(), -0.1, 1.1} {
		r := ok
		r.Denoise = d
		if err := p.Check(r); err == nil {
			t.Errorf("denoise %g taken", d)
		}
	}
	r := ok
	r.Image = nil
	if err := p.Check(r); err == nil {
		t.Error("a denoise of 0.7 without a picture taken")
	}
	// Nothing past the table, whatever the caller asks.
	if got := SigmasDenoise(8, 1e-20); len(got) != 9 {
		t.Errorf("%d sigmas at a denoise of 1e-20", len(got))
	}
}

// A picture a few pixels past the size is cropped around its middle, as
// VAEEncode crops, and not resampled.
func TestStartPixelsCrops(t *testing.T) {
	img := image.NewNRGBA(image.Rect(0, 0, 1030, 770))
	for i := range img.Pix {
		img.Pix[i] = byte(i * 7)
	}
	got := StartPixels(img, 1024, 768)
	for _, at := range [][2]int{{0, 0}, {1023, 767}, {500, 300}} {
		c := img.NRGBAAt(at[0]+3, at[1]+1)
		i := 3 * (at[1]*1024 + at[0])
		if got[i] != float32(c.R)/255 || got[i+2] != float32(c.B)/255 {
			t.Errorf("pixel %v is not the image's at the crop", at)
		}
	}
}
