package wan

import (
	"image"
	_ "image/jpeg"
	"os"
	"testing"
)

// The tiny clip ComfyUI recorded (ref/wan/dump.py): 96 × 64, 9 frames, four
// steps with the LoRAs, seed 7, from the start image to the frames.
//
// Each call is 0.1-0.5% from ComfyUI's float32 forward on the same inputs
// (dit_test.go); the low-noise expert takes the high one's small part and
// makes it 0.7% and then 2% of its answer, and the frames end 2.8% (rms)
// from ComfyUI's, about 39 dB. The start image is fed as ComfyUI resized it:
// Go's JPEG decoder is not libjpeg's, which on this picture's 11-fold
// bilinear shrink is 1% (rms) of the frame.
func TestPipelineMatchesComfyUI(t *testing.T) {
	f := loadFixtures(t)
	f.shape(t, "i2v/frames")
	fh, err := os.Open("../assets/krea2-golem.jpg")
	if err != nil {
		t.Skip(err)
	}
	img, _, err := image.Decode(fh)
	fh.Close()
	if err != nil {
		t.Fatal(err)
	}
	// The start frame against WanImageToVideo's resize.
	frames, _, _ := videoFrames(f, t, "vae/cond_video")
	compareRMS(t, "start frame (Go's JPEG decoder against PIL's)", StartFrame(img, 96, 64), frames[0], 0.02)

	p, err := Open(Default())
	if err != nil {
		t.Skip(err)
	}
	defer p.Close()
	p.probe = func(name string, x []float32) {
		switch name {
		case "cond":
			want := f.read(t, "i2v/high/call0/x")
			n := len(want) / 36
			compareRMS(t, "mask", x[16*n:20*n], want[16*n:20*n], 0)
			compareRMS(t, "image latent", x[20*n:], want[20*n:], 0.01)
		case "v0", "v1", "v2", "v3":
			call := map[string]string{"v0": "high/call0", "v1": "high/call1", "v2": "low/call0", "v3": "low/call1"}[name]
			compareRMS(t, name, x, f.read(t, "i2v/"+call+"/out"), 0.03)
		case "high":
			// KSamplerAdvanced hands the latent on divided by 1 - sigma
			// (inverse_noise_scaling), and the next one scales it back.
			want := f.read(t, "i2v/latent_high")
			s := Sigmas(4, Shift)[2]
			latentIn(want)
			for i := range want {
				want[i] *= 1 - s
			}
			latentOut(want)
			compareRMS(t, "latent after the high expert", x, want, 0.02)
		case "low":
			compareRMS(t, "latent after the low expert", x, f.read(t, "i2v/latent_low"), 0.03)
		}
	}
	var got []float32
	tm, err := p.Generate(Request{Image: img, Prompt: "a clay golem reading a book at a desk turns a page and looks up, camera slowly pushes in",
		Width: 96, Height: 64, Frames: 9, Seed: 7, start: frames[0]}, func(i int, fr *image.NRGBA) error {
		for j := 0; j < len(fr.Pix); j += 4 {
			got = append(got, float32(fr.Pix[j])/255, float32(fr.Pix[j+1])/255, float32(fr.Pix[j+2])/255)
		}
		return nil
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%+v", tm)
	compareRMS(t, "frames", got, f.read(t, "i2v/frames"), 0.04)
}

// TestPreviewShrinksOnce: golem-server resolves a request before Generate
// resolves it again, and a preview of 832 × 480 is 496 × 288, not 304 × 176.
func TestPreviewShrinksOnce(t *testing.T) {
	p := &Pipeline{}
	r := Request{Width: 832, Height: 480, Preview: true, NoLoRA: true, start: []float32{0}}
	for i := 0; i < 2; i++ {
		if err := p.Resolve(&r); err != nil {
			t.Fatal(err)
		}
	}
	if r.Width != 496 || r.Height != 288 {
		t.Fatalf("a preview of 832 × 480 resolved twice is %d × %d, want 496 × 288", r.Width, r.Height)
	}
}
