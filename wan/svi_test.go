package wan

import (
	"image"
	"os"
	"testing"
)

// A latent goes through its file as it was, and keepLatent and motion take
// the last frames channel by channel.
func TestLatentFile(t *testing.T) {
	T, h, w := 5, 2, 3
	x := make([]float32, 16*T*h*w)
	for i := range x {
		x[i] = float32(i) * 0.5
	}
	anchor := make([]float32, 16*h*w)
	for i := range anchor {
		anchor[i] = -float32(i)
	}
	l := keepLatent(x, anchor, T, h, w, 4)
	data, err := l.MarshalBinary()
	if err != nil {
		t.Fatal(err)
	}
	var back Latent
	if err := back.UnmarshalBinary(data); err != nil {
		t.Fatal(err)
	}
	if back.T != 4 || back.H != h || back.W != w || len(back.Anchor) != len(anchor) {
		t.Fatalf("read back %d × %d × %d, anchor %d", back.T, back.H, back.W, len(back.Anchor))
	}
	for i := range anchor {
		if back.Anchor[i] != anchor[i] {
			t.Fatalf("anchor %d: %g, want %g", i, back.Anchor[i], anchor[i])
		}
	}
	hw := h * w
	m := back.motion(2)
	for c := 0; c < 16; c++ {
		for k := 0; k < 2; k++ {
			for i := 0; i < hw; i++ {
				want := x[(c*T+T-2+k)*hw+i]
				if got := m[(c*2+k)*hw+i]; got != want {
					t.Fatalf("motion channel %d frame %d: %g, want %g", c, k, got, want)
				}
			}
		}
	}
	if err := back.UnmarshalBinary(data[:len(data)-4]); err == nil {
		t.Error("a short file read")
	}
	l.Anchor = nil
	data, _ = l.MarshalBinary()
	if err := back.UnmarshalBinary(data); err != nil || back.Anchor != nil {
		t.Errorf("no anchor: %v, %d", err, len(back.Anchor))
	}
}

// A second tiny clip going on from the first, against ComfyUI running
// KJNodes' WanImageToVideoSVIPro with lightx2v at 0.5 and 1 and SVI's LoRAs
// (ref/wan/dump.py, stages svi_high and svi_low).
//
// The conditioning is ComfyUI's to 0.01%, a call of the high expert 1%
// (0.1-0.5% with lightx2v alone: the change has three times its rank, its
// operand fp16). A call of the low expert is 5%, the same over every latent
// frame, at the strengths where it is least (lightx2v or SVI ten percent
// off moves it to 5.5-8%): not found where it comes from. The frames end
// 2.7% from ComfyUI's, as the first clip's 2.8%.
func TestSVIMatchesComfyUI(t *testing.T) {
	f := loadFixtures(t)
	if !f.has("svi/frames") {
		t.Skip("no SVI fixtures: ref/wan/dump.py svi_high svi_low")
	}
	o := Default()
	needFile(t, o.SVIHigh)
	needFile(t, o.SVILow)
	fh, err := os.Open("../assets/krea2-golem.jpg")
	if err != nil {
		t.Skip(err)
	}
	img, _, err := image.Decode(fh)
	fh.Close()
	if err != nil {
		t.Fatal(err)
	}
	frames, _, _ := videoFrames(f, t, "vae/cond_video")
	prev := f.read(t, "i2v/latent_low")
	latentIn(prev)
	motion := &Latent{T: 3, H: 8, W: 12, Frames: prev}

	p, err := Open(o)
	if err != nil {
		t.Skip(err)
	}
	defer p.Close()
	p.probe = func(name string, x []float32) {
		switch name {
		case "cond":
			want := f.read(t, "svi/high/call0/x")
			n := len(want) / 36
			compareRMS(t, "mask", x[16*n:20*n], want[16*n:20*n], 0)
			compareRMS(t, "anchor, motion and zeros", x[20*n:], want[20*n:], 0.01)
		case "v0", "v1", "v2", "v3":
			call := map[string]string{"v0": "high/call0", "v1": "high/call1", "v2": "low/call0", "v3": "low/call1"}[name]
			tol := 0.015
			if name == "v2" || name == "v3" {
				tol = 0.08
			}
			compareRMS(t, name, x, f.read(t, "svi/"+call+"/out"), tol)
		case "high":
			want := f.read(t, "svi/latent_high")
			s := Sigmas(4, Shift)[2]
			latentIn(want)
			for i := range want {
				want[i] *= 1 - s
			}
			latentOut(want)
			compareRMS(t, "latent after the high expert", x, want, 0.005)
		case "low":
			compareRMS(t, "latent after the low expert", x, f.read(t, "svi/latent_low"), 0.075)
		}
	}
	var got []float32
	var handed *Latent
	_, err = p.Generate(Request{Image: img, Prompt: "a clay golem reading a book at a desk turns a page and looks up, camera slowly pushes in",
		Width: 96, Height: 64, Frames: 9, Seed: 8, start: frames[0], Motion: motion, Latent: func(l *Latent) { handed = l }},
		func(i int, fr *image.NRGBA) error {
			for j := 0; j < len(fr.Pix); j += 4 {
				got = append(got, float32(fr.Pix[j])/255, float32(fr.Pix[j+1])/255, float32(fr.Pix[j+2])/255)
			}
			return nil
		}, nil)
	if err != nil {
		t.Fatal(err)
	}
	want := f.read(t, "svi/frames")
	per := 64 * 96 * 3
	if len(got) != len(want)-5*per {
		t.Fatalf("%d frames emitted, want the %d past the first 5", len(got)/per, len(want)/per-5)
	}
	compareRMS(t, "new frames", got, want[5*per:], 0.04)
	if handed == nil || handed.T != 3 || handed.Anchor == nil {
		t.Fatalf("latent handed on: %+v", handed)
	}
	anchor := f.read(t, "svi/anchor")
	latentIn(anchor)
	compareRMS(t, "anchor handed on", handed.Anchor, anchor, 0.01)
}
