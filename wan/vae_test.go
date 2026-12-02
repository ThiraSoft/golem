package wan

import (
	"testing"
	"time"
)

func videoFrames(f *fixtures, t *testing.T, name string) ([][]float32, int, int) {
	sh := f.shape(t, name)
	all := f.read(t, name)
	n, h, w := sh[0], sh[1], sh[2]
	frames := make([][]float32, n)
	for i := range frames {
		frames[i] = all[i*h*w*3 : (i+1)*h*w*3]
	}
	return frames, h, w
}

// The encoder on the tiny clip's conditioning video and on a clip with
// motion, and the decoder on that clip's latent, against ComfyUI's float32
// VAE on the CPU.
func TestVAEMatchesComfyUI(t *testing.T) {
	f := loadFixtures(t)
	o := Default()
	needFile(t, o.VAE)
	v, err := OpenVAE(device(t), o.VAE, 64, 96)
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()
	for _, name := range []string{"cond", "wave"} {
		frames, h, w := videoFrames(f, t, "vae/"+name+"_video")
		start := time.Now()
		lat, err := v.Encode(frames, h, w)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("%s: encode %d frames %v", name, len(frames), time.Since(start))
		compareRMS(t, name+" latent", lat, f.read(t, "vae/"+name+"_latent"), 0.01)
	}
	sh := f.shape(t, "vae/wave_latent")
	want := f.read(t, "vae/wave_frames")
	got := make([]float32, 0, len(want))
	start := time.Now()
	err = v.Decode(f.read(t, "vae/wave_latent"), sh[1], sh[2], sh[3], func(i int, rgb []float32) error {
		got = append(got, rgb...)
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("decode %v", time.Since(start))
	compareRMS(t, "wave frames", got, want, 0.01)
}

// The encoder skips its first two levels past a run of equal frames; the
// latent must be, to the bit, the one it gives running them.
func TestVAESteadyFramesExact(t *testing.T) {
	o := Default()
	needFile(t, o.VAE)
	H, W, F := 64, 96, 61
	v, err := OpenVAE(device(t), o.VAE, H, W)
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()
	frames := make([][]float32, F)
	first := make([]float32, 3*H*W)
	for i := range first {
		first[i] = float32(i%97) / 97
	}
	frames[0] = first
	for i := 1; i < F; i++ {
		g := make([]float32, 3*H*W)
		for j := range g {
			g[j] = 0.5
		}
		frames[i] = g
	}
	noSteady = true
	again, err := v.Encode(frames, H, W)
	if err != nil {
		t.Fatal(err)
	}
	noSteady = false
	skipped, err := v.Encode(frames, H, W)
	if err != nil {
		t.Fatal(err)
	}
	noSteady = true
	defer func() { noSteady = false }()
	full, err := v.Encode(frames, H, W)
	if err != nil {
		t.Fatal(err)
	}
	for i := range full {
		if full[i] != again[i] {
			t.Fatalf("not deterministic: value %d: %g then %g", i, again[i], full[i])
		}
	}
	for i := range full {
		if full[i] != skipped[i] {
			t.Fatalf("value %d: %g skipping, %g not", i, skipped[i], full[i])
		}
	}
}
