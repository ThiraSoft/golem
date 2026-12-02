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
