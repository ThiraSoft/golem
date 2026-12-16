package wan

// Wan 2.1 I2V with InfiniteTalk's audio cross attention against the DiT
// call ref/infinitetalk/dump.py records (the dit stage), which ran in
// float32 on the CPU with the fp8 weights widened and lightx2v unmerged.

import (
	"testing"
	"time"
)

const (
	wan21I2V    = "/mnt/data/dev/ComfyUI/models/diffusion_models/WanVideo/Wan2_1-I2V-14B-480P_fp8_e4m3fn.safetensors"
	lightx2v480 = "/mnt/data/dev/ComfyUI/models/loras/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors"
)

// talkCall is the recorded call's input: the latent then the mask and
// conditioning latent, 36 channels, and its timestep.
func talkCall(t *testing.T, f *fixtures) (x []float32, T, H, W int, ts float32) {
	t.Helper()
	sh := f.shape(t, "dit/x")
	T, H, W = sh[1], sh[2], sh[3]
	x = append(f.read(t, "dit/x"), f.read(t, "dit/y")...)
	return x, T, H, W, f.read(t, "dit/t")[0]
}

func TestTalkDiTMatchesWrapper(t *testing.T) {
	f := loadTalkFixtures(t)
	for _, p := range []string{wan21I2V, infiniteTalkWeights, lightx2v480} {
		needFile(t, p)
	}
	x, T, H, W, ts := talkCall(t, f)
	N := T * H * W / 4
	start := time.Now()
	m, err := OpenTalkDiT(device(t), wan21I2V, infiniteTalkWeights, N, 1<<30, LightRank)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	card, host, cb, hb := m.Placement()
	t.Logf("open %v: %d blocks on the card (%d MB), %d in system memory (%d MB)", time.Since(start), card, cb>>20, host, hb>>20)
	l, err := OpenLoRA(lightx2v480)
	if err != nil {
		t.Fatal(err)
	}
	if err := m.SetLoRA(l, 1); err != nil {
		t.Fatal(err)
	}
	if err := m.SetText(f.read(t, "dit/context")); err != nil {
		t.Fatal(err)
	}
	text, err := m.k.Read(int(m.ctxE), TextLen*ditWidth)
	if err != nil {
		t.Fatal(err)
	}
	compareRMS(t, "text", text, f.read(t, "dit/text"), 0.01)

	m.Audio = f.read(t, "dit/audio")
	for _, b := range []int{0, 1, 20, 39} {
		if err := m.run(x, T, H, W, ts, b); err != nil {
			t.Fatal(err)
		}
		if b == 0 {
			e0, _ := m.k.Read(int(m.e0), 6*ditWidth)
			compareRMS(t, "tproj", e0, f.read(t, "dit/tproj"), 0.01)
		}
		got, err := m.k.Read(int(m.x), N*ditWidth)
		if err != nil {
			t.Fatal(err)
		}
		// The stream drifts to about 2.5 % by block 20 (0.4 % after the
		// first two); the answer, after the head's norm, is held to the 2 %
		// the Wan tests use.
		compareRMS(t, "block"+itoa(b), got, f.read(t, "dit/block"+itoa(b)), 0.03)
	}
	start = time.Now()
	out, err := m.Call(x, T, H, W, ts)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("call %v", time.Since(start))
	head, err := m.k.Read(int(m.out), N*ditHeadOut)
	if err != nil {
		t.Fatal(err)
	}
	compareRMS(t, "head", head, f.read(t, "dit/head"), 0.02)
	compareRMS(t, "out", out, f.read(t, "dit/out"), 0.02)

	// Without its audio the call is not the one recorded.
	m.Audio = nil
	silent, err := m.Call(x, T, H, W, ts)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("the audio moves the answer by %.2f%% (rms)", rmsError(silent, out)*100)
	if rmsError(silent, out) < 1e-3 {
		t.Error("the audio changes nothing")
	}
}

// With no Audio, the talking DiT is Wan 2.1 I2V as OpenDiT runs it, to the
// bit.
func TestTalkDiTWithoutAudioIsWan(t *testing.T) {
	f := loadTalkFixtures(t)
	needFile(t, wan21I2V)
	needFile(t, infiniteTalkWeights)
	x, T, H, W, ts := talkCall(t, f)
	N := T * H * W / 4
	d := device(t)
	call := func(m *DiT) []float32 {
		defer m.Close()
		if err := m.SetText(f.read(t, "dit/context")); err != nil {
			t.Fatal(err)
		}
		out, err := m.Call(x, T, H, W, ts)
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	plain, err := OpenDiT(d, wan21I2V, N, 1<<30)
	if err != nil {
		t.Fatal(err)
	}
	want := call(plain)
	talk, err := OpenTalkDiT(d, wan21I2V, infiniteTalkWeights, N, 1<<30, LightRank)
	if err != nil {
		t.Fatal(err)
	}
	got := call(talk)
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("entry %d: %g, Wan gives %g (rms apart %.4f%%)", i, got[i], want[i], rmsError(got, want)*100)
		}
	}
}

func TestToE4M3(t *testing.T) {
	for b := 0; b < 255; b++ {
		if b == 0x7f {
			continue
		}
		if got := toE4M3(e4m3(byte(b))); got != byte(b) && !(b == 0x80 && got == 0x80) {
			t.Fatalf("%#x (%g) rounds to %#x", b, e4m3(byte(b)), got)
		}
	}
	// Ties go to the even code: halfway between 1 (0x38) and 1.125 (0x39),
	// and between 1.125 and 1.25 (0x3a).
	for _, c := range []struct {
		f    float32
		want byte
	}{{1.0625, 0x38}, {1.1875, 0x3a}, {1.07, 0x39}, {-1.0625, 0xb8}, {500, 0x7e}} {
		if got := toE4M3(c.f); got != c.want {
			t.Errorf("%g rounds to %#x, want %#x", c.f, got, c.want)
		}
	}
	m := &DiT{ignore: []string{"img_emb.", "cross_attn.k_img."}}
	for name, want := range map[string]bool{"img_emb.proj.1": true, "blocks.3.cross_attn.k_img": true,
		"blocks.3.cross_attn.k_img.bias": true, "blocks.3.cross_attn.k": false, "blocks.3.cross_attn.k.bias": false} {
		if m.ignored(name) != want {
			t.Errorf("ignored(%s) is %v", name, !want)
		}
	}
}

// A LoRA's t has room for the prompt's columns when a video has fewer
// tokens than the prompt: they ran into the audio tokens.
func TestLoRATHoldsThePrompt(t *testing.T) {
	m := &DiT{loraRank: LightRank, talk: true}
	var a arena
	m.layout(&a, 72)
	if room := int(m.aud) - int(m.loraT); room < TextLen*3*LightRank {
		t.Errorf("t has %d floats, the prompt's columns take %d", room, TextLen*3*LightRank)
	}
}
