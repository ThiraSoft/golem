package wan

import (
	"math/rand"
	"os"
	"testing"
	"time"

	"github.com/ThiraSoft/golem/vk"
)

// TestStepProfile times a call of the high-noise expert at 832 × 480 and 81
// frames (32760 tokens) part by part, and one block on the card and one in
// system memory step by step. GOLEM_WAN_PROFILE=1 runs it: it takes the card.
func TestStepProfile(t *testing.T) {
	if os.Getenv("GOLEM_WAN_PROFILE") == "" {
		t.Skip("GOLEM_WAN_PROFILE=1 to run")
	}
	o := Default()
	needFile(t, o.High)
	T, H, W := 21, 60, 104
	d := device(t)
	var early *LoRA
	if os.Getenv("GOLEM_WAN_LORA_FIRST") != "" {
		var err error
		if early, err = OpenLoRA(o.LoRAHigh); err != nil {
			t.Fatal(err)
		}
	}
	m, err := OpenDiT(d, o.High, T*H*W/4, 512<<20)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	card, host, cb, hb := m.Placement()
	t.Logf("%d blocks on the card (%d MB), %d in system memory (%d MB)", card, cb>>20, host, hb>>20)
	if early != nil {
		if err := m.SetLoRA(early, 1); err != nil {
			t.Fatal(err)
		}
	} else if os.Getenv("GOLEM_WAN_LORA") != "" {
		l, err := OpenLoRA(o.LoRAHigh)
		if err != nil {
			t.Fatal(err)
		}
		if err := m.SetLoRA(l, 1); err != nil {
			t.Fatal(err)
		}
	}
	rng := rand.New(rand.NewSource(1))
	ctx := make([]float32, TextLen*ditTextIn)
	for i := range ctx[:30*ditTextIn] {
		ctx[i] = float32(rng.NormFloat64()) * 0.1
	}
	if err := m.SetText(ctx); err != nil {
		t.Fatal(err)
	}
	x := make([]float32, ditIn*T*H*W)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	for run := 0; run < 2; run++ {
		m.partTimes = []time.Duration{}
		start := time.Now()
		if _, err := m.Call(x, T, H, W, 937.5); err != nil {
			t.Fatal(err)
		}
		total := time.Since(start)
		pt := m.partTimes
		var cardT, hostT time.Duration
		for i := 0; i < ditBlocks; i++ {
			if i < card {
				cardT += pt[i+1]
			} else {
				hostT += pt[i+1]
			}
		}
		t.Logf("call %v: head %v, blocks on the card %v (%v each), in system memory %v, tail %v",
			total.Round(time.Millisecond), pt[0].Round(time.Millisecond), cardT.Round(time.Millisecond),
			(cardT / time.Duration(max(card, 1))).Round(time.Millisecond), hostT.Round(time.Millisecond),
			pt[len(pt)-1].Round(time.Millisecond))
	}
	m.partTimes = nil
	for _, b := range []int{0, ditBlocks - 1} {
		tl, err := d.NewTimeline(256)
		if err != nil {
			t.Fatal(err)
		}
		p, err := m.k.Compile(func(r *vk.Recorder) {
			tl.Reset(r)
			m.timeline = tl
			tl.Stamp(r, "start")
			m.recordBlock(r, b, uint32(T*H*W/4))
			m.timeline = nil
		})
		if err != nil {
			t.Fatal(err)
		}
		start := time.Now()
		if err := p.Run(); err != nil {
			t.Fatal(err)
		}
		total := time.Since(start)
		rep, err := tl.Report(total)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("block %d:\n%s", b, rep)
		p.Close()
		tl.Close()
	}
}

// TestLoadTime opens each expert and says how long it took.
func TestLoadTime(t *testing.T) {
	if os.Getenv("GOLEM_WAN_PROFILE") == "" {
		t.Skip("GOLEM_WAN_PROFILE=1 to run")
	}
	o := Default()
	d := device(t)
	for _, path := range []string{o.High, o.Low} {
		start := time.Now()
		m, err := OpenDiT(d, path, 32760, 512<<20)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("%s: %v", path, time.Since(start))
		m.Close()
	}
}

// TestVAEProfile times the encoder on a conditioning video and the decoder
// on a latent, at 832 × 480 and 81 frames.
func TestVAEProfile(t *testing.T) {
	if os.Getenv("GOLEM_WAN_PROFILE") == "" {
		t.Skip("GOLEM_WAN_PROFILE=1 to run")
	}
	o := Default()
	H, W, F := 480, 832, 81
	v, err := OpenVAE(device(t), o.VAE, H, W)
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()
	frames := make([][]float32, F)
	grey := make([]float32, 3*H*W)
	for i := range grey {
		grey[i] = 0.5
	}
	for i := range frames {
		frames[i] = grey
	}
	v.times = map[string]time.Duration{}
	start := time.Now()
	lat, err := v.Encode(frames, H, W)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("encode %v: %v", time.Since(start), v.times)
	v.times = map[string]time.Duration{}
	start = time.Now()
	if err := v.Decode(lat, 21, H/8, W/8, func(int, []float32) error { return nil }); err != nil {
		t.Fatal(err)
	}
	t.Logf("decode %v: %v", time.Since(start), v.times)

	// One frame of the decoder's top two levels, step by step.
	tl, err := v.k.Device().NewTimeline(512)
	if err != nil {
		t.Fatal(err)
	}
	defer tl.Close()
	b := v.bufs
	p, err := v.k.Compile(func(r *vk.Recorder) {
		tl.Reset(r)
		v.timeline = tl
		tl.Stamp(r, "start")
		h, w := uint32(H/2), uint32(W/2)
		v.conv2d(r, v.dUps[7].(*vconv), 0, h, w, v.outB, b[0], vk.K2None, v.dUps[7].(*vconv).bias, true, false)
		for i := 8; i < 11; i++ {
			b = v.residual(r, b, v.dUps[i].(vres), h, w)
		}
		h, w = uint32(H), uint32(W)
		v.conv2d(r, v.dUps[11].(*vconv), 0, h, w, b[0], b[1], vk.K2None, v.dUps[11].(*vconv).bias, true, false)
		b = [3]uint32{b[1], b[0], b[2]}
		for i := 12; i < 15; i++ {
			b = v.residual(r, b, v.dUps[i].(vres), h, w)
		}
		v.norm(r, b[0], b[1], 96, h, w, v.dHeadGamma, true)
		v.causal(r, v.dHead, h, w, b[1], b[2], vk.K2None)
		v.timeline = nil
	})
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	start = time.Now()
	if err := p.Run(); err != nil {
		t.Fatal(err)
	}
	rep, err := tl.Report(time.Since(start))
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("top two levels, one frame:\n%s", rep)
}

func TestLoRALoadTime(t *testing.T) {
	if os.Getenv("GOLEM_WAN_PROFILE") == "" {
		t.Skip("GOLEM_WAN_PROFILE=1 to run")
	}
	o := Default()
	for _, p := range []string{o.LoRAHigh, o.LoRALow} {
		start := time.Now()
		if _, err := OpenLoRA(p); err != nil {
			t.Fatal(err)
		}
		t.Logf("%s: %v", p, time.Since(start))
	}
	d := device(t)
	m, err := OpenDiT(d, o.High, 32760, 512<<20)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	l, _ := OpenLoRA(o.LoRAHigh)
	start := time.Now()
	if err := m.SetLoRA(l, 1); err != nil {
		t.Fatal(err)
	}
	t.Logf("SetLoRA: %v", time.Since(start))
}
