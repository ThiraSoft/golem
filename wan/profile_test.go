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
	m, err := OpenDiT(d, o.High, T*H*W/4, 512<<20)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	card, host, cb, hb := m.Placement()
	t.Logf("%d blocks on the card (%d MB), %d in system memory (%d MB)", card, cb>>20, host, hb>>20)
	if os.Getenv("GOLEM_WAN_LORA") != "" {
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
