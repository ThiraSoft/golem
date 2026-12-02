package wan

import (
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// One call of each expert without LoRA on the inputs ComfyUI's first call
// had, against its float32 forward on the CPU (ref/wan/dump.py dit_*).
func TestDiTMatchesComfyUI(t *testing.T) {
	f := loadFixtures(t)
	// Half the blocks streamed from system memory, as at full size.
	cardBlocks = 20
	defer func() { cardBlocks = -1 }()
	o := Default()
	for _, which := range []string{"high", "low"} {
		t.Run(which, func(t *testing.T) {
			path := o.High
			if which == "low" {
				path = o.Low
			}
			needFile(t, path)
			x := f.read(t, "i2v/"+which+"/call0/x")
			ts := f.read(t, "i2v/"+which+"/call0/t")
			ctx := f.read(t, "i2v/"+which+"/call0/ctx")
			sh := f.shape(t, "i2v/"+which+"/call0/x")
			T, H, W := sh[1], sh[2], sh[3]
			start := time.Now()
			m, err := OpenDiT(device(t), path, T*H*W/4, 1<<30)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			card, host, cb, hb := m.Placement()
			t.Logf("open %v: %d blocks on the card (%d MB), %d in system memory (%d MB)", time.Since(start), card, cb>>20, host, hb>>20)
			if err := m.SetText(ctx); err != nil {
				t.Fatal(err)
			}
			text, err := m.k.Read(int(m.ctxE), TextLen*ditWidth)
			if err != nil {
				t.Fatal(err)
			}
			compareRMS(t, "text", text, f.read(t, "dit/"+which+"/text"), 0.01)
			for _, b := range []int{0, 1, 20} {
				if err := m.run(x, T, H, W, ts[0], b); err != nil {
					t.Fatal(err)
				}
				if b == 0 {
					e0, _ := m.k.Read(int(m.e0), 6*ditWidth)
					compareRMS(t, "tproj", e0, f.read(t, "dit/"+which+"/tproj"), 0.01)
				}
				got, err := m.k.Read(int(m.x), T*H*W/4*ditWidth)
				if err != nil {
					t.Fatal(err)
				}
				compareRMS(t, "block"+itoa(b), got, f.read(t, "dit/"+which+"/block"+itoa(b)), 0.02)
			}
			start = time.Now()
			out, err := m.Call(x, T, H, W, ts[0])
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("call %v", time.Since(start))
			compareRMS(t, "out", out, f.read(t, "dit/"+which+"/out"), 0.02)
		})
	}
}

func itoa(i int) string {
	if i < 10 {
		return string(rune('0' + i))
	}
	return itoa(i/10) + string(rune('0'+i%10))
}

// The calls of the recorded sampling, which ran each expert with its LoRA
// through ComfyUI's bypass loader.
func TestDiTLoRAMatchesComfyUI(t *testing.T) {
	f := loadFixtures(t)
	o := Default()
	for _, which := range []string{"high", "low"} {
		t.Run(which, func(t *testing.T) {
			path, lp := o.High, o.LoRAHigh
			if which == "low" {
				path, lp = o.Low, o.LoRALow
			}
			needFile(t, path)
			needFile(t, lp)
			sh := f.shape(t, "i2v/"+which+"/call0/x")
			T, H, W := sh[1], sh[2], sh[3]
			m, err := OpenDiT(device(t), path, T*H*W/4, 1<<30)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			l, err := OpenLoRA(lp)
			if err != nil {
				t.Fatal(err)
			}
			if err := m.SetLoRA(l, 1); err != nil {
				t.Fatal(err)
			}
			if err := m.SetText(f.read(t, "i2v/"+which+"/call0/ctx")); err != nil {
				t.Fatal(err)
			}
			for c := 0; c < 2; c++ {
				call := "i2v/" + which + "/call" + itoa(c) + "/"
				out, err := m.Call(f.read(t, call+"x"), T, H, W, f.read(t, call+"t")[0])
				if err != nil {
					t.Fatal(err)
				}
				compareRMS(t, call+"out", out, f.read(t, call+"out"), 0.02)
			}
		})
	}
}

func TestMaxTokens(t *testing.T) {
	n := MaxTokens(LightRank)
	t.Logf("an expert's arena holds %d tokens: 832 × 480 up to %d frames, 1280 × 720 up to %d", n,
		1+4*(n/(60*104/4)-1), 1+4*(n/(90*160/4)-1))
	if ArenaBytes(n, LightRank) >= 1<<32 || ArenaBytes(n+1, LightRank) < 1<<32 {
		t.Fatal("not the largest")
	}
}

// Combine's change is the sum of each LoRA's at its strength.
func TestCombineAddsTheChanges(t *testing.T) {
	mk := func(name string, rank int, alpha float32, seed float32) *LoRA {
		d := &loraDelta{out: 3, in: 4, rank: rank, alpha: alpha, a: make([]float32, rank*4), b: make([]float32, 3*rank)}
		for i := range d.a {
			d.a[i] = seed + float32(i)/8
		}
		for i := range d.b {
			d.b[i] = seed - float32(i)/16
		}
		return &LoRA{Name: name, deltas: map[string]*loraDelta{"w": d}}
	}
	change := func(d *loraDelta, s float32) []float64 {
		out := make([]float64, d.out*d.in)
		for o := 0; o < d.out; o++ {
			for i := 0; i < d.in; i++ {
				for r := 0; r < d.rank; r++ {
					out[o*d.in+i] += float64(s * d.alpha * d.b[o*d.rank+r] * d.a[r*d.in+i])
				}
			}
		}
		return out
	}
	a, b := mk("a", 64, 1, 0.25), mk("b", 32, 0.5, -0.5)
	c, err := Combine([]*LoRA{a, b}, []float32{1, 0.75})
	if err != nil {
		t.Fatal(err)
	}
	got := change(c.deltas["w"], 1)
	wa, wb := change(a.deltas["w"], 1), change(b.deltas["w"], 0.75)
	for i := range got {
		if d := got[i] - (wa[i] + wb[i]); d > 1e-3 || d < -1e-3 {
			t.Fatalf("entry %d: %g, want %g", i, got[i], wa[i]+wb[i])
		}
	}
	if c.Rank() != 96 {
		t.Errorf("rank %d, want 96", c.Rank())
	}
}

// A LoRA of the kind people train on Wan 2.2: rank 30, with changes to the
// biases and the norms beside its matrices, on the embeddings and the head
// as well as the blocks. GOLEM_WAN_EXTRA_LORA names one in ComfyUI's loras.
func TestExtraLoRA(t *testing.T) {
	name := os.Getenv("GOLEM_WAN_EXTRA_LORA")
	if name == "" {
		t.Skip("GOLEM_WAN_EXTRA_LORA=file to run")
	}
	f := loadFixtures(t)
	o := Default()
	l, err := OpenLoRA(filepath.Join(o.LoRAs, name))
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%s: %d products, %d small tensors, rank %d", l.Name, len(l.deltas), len(l.diffs), l.Rank())
	light, err := OpenLoRA(o.LoRAHigh)
	if err != nil {
		t.Fatal(err)
	}
	c, err := Combine([]*LoRA{light, l}, []float32{1, 0.8})
	if err != nil {
		t.Fatal(err)
	}
	sh := f.shape(t, "i2v/high/call0/x")
	T, H, W := sh[1], sh[2], sh[3]
	m, err := OpenDiTLoRA(device(t), o.High, T*H*W/4, 1<<30, c.Rank())
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if err := m.SetText(f.read(t, "i2v/high/call0/ctx")); err != nil {
		t.Fatal(err)
	}
	x, ts := f.read(t, "i2v/high/call0/x"), f.read(t, "i2v/high/call0/t")[0]
	call := func(l *LoRA) []float32 {
		if err := m.SetLoRA(l, 1); err != nil {
			t.Fatal(err)
		}
		if err := m.SetText(f.read(t, "i2v/high/call0/ctx")); err != nil {
			t.Fatal(err)
		}
		out, err := m.Call(x, T, H, W, ts)
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	both := call(c)
	alone := call(light)
	again := call(c)
	for i := range both {
		if math.IsNaN(float64(both[i])) {
			t.Fatal("NaN")
		}
	}
	t.Logf("the extra LoRA moves the answer by %.2f%% (rms); put on again, %.4f%%", rmsError(both, alone)*100, rmsError(again, both)*100)
	compareRMS(t, "lightx2v alone against ComfyUI", alone, f.read(t, "i2v/high/call0/out"), 0.02)
	if rmsError(again, both) > 1e-6 {
		t.Error("taking a LoRA off does not give the parameters back")
	}
}
