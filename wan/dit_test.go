package wan

import (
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
