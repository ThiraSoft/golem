//go:build k2bench

package krea2

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/ThiraSoft/golem/internal/heavy"
)

func TestNativePicture(t *testing.T) {
	heavy.Skip(t, "Krea 2 FP8 comparison")
	f := loadFixtures(t)
	data, err := os.ReadFile(filepath.Join(f.dir, "accept", "request.json"))
	if err != nil {
		t.Fatal(err)
	}
	var r Request
	if err = json.Unmarshal(data, &r); err != nil {
		t.Fatal(err)
	}
	r.Precision = Precision(os.Getenv("GOLEM_K2_PRECISION"))
	p, err := Open(Options{Keep: true})
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	want := f.read(t, "accept/image")
	type variant struct{ name, speed, way string }
	variants := []variant{{"accept", SpeedNormal, RampDefault}}
	if os.Getenv("GOLEM_K2_RAMPS") == "1" {
		for _, way := range []string{RampDefault, RampRestart, RampHist1, RampKeep} {
			name := "ramp"
			if way != "" {
				name += "-" + way
			}
			variants = append(variants, variant{name, SpeedRamp, way})
		}
	}
	for _, v := range variants {
		r.Speed, r.RampWay = v.speed, v.way
		for i := 0; i < 4; i++ {
			start := time.Now()
			img, tm, err := p.Generate(r, nil)
			if err != nil {
				t.Fatal(err)
			}
			elapsed := time.Since(start)
			t.Logf("%s run %d total %v encode %v load %v sample %v decode %v PSNR %.2f dB", v.name, i, elapsed, tm.Encode, tm.Load, tm.Sample, tm.Decode, psnr(img, want))
			if out := os.Getenv("GOLEM_KREA2_OUT"); out != "" && i == 3 {
				writePNG(t, filepath.Join(out, v.name+".png"), img)
			}
		}
	}
}
