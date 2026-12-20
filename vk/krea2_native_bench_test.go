//go:build k2bench

package vk

import (
	"fmt"
	"github.com/ThiraSoft/golem/internal/heavy"
	"math"
	"math/rand"
	"os"
	"sort"
	"testing"
	"time"
)

func TestK2NativeProjection(t *testing.T) {
	heavy.Skip(t, "DiT projections")
	const n = 3098
	for _, shape := range [][2]int{{16384, 6144}, {6144, 16384}, {6144, 6144}, {1536, 6144}} {
		out, in := shape[0], shape[1]
		t.Run(fmt.Sprintf("%dx%d", out, in), func(t *testing.T) {
			r := rand.New(rand.NewSource(42))
			k := newK2(t, n*in/2+n*out, nil)
			if !k.d.Float8() {
				t.Fatal("requires FP8 cooperative matrices")
			}
			if err := k.SetPrecision(K2Precision(os.Getenv("GOLEM_K2_PRECISION"))); err != nil {
				t.Fatal(err)
			}
			weights := randomFP8(r, out*in)
			w, err := k.AddWeights(weights)
			if err != nil {
				t.Fatal(err)
			}
			x := make([]float32, n*in/2)
			for i := range x {
				lo := f32ToF16(2*r.Float32() - 1)
				hi := f32ToF16(2*r.Float32() - 1)
				x[i] = math.Float32frombits(uint32(lo) | uint32(hi)<<16)
			}
			if err := k.Write(0, x); err != nil {
				t.Fatal(err)
			}
			const reps = 5
			p, err := k.Compile(func(rec *Recorder) {
				for j := 0; j < reps; j++ {
					k.MM(rec, w, true, K2MM{Outputs: uint32(out), Inputs: uint32(in), Cols: n, XStride: uint32(in), Y: uint32(len(x)), YStride: uint32(out), Bias: K2None, Scale: 1, XHalves: 1})
					rec.Barrier()
				}
			})
			if err != nil {
				t.Fatal(err)
			}
			defer p.Close()
			if err := p.Run(); err != nil {
				t.Fatal(err)
			}
			var times []time.Duration
			for i := 0; i < 5; i++ {
				start := time.Now()
				if err := p.Run(); err != nil {
					t.Fatal(err)
				}
				times = append(times, time.Since(start)/reps)
			}
			sort.Slice(times, func(i, j int) bool { return times[i] < times[j] })
			y, err := k.Read(len(x), n*out)
			if err != nil {
				t.Fatal(err)
			}
			var sq, norm float64
			for i := 0; i < 256; i++ {
				row, col := r.Intn(out), r.Intn(n)
				var ref float64
				for j := 0; j < in; j++ {
					v := math.Float32bits(x[(col*in+j)/2])
					ref += float64(e4m3(weights[row*in+j])) * float64(f16ToF32(uint16(v>>(16*(j%2)))))
				}
				delta := float64(y[col*out+row]) - ref
				sq += delta * delta
				norm += ref * ref
			}
			rel := math.Sqrt(sq / norm)
			t.Logf("median %v, %.2f TFLOP/s, sampled L2 %.5f%%", times[2], 2*float64(out*in*n)/times[2].Seconds()/1e12, rel*100)
			if math.IsNaN(rel) || rel > 0.05 {
				t.Fatal("invalid projection")
			}
		})
	}
}
