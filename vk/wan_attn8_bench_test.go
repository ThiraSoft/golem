package vk

import (
	"math"
	"math/rand"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/ThiraSoft/golem/internal/heavy"
)

// TestWanAttn8Throughput is what the eight-bit attention takes at Wan's
// 832 × 480 × 81, on 8 heads of its 40, against the fp16 one, and how far
// from it it lands. GOLEM_FLASH8_SPV, a list of files parted by commas,
// times other builds of shaders/wan_flash8.comp beside the one built in, each
// with its own shaders/wan_kv8.comp after a colon if it wants one. A
// measurement, not a check.
func TestWanAttn8Throughput(t *testing.T) {
	heavy.Skip(t, "a measurement")
	const n, heads = 32760, 8
	const w = heads * 128
	a := K2Attn{Q: 0, QStride: w, K: n * w, KStride: w, V: 2 * n * w, VStride: w, O: 3 * n * w, OStride: w,
		Queries: n, Keys: n, Group: 1, Scale: float32(1 / math.Sqrt(128)), Heads: heads, Seqs: 1, HeadDim: 128}
	builtin, builtinKV := wanFlash8SPIRV, wanKV8SPIRV
	defer func() { wanFlash8SPIRV, wanKV8SPIRV = builtin, builtinKV }()
	names, spvs, kvs := []string{"built in"}, [][]byte{builtin}, [][]byte{builtinKV}
	if list := os.Getenv("GOLEM_FLASH8_SPV"); list != "" {
		for _, f := range strings.Split(list, ",") {
			f, kvf, other := strings.Cut(f, ":")
			b, err := os.ReadFile(f)
			if err != nil {
				t.Fatal(err)
			}
			kv := builtinKV
			if other {
				if kv, err = os.ReadFile(kvf); err != nil {
					t.Fatal(err)
				}
			}
			kvs = append(kvs, kv)
			names, spvs = append(names, f[strings.LastIndex(f, "/")+1:]), append(spvs, b)
		}
	}
	for _, amp := range []float32{1, 1.7} {
		r := rand.New(rand.NewSource(1))
		x := randomFloats(r, 3*n*w, amp)
		var want []float32
		measure := func(name string, record func(k *K2, r *Recorder)) {
			k := newK2(t, 4*n*w, nil)
			k.ReserveAttention(n, heads)
			if err := k.Write(0, x); err != nil {
				t.Fatal(err)
			}
			p, err := k.Compile(func(r *Recorder) { record(k, r) })
			if err != nil {
				t.Fatal(err)
			}
			for start := time.Now(); time.Since(start) < time.Second; {
				p.Run()
			}
			best := time.Hour
			for i := 0; i < 7; i++ {
				start := time.Now()
				if err := p.Run(); err != nil {
					t.Fatal(err)
				}
				best = min(best, time.Since(start))
			}
			p.Close()
			got, err := k.Read(int(a.O), n*w)
			if err != nil {
				t.Fatal(err)
			}
			if want == nil {
				want = append([]float32(nil), got...)
			}
			var e, s float64
			for i := range got {
				d := float64(got[i] - want[i])
				e, s = e+d*d, s+float64(want[i])*float64(want[i])
			}
			t.Logf("amp %.1f, %-22s %7.2f ms for 40 heads, %.0f T, %.4f%% rms off fp16", amp, name,
				best.Seconds()*1000*40/heads, 4*float64(heads)*float64(n)*float64(n)*128/best.Seconds()/1e12, 100*math.Sqrt(e/s))
			k.Close()
		}
		measure("fp16", func(k *K2, r *Recorder) { k.Attn(r, a) })
		for i := range spvs {
			wanFlash8SPIRV, wanKV8SPIRV = spvs[i], kvs[i]
			measure(names[i], func(k *K2, r *Recorder) {
				if !k.WanAttn8(r, a) {
					t.Fatal("not taken")
				}
			})
		}
	}
}
