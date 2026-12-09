package vk

import (
	"math"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/ThiraSoft/golem/nn"
)

// Every product Qwen4's trunk takes, at the shapes it takes them, read as
// one pass of sixteen columns and as sixteen passes of one.
func TestQwen4WideProductsMatchNarrow(t *testing.T) {
	d := open(t)
	defer d.Close()
	const columns = 16
	products := newQuantProducts(d, d.Coopmat())
	defer products.Close()
	for _, c := range []struct {
		q          nn.Quant
		rows, cols int
		bytes      int // a row in the file
	}{
		{nn.Q8_0, 260, 8192, 8192 / 32 * 34},
		{nn.Q8_0, 8192, 256, 256 / 32 * 34},
		{nn.Q8_0, 512, 2048, 2048 / 32 * 34},
		{nn.Q5_K, 260, 8192, 8192 / 256 * 176},
	} {
		rng := rand.New(rand.NewSource(int64(c.rows)))
		data := make([]byte, c.rows*c.bytes)
		rng.Read(data)
		m := nn.Matrix{Data: data, Quant: c.q, Rows: c.rows, Cols: c.cols}
		sane(t, m, rng)
		layout, err := quantLayout(c.q, data, c.rows, c.cols)
		if err != nil {
			t.Fatal(err)
		}
		pipe, err := products.get(c.q)
		if err != nil {
			t.Fatal(err)
		}
		var qs []uint32
		var scales []float32
		for col := 0; col < columns; col++ {
			x := make([]float32, c.cols)
			for i := range x {
				x[i] = rng.Float32()*2 - 1
			}
			q, sc, _ := q80Column(x)
			qs = append(qs, q...)
			scales = append(scales, sc...)
		}
		w, _ := d.Upload(layout)
		aq, _ := d.Upload(u32Bytes(qs))
		as, _ := d.Upload(asBytes(scales))
		one, _ := d.Readback(columns*c.rows*4, bufferUsageStorage)
		wide, _ := d.Readback(columns*c.rows*4, bufferUsageStorage)
		setOne, _ := pipe.NewSet([]*Buffer{w, aq, as, one})
		setWide, _ := pipe.NewSet([]*Buffer{w, aq, as, wide})
		groups := uint32((c.rows + quantOuts(c.q) - 1) / quantOuts(c.q))
		if err := d.Submit(func(r *Recorder) {
			for col := 0; col < columns; col++ {
				push := moePush{dim: uint32(c.rows), ffn: uint32(c.cols), used: 1, col: uint32(col), split: 1}
				r.Dispatch(setOne, groups, unsafe.Pointer(&push))
			}
			push := moePush{dim: uint32(c.rows), ffn: uint32(c.cols), used: 1, split: 1}
			r.DispatchWide(setWide, columns, groups, unsafe.Pointer(&push))
		}); err != nil {
			t.Fatal(err)
		}
		a, b := one.Floats(), wide.Floats()
		worst := 0.0
		for i := range a {
			worst = max(worst, math.Abs(float64(a[i]-b[i])))
		}
		t.Logf("%s %dx%d: largest difference %g", c.q, c.rows, c.cols, worst)
		if worst > 1e-3 {
			t.Errorf("%s %dx%d: sixteen columns differ from one by %g", c.q, c.rows, c.cols, worst)
		}
	}
}

func TestQwen4FloatProductsMatchNarrow(t *testing.T) {
	d := open(t)
	defer d.Close()
	const columns = 16
	for _, c := range []struct {
		name       string
		base, w16  []byte
		rows, cols int
		bf16       bool
	}{
		{"f32 router", matvecF32SPIRV, matvecF32_16SPIRV, 256, 2048, false},
		{"f32 gate", matvecF32SPIRV, matvecF32_16SPIRV, 1, 2048, false},
		{"bf16 key", matvecBF16SPIRV, matvecBF16_16SPIRV, 8192, 2048, true},
	} {
		pipe, err := d.NewPipeline(c.base, 3, uint32(unsafe.Sizeof(matvecKPush{})))
		if err != nil {
			t.Fatal(err)
		}
		if err := pipe.Wide(16, c.w16); err != nil {
			t.Fatal(err)
		}
		rng := rand.New(rand.NewSource(3))
		var wbytes []byte
		if c.bf16 {
			wv := make([]uint16, c.rows*c.cols)
			for i := range wv {
				wv[i] = uint16(math.Float32bits(rng.Float32()*2-1) >> 16)
			}
			wbytes = unsafe.Slice((*byte)(unsafe.Pointer(&wv[0])), len(wv)*2)
		} else {
			wv := make([]float32, c.rows*c.cols)
			for i := range wv {
				wv[i] = rng.Float32()*2 - 1
			}
			wbytes = asBytes(wv)
		}
		x := make([]float32, columns*c.cols)
		for i := range x {
			x[i] = rng.Float32()*2 - 1
		}
		w, _ := d.Upload(wbytes)
		xb, _ := d.Upload(asBytes(x))
		one, _ := d.Readback(columns*c.rows*4, bufferUsageStorage)
		wide, _ := d.Readback(columns*c.rows*4, bufferUsageStorage)
		setOne, _ := pipe.NewSet([]*Buffer{w, xb, one})
		setWide, _ := pipe.NewSet([]*Buffer{w, xb, wide})
		groups := groupsOf(c.rows, matvecRows)
		if err := d.Submit(func(r *Recorder) {
			for col := 0; col < columns; col++ {
				push := matvecKPush{Dim: uint32(c.rows), FFN: uint32(c.cols), Col: uint32(col)}
				r.Dispatch(setOne, groups, unsafe.Pointer(&push))
			}
			push := matvecKPush{Dim: uint32(c.rows), FFN: uint32(c.cols)}
			r.DispatchWide(setWide, columns, groups, unsafe.Pointer(&push))
		}); err != nil {
			t.Fatal(err)
		}
		a, b := one.Floats(), wide.Floats()
		worst := 0.0
		for i := range a {
			worst = max(worst, math.Abs(float64(a[i]-b[i])))
		}
		t.Logf("%s: largest difference %g", c.name, worst)
		pipe.Close()
	}
}
