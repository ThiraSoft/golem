package vk

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/ThiraSoft/golem/nn"
)

// The routed product, every format it reads, against nn's own reader of the
// same bytes: four experts in a stack, three of them chosen out of order, read
// first as a gate (one shared input column) and then as a down (an input row a
// choice).
func TestRoutedProductMatchesReference(t *testing.T) {
	d := open(t)
	defer d.Close()
	const experts, rows, cols = 4, 64, 512
	ids := []int32{2, 0, 3}
	for _, f := range []struct {
		q     nn.Quant
		bytes int
	}{
		{nn.Q4_K, cols / nn.SuperBlock * 144},
		{nn.Q5_K, cols / nn.SuperBlock * 176},
		{nn.Q6_K, cols / nn.SuperBlock * 210},
		{nn.IQ4_XS, cols / nn.SuperBlock * 136},
		{nn.Q8_0, cols / nn.QuantBlock * 34},
		{nn.Q4_0, cols / nn.QuantBlock * 18},
	} {
		t.Run(f.q.String(), func(t *testing.T) {
			rng := rand.New(rand.NewSource(int64(f.q) + 7))
			data := make([]byte, experts*rows*f.bytes)
			rng.Read(data)
			m := nn.Matrix{Data: data, Quant: f.q, Rows: experts * rows, Cols: cols}
			if f.q == nn.IQ4_XS {
				for r := 0; r < m.Rows; r++ {
					for sb := 0; sb < cols/nn.SuperBlock; sb++ {
						binary.LittleEndian.PutUint16(data[r*f.bytes+sb*136:], nn.Narrow(rng.Float32()*0.002))
					}
				}
			} else {
				sane(t, m, rng)
			}
			layout, err := routedLayout(f.q, data, m.Rows, cols)
			if err != nil {
				t.Fatal(err)
			}
			products := newRoutedProducts(d)
			defer products.Close()
			pipe, err := products.get(f.q)
			if err != nil {
				t.Fatal(err)
			}
			for _, perChoice := range []bool{false, true} {
				inputs := 1
				if perChoice {
					inputs = len(ids)
				}
				var q []uint32
				var scales, xq []float32
				nb := cols / nn.QuantBlock
				allScales := make([]float32, 0, 2*nb*inputs)
				var qs []uint32
				xs := make([][]float32, inputs)
				for c := 0; c < inputs; c++ {
					x := make([]float32, cols)
					for i := range x {
						x[i] = rng.Float32()*2 - 1
					}
					q, scales, xq = q80Column(x)
					qs = append(qs, q...)
					allScales = append(allScales, scales...)
					xs[c] = xq
				}
				w, _ := d.Upload(layout)
				aq, _ := d.Upload(u32Bytes(qs))
				as, _ := d.Upload(asBytes(allScales))
				idb, _ := d.Upload(asBytesInt32(ids))
				out, _ := d.Readback(len(ids)*rows*4, bufferUsageStorage)
				set, err := pipe.NewSet([]*Buffer{w, aq, as, out, idb})
				if err != nil {
					t.Fatal(err)
				}
				push := moePush{dim: rows, ffn: cols, used: uint32(len(ids))}
				if perChoice {
					push.act = 1
				}
				if err := d.Submit(func(r *Recorder) {
					r.DispatchColumns(set, rows/routedOuts, uint32(len(ids)), unsafe.Pointer(&push))
				}); err != nil {
					t.Fatal(err)
				}
				got := out.Floats()
				row := make([]float32, cols)
				for k, e := range ids {
					x := xs[0]
					if perChoice {
						x = xs[k]
					}
					for r := 0; r < rows; r++ {
						m.Row(int(e)*rows+r, row)
						var want, size float32
						for i, v := range row {
							want += v * x[i]
							size += float32(math.Abs(float64(v * x[i])))
						}
						if diff := math.Abs(float64(got[k*rows+r] - want)); diff > 1e-3*float64(size) {
							t.Fatalf("per choice %v, expert %d row %d: card %g, reference %g", perChoice, e, r, got[k*rows+r], want)
						}
					}
				}
				for _, b := range []*Buffer{w, aq, as, idb, out} {
					b.Close()
				}
				set.Close()
			}
		})
	}
}

func u32Bytes(v []uint32) []byte {
	if len(v) == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(v)*4)
}

// The by-expert product against the same reference: a pass of many columns,
// each choosing three of four experts, scattered on the card.
func TestByExpertProductMatchesReference(t *testing.T) {
	d := open(t)
	defer d.Close()
	const experts, rows, cols, columns, used = 4, 64, 512, 21, 3
	for _, f := range []struct {
		q     nn.Quant
		bytes int
	}{
		{nn.Q4_K, cols / nn.SuperBlock * 144},
		{nn.Q5_K, cols / nn.SuperBlock * 176},
		{nn.Q6_K, cols / nn.SuperBlock * 210},
		{nn.IQ4_XS, cols / nn.SuperBlock * 136},
		{nn.Q8_0, cols / nn.QuantBlock * 34},
		{nn.Q4_0, cols / nn.QuantBlock * 18},
	} {
		t.Run(f.q.String(), func(t *testing.T) {
			rng := rand.New(rand.NewSource(int64(f.q) + 11))
			data := make([]byte, experts*rows*f.bytes)
			rng.Read(data)
			m := nn.Matrix{Data: data, Quant: f.q, Rows: experts * rows, Cols: cols}
			if f.q == nn.IQ4_XS {
				for r := 0; r < m.Rows; r++ {
					for sb := 0; sb < cols/nn.SuperBlock; sb++ {
						binary.LittleEndian.PutUint16(data[r*f.bytes+sb*136:], nn.Narrow(rng.Float32()*0.002))
					}
				}
			} else {
				sane(t, m, rng)
			}
			layout, err := routedLayout(f.q, data, m.Rows, cols)
			if err != nil {
				t.Fatal(err)
			}
			products := newRoutedProducts(d)
			defer products.Close()
			pipe, err := products.byExpert(f.q)
			if err != nil {
				t.Fatal(err)
			}
			scatter, err := d.NewPipeline(moeScatterSPIRV, 4, uint32(unsafe.Sizeof(scatterPush{})))
			if err != nil {
				t.Fatal(err)
			}
			defer scatter.Close()
			ids := make([]int32, columns*used)
			for c := 0; c < columns; c++ {
				perm := rng.Perm(experts)
				for k := 0; k < used; k++ {
					ids[c*used+k] = int32(perm[k])
				}
			}
			for _, perPick := range []bool{false, true} {
				inputs := columns
				if perPick {
					inputs = columns * used
				}
				var qs []uint32
				var scales []float32
				xs := make([][]float32, inputs)
				for c := 0; c < inputs; c++ {
					x := make([]float32, cols)
					for i := range x {
						x[i] = rng.Float32()*2 - 1
					}
					q, sc, xq := q80Column(x)
					qs = append(qs, q...)
					scales = append(scales, sc...)
					xs[c] = xq
				}
				entries := experts + columns*used/byExpertColumns
				w, _ := d.Upload(layout)
				aq, _ := d.Upload(u32Bytes(qs))
				as, _ := d.Upload(asBytes(scales))
				idb, _ := d.Upload(asBytesInt32(ids))
				counts, _ := d.Local(experts*4, bufferUsageStorage)
				pairs, _ := d.Local(experts*columns*4, bufferUsageStorage)
				plan, _ := d.Local((1+2*entries)*4, bufferUsageStorage)
				out, _ := d.Readback(columns*used*rows*4, bufferUsageStorage)
				sset, err := scatter.NewSet([]*Buffer{idb, counts, pairs, plan})
				if err != nil {
					t.Fatal(err)
				}
				set, err := pipe.NewSet([]*Buffer{w, aq, as, out, counts, pairs, plan})
				if err != nil {
					t.Fatal(err)
				}
				sp := scatterPush{columns: columns, used: used, experts: experts, cap: columns, bn: byExpertColumns}
				push := moePush{dim: rows, ffn: cols, used: used, cap: columns}
				if perPick {
					push.act = 1
				}
				if err := d.Submit(func(r *Recorder) {
					r.Dispatch(sset, 1, unsafe.Pointer(&sp))
					r.Barrier()
					r.DispatchColumns(set, rows/routedOuts, uint32(entries), unsafe.Pointer(&push))
				}); err != nil {
					t.Fatal(err)
				}
				got := out.Floats()
				row := make([]float32, cols)
				for pick, e := range ids {
					x := xs[pick/used]
					if perPick {
						x = xs[pick]
					}
					for r := 0; r < rows; r++ {
						m.Row(int(e)*rows+r, row)
						var want, size float32
						for i, v := range row {
							want += v * x[i]
							size += float32(math.Abs(float64(v * x[i])))
						}
						if diff := math.Abs(float64(got[pick*rows+r] - want)); diff > 1e-3*float64(size) {
							t.Fatalf("per pick %v, pick %d expert %d row %d: card %g, reference %g", perPick, pick, e, r, got[pick*rows+r], want)
						}
					}
				}
				for _, b := range []*Buffer{w, aq, as, idb, counts, pairs, plan, out} {
					b.Close()
				}
			}
		})
	}
}
