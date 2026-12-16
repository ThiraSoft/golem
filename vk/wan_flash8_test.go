package vk

import (
	_ "embed"
	"testing"
)

//go:embed shaders/wan_layout8.spv
var wanLayout8SPIRV []byte

// smallE4M3 is v in fp8 E4M3, for the small integers the tests use.
func smallE4M3(v int) byte {
	if v == 0 {
		return 0
	}
	e := 0
	for (1 << (e + 1)) <= v {
		e++
	}
	m := (v<<3)>>e - 8
	return byte((e+7)<<3 | m)
}

// TestWanFlash8Layout pins the layout of fp8 matrices that
// shaders/wan_flash8.comp is written for: the same as fp16's, a lane holding
// eight elements of a column, the lanes sixteen apart the other eight rows.
func TestWanFlash8Layout(t *testing.T) {
	d := open(t)
	defer d.Close()
	if !d.Float8() {
		t.Skip("no fp8 matrix cores")
	}
	p, err := d.newPipeline(wanLayout8SPIRV, 2, 0, 32, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	m, err := d.Readback(512, bufferUsageStorage)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	o, err := d.Readback((16+2*1024)*4, bufferUsageStorage)
	if err != nil {
		t.Fatal(err)
	}
	defer o.Close()
	for r := 0; r < 16; r++ {
		for c := 0; c < 16; c++ {
			m.Bytes()[r*16+c] = smallE4M3(r)
			m.Bytes()[256+r*16+c] = smallE4M3(c)
		}
	}
	s, err := p.NewSet([]*Buffer{m, o})
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if err := d.Submit(func(r *Recorder) { r.Dispatch(s, 1, nil) }); err != nil {
		t.Fatal(err)
	}
	out := o.Floats()
	t.Logf("A %v, B %v a lane, wave %v", out[0], out[1], out[3])
	for u, name := range []string{"A", "B"} {
		for lane := 0; lane < 32; lane++ {
			var got []int
			for i := 0; i < int(out[u]); i++ {
				got = append(got, int(out[16+u*1024+lane*16+i]))
			}
			if lane < 2 || lane == 16 {
				t.Logf("%s lane %d: %v", name, lane, got)
			}
		}
	}
	for lane := 0; lane < 32; lane++ {
		for i := 0; i < 8; i++ {
			got := int(out[16+1024+lane*16+i])
			row, col := (lane/16)*8+i, lane%16
			if got != row*16+col {
				t.Fatalf("B lane %d element %d is (%d, %d), want (%d, %d)", lane, i, got/16, got%16, row, col)
			}
		}
	}
}
