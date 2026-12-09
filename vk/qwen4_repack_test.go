package vk

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/ThiraSoft/golem/nn"
)

// TestRepackMatchesHostLayout holds shaders/moe_repack.comp to the host's
// layout byte for byte: the routed kernels read either, and cannot tell.
func TestRepackMatchesHostLayout(t *testing.T) {
	d := open(t)
	defer d.Close()
	rs := newRepackers(d)
	defer rs.Close()
	rng := rand.New(rand.NewSource(1))

	for _, c := range []struct {
		q          nn.Quant
		rows, cols int
		super      int
		halves     []int // byte offsets of fp16 fields in a superblock
	}{
		{nn.Q4_K, 64, 2048, 144, []int{0, 2}},
		{nn.Q5_K, 64, 2048, 176, []int{0, 2}},
		{nn.Q6_K, 96, 512, 210, []int{208}},
		{nn.IQ4_XS, 64, 2048, 136, []int{0}},
		{nn.Q4_K, 37, 512, 144, []int{0, 2}}, // a last workgroup not full
	} {
		t.Run(c.q.String(), func(t *testing.T) {
			pipe, err := rs.get(c.q, c.rows, c.cols)
			if err != nil || pipe == nil {
				t.Fatalf("no repacker: %v", err)
			}
			const experts = 3
			nsb := c.cols / nn.SuperBlock
			fileBytes := c.rows * nsb * c.super
			raw := make([]byte, experts*fileBytes)
			rng.Read(raw)
			for s := 0; s < len(raw); s += c.super {
				for _, h := range c.halves {
					binary.LittleEndian.PutUint16(raw[s+h:], nn.Narrow(rng.Float32()*0.1+1e-3))
				}
			}
			var want [experts][]byte
			for e := range want {
				if want[e], err = routedLayout(c.q, raw[e*fileBytes:(e+1)*fileBytes], c.rows, c.cols); err != nil {
					t.Fatal(err)
				}
			}
			cardBytes := len(want[0])
			src := hostBytes(t, d, raw)
			defer src.Close()
			sentinel := bytes.Repeat([]byte{0xAB}, 3*cardBytes)
			dst := hostBytes(t, d, sentinel)
			defer dst.Close()
			// Staging two into slot nought, staging nought into slot one.
			fl := hostBytes(t, d, asBytesInt32([]int32{2, 2, 0, 0, 1}))
			defer fl.Close()
			set, err := pipe.NewSet([]*Buffer{src, dst, fl})
			if err != nil {
				t.Fatal(err)
			}
			e := expertSource{q: c.q, rows: c.rows, cols: c.cols, fileBytes: fileBytes, cardBytes: cardBytes}
			push, groups := e.push()
			if err := set.Dispatch(3*groups, unsafe.Pointer(&push)); err != nil {
				t.Fatal(err)
			}
			got := dst.Bytes()
			if !bytes.Equal(got[:cardBytes], want[2]) {
				t.Errorf("slot 0: %s", firstDiff(got[:cardBytes], want[2]))
			}
			if !bytes.Equal(got[cardBytes:2*cardBytes], want[0]) {
				t.Errorf("slot 1: %s", firstDiff(got[cardBytes:2*cardBytes], want[0]))
			}
			if !bytes.Equal(got[2*cardBytes:], sentinel[2*cardBytes:]) {
				t.Errorf("slot 2 was written")
			}
		})
	}
}

func hostBytes(t *testing.T, d *Device, b []byte) *Buffer {
	t.Helper()
	buf, err := d.Host(len(b), bufferUsageStorage)
	if err != nil {
		t.Fatal(err)
	}
	copy(buf.Bytes(), b)
	return buf
}

func firstDiff(a, b []byte) string {
	for i := range a {
		if a[i] != b[i] {
			return fmt.Sprintf("first difference at byte %d of %d: %#x, want %#x", i, len(a), a[i], b[i])
		}
	}
	return "equal"
}
