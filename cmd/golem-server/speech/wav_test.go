package speech

import (
	"bytes"
	"encoding/binary"
	"testing"
)

func TestWrapWAVStatesTheRealSizes(t *testing.T) {
	pcm := bytes.Repeat([]byte{0x11, 0x22}, 100)
	out := WrapWAV(pcm, 24000)
	if len(out) != wavHeaderSize+len(pcm) {
		t.Fatalf("size = %d, want %d", len(out), wavHeaderSize+len(pcm))
	}
	if n := binary.LittleEndian.Uint32(out[4:]); n != uint32(36+len(pcm)) {
		t.Errorf("RIFF size = %d, want %d: a strict decoder would refuse it", n, 36+len(pcm))
	}
	if n := binary.LittleEndian.Uint32(out[40:]); n != uint32(len(pcm)) {
		t.Errorf("data size = %d, want %d", n, len(pcm))
	}
	if !bytes.Equal(out[wavHeaderSize:], pcm) {
		t.Error("the samples were changed")
	}
}

func TestWrapWAVDescribes16BitMonoAtTheRate(t *testing.T) {
	out := WrapWAV([]byte{0, 0, 0, 0}, 16000)
	for _, c := range []struct {
		name string
		got  uint32
		want uint32
	}{
		{"format", uint32(binary.LittleEndian.Uint16(out[20:])), 1},
		{"channels", uint32(binary.LittleEndian.Uint16(out[22:])), 1},
		{"rate", binary.LittleEndian.Uint32(out[24:]), 16000},
		{"bytes a second", binary.LittleEndian.Uint32(out[28:]), 32000},
		{"alignment", uint32(binary.LittleEndian.Uint16(out[32:])), 2},
		{"bits", uint32(binary.LittleEndian.Uint16(out[34:])), 16},
	} {
		if c.got != c.want {
			t.Errorf("%s = %d, want %d", c.name, c.got, c.want)
		}
	}
}

func TestStreamingWAVHeaderHasUnknownSizes(t *testing.T) {
	h := StreamingWAVHeader(24000)
	if len(h) != wavHeaderSize {
		t.Fatalf("header of %d bytes", len(h))
	}
	if binary.LittleEndian.Uint32(h[4:]) != 0xFFFFFFFF || binary.LittleEndian.Uint32(h[40:]) != 0xFFFFFFFF {
		t.Error("sizes are not the unknown-length marker")
	}
	if binary.LittleEndian.Uint32(h[24:]) != 24000 {
		t.Error("wrong rate")
	}
}

func TestPCM16ClipsAndScales(t *testing.T) {
	got := PCM16([]float32{0, 0.5, -1, 2, -2})
	want := []int16{0, 16384, -32768, 32767, -32768}
	for i, w := range want {
		if s := int16(binary.LittleEndian.Uint16(got[2*i:])); s != w {
			t.Errorf("sample %d = %d, want %d", i, s, w)
		}
	}
}
