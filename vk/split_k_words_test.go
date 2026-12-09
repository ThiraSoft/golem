package vk

import (
	"bytes"
	"encoding/binary"
	"math/rand"
	"testing"

	"github.com/ThiraSoft/golem/nn"
)

func splitQ5_KByByte(src []byte, rows, cols int) []byte {
	const superBytes = 176
	nb := cols / nn.QuantBlock // blocks of thirty-two
	nsb := cols / 256          // superblocks
	inStride := nsb * superBytes
	outStride := nb * 24
	dst := make([]byte, rows*outStride)
	splitRows(src, dst, rows, inStride, outStride, func(in, out []byte) {
		highs := out[4*nb:]
		nibbles := out[8*nb:]
		for sb := 0; sb < nsb; sb++ {
			block := in[sb*superBytes : (sb+1)*superBytes]
			d := nn.Widen(binary.LittleEndian.Uint16(block[0:]))
			dmin := nn.Widen(binary.LittleEndian.Uint16(block[2:]))
			raw := block[4:16]
			qh := block[16:48]
			qs := block[48:176]

			var sc, m [8]uint8
			for i := 0; i < 4; i++ {
				sc[i] = raw[i] & 63
				m[i] = raw[i+4] & 63
				sc[i+4] = (raw[i+8] & 0xF) | ((raw[i] >> 6) << 4)
				m[i+4] = (raw[i+8] >> 4) | ((raw[i+4] >> 6) << 4)
			}

			for i := 0; i < 8; i++ {
				b := sb*8 + i
				d1 := d * float32(sc[i])
				m1 := dmin * float32(m[i])
				binary.LittleEndian.PutUint16(out[4*b:], nn.Narrow(d1))
				binary.LittleEndian.PutUint16(out[4*b+2:], nn.Narrow(m1))

				qSub := qs[(i/2)*32:]
				shift := uint(4 * (i & 1))
				qhBit := uint8(1) << uint(i)

				// Q4_0's order: byte j carries weight j low and weight j+16
				// high, so that the staging can mask 0x0F0F0F0F and shift by
				// four exactly as it does for a Q4_0 block.
				var hi uint32
				pack := nibbles[b*16 : b*16+16]
				for j := 0; j < 16; j++ {
					lo := (qSub[j] >> shift) & 0xF
					up := (qSub[j+16] >> shift) & 0xF
					pack[j] = lo | up<<4
					if qh[j]&qhBit != 0 {
						hi |= 1 << uint(j)
					}
					if qh[j+16]&qhBit != 0 {
						hi |= 1 << uint(j+16)
					}
				}
				binary.LittleEndian.PutUint32(highs[4*b:], hi)
			}
		}
	})
	return dst
}

func splitQ4_KByByte(src []byte, rows, cols int) []byte {
	const superBytes = 144
	nb := cols / nn.QuantBlock // blocks of thirty-two
	nsb := cols / nn.SuperBlock
	stride := nsb * superBytes
	dst := make([]byte, rows*stride)
	splitRows(src, dst, rows, stride, stride, func(in, out []byte) {
		nibbles := out[2*nb:]
		for sb := 0; sb < nsb; sb++ {
			block := in[sb*superBytes : (sb+1)*superBytes]
			copy(out[16*sb:], block[:16])
			qs := block[16:]
			for i := 0; i < 8; i++ {
				b := sb*8 + i
				qSub := qs[(i/2)*32:]
				shift := uint(4 * (i & 1))
				pack := nibbles[b*16 : b*16+16]
				for j := 0; j < 16; j++ {
					lo := (qSub[j] >> shift) & 0xF
					up := (qSub[j+16] >> shift) & 0xF
					pack[j] = lo | up<<4
				}
			}
		}
	})
	return dst
}

// The word-at-a-time packings against the byte-at-a-time ones they replaced.
func TestSplitKWordsMatchBytes(t *testing.T) {
	rng := rand.New(rand.NewSource(5))
	for _, c := range []struct {
		name       string
		super      int
		fast, slow func([]byte, int, int) []byte
	}{
		{"Q4_K", 144, splitQ4_K, splitQ4_KByByte},
		{"Q5_K", 176, splitQ5_K, splitQ5_KByByte},
	} {
		rows, cols := 37, 2048
		src := make([]byte, rows*cols/256*c.super)
		rng.Read(src)
		for r := 0; r < rows*cols/256; r++ {
			binary.LittleEndian.PutUint16(src[r*c.super:], nn.Narrow(rng.Float32()))
			binary.LittleEndian.PutUint16(src[r*c.super+2:], nn.Narrow(rng.Float32()))
		}
		if !bytes.Equal(c.fast(src, rows, cols), c.slow(src, rows, cols)) {
			t.Errorf("%s: the word packing differs from the byte packing", c.name)
		}
	}
}
