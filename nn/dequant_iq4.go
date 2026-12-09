package nn

import "encoding/binary"

var iq4Levels = [...]float32{-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}

// IQ4_XS groups eight nonlinear blocks under a shared FP16 scale.
// The eight signed subscales split their six bits across two header fields.
func dequantIQ4(kind Quant, src []byte, dst []float32) {
	for len(dst) > 0 {
		scale := halfToFloat(binary.LittleEndian.Uint16(src))
		if kind == IQ4_NL {
			unpackIQ4(src[2:18], dst[:32], scale)
			src = src[18:]
			dst = dst[32:]
			continue
		}
		high := binary.LittleEndian.Uint16(src[2:])
		for i := 0; i < 8; i++ {
			low := (src[4+i/2] >> uint(4*(i%2))) & 15
			subscale := int(low) | int(high>>uint(2*i)&3)<<4
			offset := 8 + i*16
			unpackIQ4(src[offset:offset+16], dst[i*32:(i+1)*32], scale*float32(subscale-32))
		}
		src = src[136:]
		dst = dst[256:]
	}
}

func unpackIQ4(src []byte, dst []float32, scale float32) {
	for i, q := range src {
		dst[i] = scale * iq4Levels[q&15]
		dst[i+16] = scale * iq4Levels[q>>4]
	}
}
