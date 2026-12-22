package nn

// The Q4_K product, in integers.
//
// Until this existed a Q4_K row was turned into floats and multiplied as
// floats: nine bytes of weights became sixty-four of float32 for every sixteen
// of them, on every token. ggml keeps the nibbles where they are, unsigned,
// against a Q8_K activation, and so does this. A sub-block of thirty-two
// weights carries a six-bit scale, which multiplies its sum, and a six-bit
// minimum, which never meets a weight: it comes out as minimum x sum(q) per
// sub-block, from the sums the activation already carries for Q6_K.
//
// The kernel takes one activation or four. What a Q4_K matrix costs on a
// processor is reading it, so four columns that meet the row together cost
// little more than one: that is what a prompt gains, and what an engine that
// guesses its next tokens gains.

import "encoding/binary"

// q4_kScales unpacks the eight scales and eight minimums of a superblock.
func q4_kScales(raw []byte) (scales, mins [8]uint8) {
	for j := 0; j < 4; j++ {
		scales[j] = raw[j] & 63
		mins[j] = raw[j+4] & 63
		scales[j+4] = (raw[j+8] & 0xF) | ((raw[j] >> 6) << 4)
		mins[j+4] = (raw[j+8] >> 4) | ((raw[j+4] >> 6) << 4)
	}
	return scales, mins
}

// dotQ4_KGo is the portable form. n must be a multiple of SuperBlock.
func dotQ4_KGo(w []byte, q []int8, bsums []int16, scales []float32, n int) float32 {
	var total float32
	for b := 0; b < n/SuperBlock; b++ {
		block := w[b*q4_kBlockBytes : (b+1)*q4_kBlockBytes]
		d := halfToFloat(binary.LittleEndian.Uint16(block))
		dmin := halfToFloat(binary.LittleEndian.Uint16(block[2:]))
		sc, mins := q4_kScales(block[4:16])
		a := q[b*SuperBlock : (b+1)*SuperBlock]
		sums := bsums[b*(SuperBlock/16) : (b+1)*(SuperBlock/16)]

		var sum, low int32
		for i := 0; i < 8; i++ {
			nibbles := block[16+(i/2)*32 : 16+(i/2)*32+32]
			shift := uint(4 * (i & 1))
			var s int32
			for l, v := range nibbles {
				s += int32((v>>shift)&0xF) * int32(a[i*32+l])
			}
			sum += int32(sc[i]) * s
			low += int32(mins[i]) * (int32(sums[2*i]) + int32(sums[2*i+1]))
		}
		total += (float32(sum)*d - float32(low)*dmin) * scales[b]
	}
	return total
}

// matVecQ4_KRows computes rows [start, end) on the caller's thread: against
// the Q8_K form where there is a kernel for it, and against the floats where
// there is not. Matrix.WantsQ8K says which, to whoever builds the activation.
func matVecQ4_KRows(w []byte, b *Batch, cols int, ys [][]float32, start, end int) {
	if !q4_kInIntegers {
		matVecQ4_KFloatRows(w, b, cols, ys, start, end)
		return
	}
	if len(b.QK) == 0 {
		panic("nn: a Q4_K product wants QuantizeK on the batch before the section")
	}
	stride := cols / SuperBlock * q4_kBlockBytes
	var four [4]float32
	for r := start; r < end; r++ {
		row := w[r*stride : (r+1)*stride]
		c := 0
		for ; c+4 <= b.Size; c += 4 {
			dotQ4_Kx4(row, b.QK[c*b.Width:], b.BSums[c*b.Width/16:], b.KScales[c*b.Width/SuperBlock:], cols, b.Width, &four)
			ys[c][r], ys[c+1][r], ys[c+2][r], ys[c+3][r] = four[0], four[1], four[2], four[3]
		}
		// Two or three left over are taken with the ones before them, again:
		// four at once cost less than two alone.
		if c > 0 && b.Size-c >= 2 {
			c = b.Size - 4
			dotQ4_Kx4(row, b.QK[c*b.Width:], b.BSums[c*b.Width/16:], b.KScales[c*b.Width/SuperBlock:], cols, b.Width, &four)
			ys[c][r], ys[c+1][r], ys[c+2][r], ys[c+3][r] = four[0], four[1], four[2], four[3]
			c = b.Size
		}
		for ; c < b.Size; c++ {
			ys[c][r] = dotQ4_K(row, b.QK[c*b.Width:], b.BSums[c*b.Width/16:], b.KScales[c*b.Width/SuperBlock:], cols)
		}
	}
}
