//go:build amd64

#include "textflag.h"

// The twelve bytes of six-bit scales and minimums, spread into words: the
// eight scales at 0(SP) and the eight minimums in X14. Four of each sit whole
// in the low six bits of the first eight bytes; the other four have their low
// halves in the last four bytes and their high bits above the first ones.
#define SCALES \
	MOVL 4(SI), AX           \
	MOVL 8(SI), DX           \
	MOVL 12(SI), R14         \
	MOVL AX, R15             \
	ANDL $0x3f3f3f3f, AX     \
	SHRL $6, R15             \
	ANDL $0x03030303, R15    \
	SHLL $4, R15             \
	MOVL R14, R13            \
	ANDL $0x0f0f0f0f, R13    \
	ORL  R13, R15            \
	SHLQ $32, R15            \
	ORQ  R15, AX             \
	VMOVQ AX, X14            \
	VPMOVZXBW X14, X14       \
	VMOVDQU X14, 0(SP)       \
	MOVL DX, R15             \
	ANDL $0x3f3f3f3f, DX     \
	SHRL $6, R15             \
	ANDL $0x03030303, R15    \
	SHLL $4, R15             \
	SHRL $4, R14             \
	ANDL $0x0f0f0f0f, R14    \
	ORL  R14, R15            \
	SHLQ $32, R15            \
	ORQ  R15, DX             \
	VMOVQ DX, X14            \
	VPMOVZXBW X14, X14

// Thirty-two bytes of the row, which are two sub-blocks: Y8 takes the low
// nibbles and Y9 the high ones, Y10 and Y11 their two scales.
#define NIBBLES(WOFF, S0, S1) \
	VMOVDQU WOFF(SI), Y9     \
	VPAND   Y15, Y9, Y8      \
	VPSRLW  $4, Y9, Y9       \
	VPAND   Y15, Y9, Y9      \
	VPBROADCASTW S0(SP), Y10 \
	VPBROADCASTW S1(SP), Y11

// One column of those two sub-blocks, into its accumulator.
#define COLUMN(A0, A1, ACC) \
	VPMADDUBSW A0, Y8, Y12  \
	VPMADDUBSW A1, Y9, Y13  \
	VPMADDWD   Y10, Y12, Y12 \
	VPMADDWD   Y11, Y13, Y13 \
	VPADDD     Y12, ACC, ACC \
	VPADDD     Y13, ACC, ACC

#define PAIR4(WOFF, S0, S1, A0, A1) \
	NIBBLES(WOFF, S0, S1)                          \
	COLUMN(A0(DI), A1(DI), Y0)                     \
	COLUMN(A0(DI)(R8*1), A1(DI)(R8*1), Y1)         \
	COLUMN(A0(DI)(R8*2), A1(DI)(R8*2), Y2)         \
	COLUMN(A0(R12)(R8*1), A1(R12)(R8*1), Y3)

// The minimums of one column against its sums, taken two groups of sixteen at
// a time, left as four lanes to add up.
#define MINS(SUMS, OUT) \
	VMOVDQU SUMS, Y12        \
	VEXTRACTI128 $1, Y12, X13 \
	VPHADDW X13, X12, X12    \
	VPMADDWD X14, X12, OUT

// func dotQ4_KAVX2(w *byte, q *int8, bsums *int16, scales *float32, n int) float32
TEXT ·dotQ4_KAVX2(SB), NOSPLIT, $16-44
	MOVQ w+0(FP), SI
	MOVQ q+8(FP), DI
	MOVQ bsums+16(FP), R9
	MOVQ scales+24(FP), R10
	MOVQ n+32(FP), CX
	SHRQ $8, CX

	MOVL         $0x0F0F0F0F, AX
	VMOVD        AX, X15
	VPBROADCASTD X15, Y15
	VXORPS       X7, X7, X7
	JMP          cond1

superblock1:
	PREFETCHT0 576(SI)
	PREFETCHT0 640(SI)
	PREFETCHT0 704(SI)
	SCALES
	VPXOR Y0, Y0, Y0
	NIBBLES(16, 0, 2)
	COLUMN(0(DI), 32(DI), Y0)
	NIBBLES(48, 4, 6)
	COLUMN(64(DI), 96(DI), Y0)
	NIBBLES(80, 8, 10)
	COLUMN(128(DI), 160(DI), Y0)
	NIBBLES(112, 12, 14)
	COLUMN(192(DI), 224(DI), Y0)

	MINS((R9), X4)
	VEXTRACTI128 $1, Y0, X12
	VPADDD       X12, X0, X0
	VPHADDD      X4, X0, X0  // two of the sum, two of the minimums
	VPHADDD      X0, X0, X0  // the sum, the minimums
	VCVTDQ2PS    X0, X0
	VMOVD        (SI), X12   // d and dmin, side by side as they are stored
	VCVTPH2PS    X12, X12
	VMULPS       X12, X0, X0
	VMOVSHDUP    X0, X12
	VSUBSS       X12, X0, X0
	VMULSS       (R10), X0, X0
	VADDSS       X0, X7, X7

	ADDQ $144, SI
	ADDQ $256, DI
	ADDQ $32, R9
	ADDQ $4, R10
	DECQ CX

cond1:
	TESTQ CX, CX
	JNZ   superblock1
	VMOVSS X7, ret+40(FP)
	VZEROUPPER
	RET

// func dotQ4_Kx4AVX2(w *byte, q *int8, bsums *int16, scales *float32, n, width int, out *float32)
//
// The same product for four columns, width bytes apart, which unpacks the row
// once and turns the four accumulators into one register at the end of the
// superblock.
TEXT ·dotQ4_Kx4AVX2(SB), NOSPLIT, $16-56
	MOVQ w+0(FP), SI
	MOVQ q+8(FP), DI
	MOVQ bsums+16(FP), R9
	MOVQ scales+24(FP), R10
	MOVQ n+32(FP), CX
	MOVQ width+40(FP), R8
	SHRQ $8, CX
	LEAQ (DI)(R8*2), R12    // the third column; the fourth is a width past it

	MOVQ R8, R11
	SHRQ $3, R11            // a column's sums, in bytes
	MOVQ R8, BX
	SHRQ $6, BX             // a column's scales, in bytes

	MOVL         $0x0F0F0F0F, AX
	VMOVD        AX, X15
	VPBROADCASTD X15, Y15
	VXORPS       X7, X7, X7
	JMP          cond4

superblock4:
	PREFETCHT0 576(SI)
	PREFETCHT0 640(SI)
	PREFETCHT0 704(SI)
	SCALES
	VPXOR Y0, Y0, Y0
	VPXOR Y1, Y1, Y1
	VPXOR Y2, Y2, Y2
	VPXOR Y3, Y3, Y3
	PAIR4(16, 0, 2, 0, 32)
	PAIR4(48, 4, 6, 64, 96)
	PAIR4(80, 8, 10, 128, 160)
	PAIR4(112, 12, 14, 192, 224)

	VPHADDD      Y1, Y0, Y0
	VPHADDD      Y3, Y2, Y2
	VPHADDD      Y2, Y0, Y0
	VEXTRACTI128 $1, Y0, X12
	VPADDD       X12, X0, X0 // the four sums

	LEAQ (R9)(R11*2), DX
	MINS((R9), X4)
	MINS((R9)(R11*1), X5)
	VPHADDD X5, X4, X4
	MINS((DX), X5)
	MINS((DX)(R11*1), X6)
	VPHADDD X6, X5, X5
	VPHADDD X5, X4, X4       // the four of the minimums

	VCVTDQ2PS    X0, X0
	VCVTDQ2PS    X4, X4
	VMOVD        (SI), X12
	VCVTPH2PS    X12, X12
	VBROADCASTSS X12, X13
	VMOVSHDUP    X12, X12
	VBROADCASTSS X12, X12
	VMULPS       X13, X0, X0
	VMULPS       X12, X4, X4
	VSUBPS       X4, X0, X0

	LEAQ (R10)(BX*2), DX
	VMOVSS    (R10), X12
	VINSERTPS $0x10, (R10)(BX*1), X12, X12
	VINSERTPS $0x20, (DX), X12, X12
	VINSERTPS $0x30, (DX)(BX*1), X12, X12
	VMULPS    X12, X0, X0
	VADDPS    X0, X7, X7

	ADDQ $144, SI
	ADDQ $256, DI
	ADDQ $256, R12
	ADDQ $32, R9
	ADDQ $4, R10
	DECQ CX

cond4:
	TESTQ CX, CX
	JNZ   superblock4
	MOVQ out+48(FP), AX
	VMOVUPS X7, (AX)
	VZEROUPPER
	RET
