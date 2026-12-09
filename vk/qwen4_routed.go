package vk

// The routed experts of Qwen4, read through shaders/matvec.comp under -DROUTED.
//
// Gemma's mixture reads its experts through kernels of its own, written for
// Q4_0 and Q8_0, which is what a Gemma checkpoint stores them in. Qwen4's
// UD-Q4_K_M stores them in four K-quant and i-quant forms that change from
// block to block: gate and up in Q4_K, Q5_K or IQ4_XS, down in Q5_K or Q6_K.
// The generic mat-vec already unpacks the K-quants, so a routed form is the
// same kernel with one more binding: the ids buffer the router wrote, read by
// workgroup row, which turns into the first row of that expert's matrix.
//
// IQ4_XS is the one format here the mat-vec did not read. Its magnitudes are
// indices into a table of sixteen, so the kernel looks them up before the
// packed dot; the block scale is multiplied out on the host in floats.

import (
	_ "embed"
	"encoding/binary"
	"fmt"
	"math"
	"unsafe"

	"github.com/ThiraSoft/golem/nn"
)

//go:generate glslc -O -DLANES=16 -DOUTS=8 -DROUTED -DQ4K --target-env=vulkan1.1 -fshader-stage=compute shaders/matvec.comp -o shaders/matvec_routed_q4k.spv
//go:generate glslc -O -DLANES=16 -DOUTS=8 -DROUTED -DQ5K --target-env=vulkan1.1 -fshader-stage=compute shaders/matvec.comp -o shaders/matvec_routed_q5k.spv
//go:generate glslc -O -DLANES=16 -DOUTS=8 -DROUTED -DQ6K --target-env=vulkan1.1 -fshader-stage=compute shaders/matvec.comp -o shaders/matvec_routed_q6k.spv
//go:generate glslc -O -DLANES=16 -DOUTS=8 -DROUTED -DIQ4XS --target-env=vulkan1.1 -fshader-stage=compute shaders/matvec.comp -o shaders/matvec_routed_iq4xs.spv
//go:generate glslc -O -DLANES=16 -DOUTS=8 -DROUTED --target-env=vulkan1.1 -fshader-stage=compute shaders/matvec.comp -o shaders/matvec_routed_q40.spv
//go:generate glslc -O -DLANES=16 -DOUTS=8 -DROUTED -DQ80 --target-env=vulkan1.1 -fshader-stage=compute shaders/matvec.comp -o shaders/matvec_routed_q80.spv

//go:generate glslc -O -DLANES=16 -DOUTS=8 -DBYEXPERT -DCOLUMNS=16 -DQ4K --target-env=vulkan1.1 -fshader-stage=compute shaders/matvec.comp -o shaders/matvec_byexpert_q4k.spv
//go:generate glslc -O -DLANES=16 -DOUTS=8 -DBYEXPERT -DCOLUMNS=16 -DQ5K --target-env=vulkan1.1 -fshader-stage=compute shaders/matvec.comp -o shaders/matvec_byexpert_q5k.spv
//go:generate glslc -O -DLANES=16 -DOUTS=8 -DBYEXPERT -DCOLUMNS=16 -DQ6K --target-env=vulkan1.1 -fshader-stage=compute shaders/matvec.comp -o shaders/matvec_byexpert_q6k.spv
//go:generate glslc -O -DLANES=16 -DOUTS=8 -DBYEXPERT -DCOLUMNS=16 -DIQ4XS --target-env=vulkan1.1 -fshader-stage=compute shaders/matvec.comp -o shaders/matvec_byexpert_iq4xs.spv
//go:generate glslc -O -DLANES=16 -DOUTS=8 -DBYEXPERT -DCOLUMNS=16 --target-env=vulkan1.1 -fshader-stage=compute shaders/matvec.comp -o shaders/matvec_byexpert_q40.spv
//go:generate glslc -O -DLANES=16 -DOUTS=8 -DBYEXPERT -DCOLUMNS=16 -DQ80 --target-env=vulkan1.1 -fshader-stage=compute shaders/matvec.comp -o shaders/matvec_byexpert_q80.spv

//go:embed shaders/matvec_byexpert_q4k.spv
var matvecByExpertQ4KSPIRV []byte

//go:embed shaders/matvec_byexpert_q5k.spv
var matvecByExpertQ5KSPIRV []byte

//go:embed shaders/matvec_byexpert_q6k.spv
var matvecByExpertQ6KSPIRV []byte

//go:embed shaders/matvec_byexpert_iq4xs.spv
var matvecByExpertIQ4XSSPIRV []byte

// The Q8_0 and Q4_0 binaries are for the plain quants' prediction block
// (mtp-*-Q8_0.gguf and mtp-*-Q4_0.gguf), whose experts are in those formats.
//
//go:embed shaders/matvec_byexpert_q40.spv
var matvecByExpertQ40SPIRV []byte

//go:embed shaders/matvec_routed_q40.spv
var matvecRoutedQ40SPIRV []byte

//go:embed shaders/matvec_byexpert_q80.spv
var matvecByExpertQ80SPIRV []byte

//go:embed shaders/matvec_routed_q80.spv
var matvecRoutedQ80SPIRV []byte

// byExpertColumns is how many of an expert's picks one workgroup of the
// by-expert product answers, the COLUMNS it is compiled at.
const byExpertColumns = 16

//go:embed shaders/matvec_routed_q4k.spv
var matvecRoutedQ4KSPIRV []byte

//go:embed shaders/matvec_routed_q5k.spv
var matvecRoutedQ5KSPIRV []byte

//go:embed shaders/matvec_routed_q6k.spv
var matvecRoutedQ6KSPIRV []byte

//go:embed shaders/matvec_routed_iq4xs.spv
var matvecRoutedIQ4XSSPIRV []byte

// routedOuts is the rows one workgroup of a routed product answers, the OUTS
// it is compiled at.
const routedOuts = 8

// routedProducts builds the routed pipelines on first use, one a format.
type routedProducts struct {
	d     *Device
	pipes map[nn.Quant]*Pipeline
	by    map[nn.Quant]*Pipeline
}

func newRoutedProducts(d *Device) *routedProducts {
	return &routedProducts{d: d, pipes: map[nn.Quant]*Pipeline{}, by: map[nn.Quant]*Pipeline{}}
}

// byExpert is the same product read by expert rather than by column: the
// prompt's form, against shaders/moe_scatter.comp's lists.
func (s *routedProducts) byExpert(q nn.Quant) (*Pipeline, error) {
	if p := s.by[q]; p != nil {
		return p, nil
	}
	var spirv []byte
	switch q {
	case nn.Q4_K:
		spirv = matvecByExpertQ4KSPIRV
	case nn.Q5_K:
		spirv = matvecByExpertQ5KSPIRV
	case nn.Q6_K:
		spirv = matvecByExpertQ6KSPIRV
	case nn.IQ4_XS:
		spirv = matvecByExpertIQ4XSSPIRV
	case nn.Q8_0:
		spirv = matvecByExpertQ80SPIRV
	case nn.Q4_0:
		spirv = matvecByExpertQ40SPIRV
	default:
		return nil, fmt.Errorf("vk: no by-expert product reads %s", q)
	}
	p, err := s.d.NewPipeline(spirv, 7, uint32(unsafe.Sizeof(moePush{})))
	if err != nil {
		return nil, err
	}
	s.by[q] = p
	return p, nil
}

func (s *routedProducts) get(q nn.Quant) (*Pipeline, error) {
	if p := s.pipes[q]; p != nil {
		return p, nil
	}
	var spirv []byte
	switch q {
	case nn.Q4_K:
		spirv = matvecRoutedQ4KSPIRV
	case nn.Q5_K:
		spirv = matvecRoutedQ5KSPIRV
	case nn.Q6_K:
		spirv = matvecRoutedQ6KSPIRV
	case nn.IQ4_XS:
		spirv = matvecRoutedIQ4XSSPIRV
	case nn.Q8_0:
		spirv = matvecRoutedQ80SPIRV
	case nn.Q4_0:
		spirv = matvecRoutedQ40SPIRV
	default:
		return nil, fmt.Errorf("vk: no routed product reads %s; Q4_K, Q5_K, Q6_K, IQ4_XS, Q8_0 and Q4_0 do", q)
	}
	p, err := s.d.NewPipeline(spirv, 5, uint32(unsafe.Sizeof(moePush{})))
	if err != nil {
		return nil, err
	}
	s.pipes[q] = p
	return p, nil
}

func (s *routedProducts) Close() {
	for _, p := range s.pipes {
		p.Close()
	}
	for _, p := range s.by {
		p.Close()
	}
	s.pipes, s.by = nil, nil
}

// routedLayout is quantLayout with IQ4_XS added.
func routedLayout(q nn.Quant, data []byte, rows, cols int) ([]byte, error) {
	if q != nn.IQ4_XS {
		return quantLayout(q, data, rows, cols)
	}
	if cols%nn.SuperBlock != 0 {
		return nil, fmt.Errorf("vk: an IQ4_XS row needs a multiple of %d columns, given %d", nn.SuperBlock, cols)
	}
	if want := rows * cols / nn.SuperBlock * 136; len(data) != want {
		return nil, fmt.Errorf("vk: %d rows of %d columns in IQ4_XS need %d bytes, given %d", rows, cols, want, len(data))
	}
	return splitIQ4_XS(data, rows, cols), nil
}

// splitIQ4_XS lays an IQ4_XS row out the way splitQ4_1 lays a Q4_1 one: a
// float a block of thirty-two, then the sixteen bytes of nibbles. The float is
// the superblock's fp16 times the block's six-bit scale less thirty-two, the
// product nn/dequant_iq4.go forms, so the card reads one number where the file
// keeps three pieces of one.
func splitIQ4_XS(src []byte, rows, cols int) []byte {
	nb := cols / nn.QuantBlock
	nsb := cols / nn.SuperBlock
	in := nsb * 136
	out := nb * 20
	dst := make([]byte, rows*out)
	for r := 0; r < rows; r++ {
		row := src[r*in : (r+1)*in]
		o := dst[r*out : (r+1)*out]
		for sb := 0; sb < nsb; sb++ {
			s := row[sb*136 : (sb+1)*136]
			d := nn.Widen(binary.LittleEndian.Uint16(s))
			high := binary.LittleEndian.Uint16(s[2:])
			for i := 0; i < 8; i++ {
				low := (s[4+i/2] >> uint(4*(i%2))) & 15
				sub := int(low) | int(high>>uint(2*i)&3)<<4
				b := sb*8 + i
				binary.LittleEndian.PutUint32(o[4*b:], math.Float32bits(d*float32(sub-32)))
				copy(o[4*nb+16*b:], s[8+16*i:24+16*i])
			}
		}
	}
	return dst
}
