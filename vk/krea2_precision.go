package vk

import (
	_ "embed"
	"fmt"
)

//go:generate glslc -O -DFP8 -DXH -DK2_NATIVE -DBM=128 -DBN=128 --target-env=vulkan1.3 -fshader-stage=compute shaders/krea2_mm.comp -o shaders/krea2_native128.spv
//go:generate glslc -O -DFP8 -DXH -DK2_NATIVE -DBM=256 -DBN=256 --target-env=vulkan1.3 -fshader-stage=compute shaders/krea2_mm.comp -o shaders/krea2_native256.spv
//go:generate glslc -O -DFP8 -DXH -DK2_NATIVE -DDYNAMIC -DBM=128 -DBN=128 --target-env=vulkan1.3 -fshader-stage=compute shaders/krea2_mm.comp -o shaders/krea2_dynamic128.spv
//go:generate glslc -O -DFP8 -DXH -DK2_NATIVE -DDYNAMIC -DBM=256 -DBN=256 --target-env=vulkan1.3 -fshader-stage=compute shaders/krea2_mm.comp -o shaders/krea2_dynamic256.spv

//go:embed shaders/krea2_native128.spv
var native128 []byte

//go:embed shaders/krea2_native256.spv
var native256 []byte

//go:embed shaders/krea2_dynamic128.spv
var dynamic128 []byte

//go:embed shaders/krea2_dynamic256.spv
var dynamic256 []byte

// K2Precision controls the matrix operands for FP8 weights with half inputs.
// The zero value keeps the original FP16 products.
type K2Precision string

const (
	K2FP16       K2Precision = "fp16"
	K2FP8Native  K2Precision = "fp8_native"
	K2FP8Dynamic K2Precision = "fp8_dynamic"
)

func (p K2Precision) Validate() error {
	switch p {
	case "", K2FP16, K2FP8Native, K2FP8Dynamic:
		return nil
	}
	return fmt.Errorf("precision %q: expected fp16, fp8_native or fp8_dynamic", p)
}

// SetPrecision affects subsequent recordings on this instance. Compile only
// the two requested tiles. Other users of K2 (VAE, text, Wan) stay unchanged.
func (k *K2) SetPrecision(p K2Precision) error {
	if err := p.Validate(); err != nil {
		return err
	}
	var pair [2]k2Kernel
	switch p {
	case K2FP8Native:
		pair = [2]k2Kernel{k2Native128, k2Native256}
	case K2FP8Dynamic:
		pair = [2]k2Kernel{k2Dynamic128, k2Dynamic256}
	default:
		k.precision = ""
		return nil
	}
	if !k.d.Float8() {
		return fmt.Errorf("precision %s requires FP8 cooperative matrices", p)
	}
	for _, id := range pair {
		if k.pipes[id] != nil {
			continue
		}
		pipe, err := k.d.newPipeline(*k2Specs[id].spirv, 4, uint32(k2Specs[id].push), coopmatWave, nil)
		if err != nil {
			return fmt.Errorf("Krea 2 %s: %w", p, err)
		}
		k.pipes[id] = pipe
	}
	k.precision = p
	return nil
}

// LoRA tiles are half-precision additions to the same accumulator. Keep
// the existing fused shader for exactly the products carrying those tiles.
func (k *K2) productKernel(id k2Kernel, rank uint32) k2Kernel {
	if rank != 0 {
		return id
	}
	switch id {
	case k2MM8H:
		if k.precision == K2FP8Native {
			return k2Native128
		}
		if k.precision == K2FP8Dynamic {
			return k2Dynamic128
		}
	case k2MM8HB:
		if k.precision == K2FP8Native {
			return k2Native256
		}
		if k.precision == K2FP8Dynamic {
			return k2Dynamic256
		}
	}
	return id
}
