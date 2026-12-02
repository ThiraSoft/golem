package wan

import (
	"os"
	"path/filepath"
)

// comfyDefault is where the machine this was written on keeps ComfyUI.
const comfyDefault = "/mnt/data/dev/ComfyUI"

func comfyDir() string {
	if d := os.Getenv("GOLEM_WAN_COMFY"); d != "" {
		return d
	}
	return comfyDefault
}

// Options names the files a pipeline reads: the files ComfyUI's Wan 2.2
// image to video template loads.
type Options struct {
	High, Low         string // the two experts, fp8 with a scale a tensor
	LoRAHigh, LoRALow string // lightx2v's four-step LoRAs; "" for none
	LoRAs             string // the directory a request's LoRAs are named in
	Encoder           string // umT5-XXL, fp8 with a scale a tensor
	VAE               string // the Wan 2.1 VAE
	// Keep leaves the experts' host copies mapped between videos.
	Keep bool
}

// ComfyUI is the Options that read the template's files out of a ComfyUI
// directory.
func ComfyUI(dir string) Options {
	m := filepath.Join(dir, "models")
	return Options{
		High:     filepath.Join(m, "diffusion_models", "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors"),
		Low:      filepath.Join(m, "diffusion_models", "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"),
		LoRAHigh: filepath.Join(m, "loras", "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors"),
		LoRALow:  filepath.Join(m, "loras", "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors"),
		LoRAs:    filepath.Join(m, "loras"),
		Encoder:  filepath.Join(m, "text_encoders", "umt5_xxl_fp8_e4m3fn_scaled.safetensors"),
		VAE:      filepath.Join(m, "vae", "wan_2.1_vae.safetensors"),
	}
}

// Default is ComfyUI(GOLEM_WAN_COMFY or this machine's ComfyUI).
func Default() Options { return ComfyUI(comfyDir()) }
