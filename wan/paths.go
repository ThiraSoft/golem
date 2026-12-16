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
	SVIHigh, SVILow   string // Stable Video Infinity 2.0 Pro's LoRAs; "" for none
	Encoder           string // umT5-XXL, fp8 with a scale a tensor
	VAE               string // the Wan 2.1 VAE
	// Talk names InfiniteTalk's files, for Pipeline.Talk; empty without it.
	Talk TalkFiles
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
		SVIHigh:  ifThere(filepath.Join(m, "loras", "SVI_Wan2.2-I2V-A14B_high_noise_lora_v2.0_pro.safetensors")),
		SVILow:   ifThere(filepath.Join(m, "loras", "SVI_Wan2.2-I2V-A14B_low_noise_lora_v2.0_pro.safetensors")),
		Encoder:  filepath.Join(m, "text_encoders", "umt5_xxl_fp8_e4m3fn_scaled.safetensors"),
		VAE:      filepath.Join(m, "vae", "wan_2.1_vae.safetensors"),
	}
}

// Default is ComfyUI(GOLEM_WAN_COMFY or this machine's ComfyUI).
func Default() Options { return ComfyUI(comfyDir()) }

// ifThere is path when there is a file there, "" when not.
func ifThere(path string) string {
	if _, err := os.Stat(path); err != nil {
		return ""
	}
	return path
}

// TalkFiles are the files InfiniteTalk reads besides the text encoder and
// the VAE: Wan 2.1 I2V 480p, InfiniteTalk's single-speaker weights, the
// wav2vec2 the audio goes through, and lightx2v's step-distill LoRA for Wan
// 2.1 I2V that makes a few steps without guidance enough.
type TalkFiles struct {
	Base, Model, Wav2Vec2, LoRA string
}

// TalkComfyUI is TalkFiles out of a ComfyUI directory, where Kijai's
// wrapper workflows keep them.
func TalkComfyUI(dir string) TalkFiles {
	m := filepath.Join(dir, "models")
	wv := filepath.Join(m, "diffusion_models", "WanVideo")
	return TalkFiles{
		Base:     filepath.Join(wv, "Wan2_1-I2V-14B-480P_fp8_e4m3fn.safetensors"),
		Model:    filepath.Join(wv, "InfiniteTalk", "Wan2_1-InfiniteTalk-Single_fp8_e4m3fn_scaled_KJ.safetensors"),
		Wav2Vec2: filepath.Join(m, "wav2vec2", "wav2vec2-chinese-base_fp16.safetensors"),
		LoRA:     filepath.Join(m, "loras", "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors"),
	}
}

// files is the files that have to be there, none when t is empty.
func (t TalkFiles) files() []string {
	if t == (TalkFiles{}) {
		return nil
	}
	return []string{t.Base, t.Model, t.Wav2Vec2, t.LoRA}
}
