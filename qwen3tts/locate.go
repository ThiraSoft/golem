package qwen3tts

import (
	"os"
	"path/filepath"
)

// Repository is the checkpoint this package runs.
const Repository = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"

// Locate finds the checkpoint's snapshot directory in the Hugging Face cache:
// $HF_HOME first, then ~/.cache/huggingface. Empty when it is in neither.
func Locate() string {
	var roots []string
	if h := os.Getenv("HF_HOME"); h != "" {
		roots = append(roots, h)
	}
	if home, err := os.UserHomeDir(); err == nil {
		roots = append(roots, filepath.Join(home, ".cache", "huggingface"))
	}
	for _, root := range roots {
		found, _ := filepath.Glob(filepath.Join(root, "hub", "models--Qwen--Qwen3-TTS-12Hz-1.7B-Base", "snapshots", "*", "model.safetensors"))
		for _, p := range found {
			if _, err := os.Stat(filepath.Join(filepath.Dir(p), "speech_tokenizer", "model.safetensors")); err == nil {
				return filepath.Dir(p)
			}
		}
	}
	return ""
}
