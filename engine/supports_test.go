package engine

import "testing"

func TestSupports(t *testing.T) {
	for arch, want := range map[string]bool{"gemma4": true, "qwen3": true, "qwen4exp": true, "qwen35": true, "qwen3.8": true, "clip": false, "llama": false, "": false} {
		if Supports(arch) != want {
			t.Errorf("Supports(%q) = %v, want %v", arch, !want, want)
		}
	}
}
