package main

import "testing"

func TestModelsRefusesFamilyFlag(t *testing.T) {
	if err := modelsConflict(map[string]bool{"models": true, "addr": true, "vulkan": true}); err != nil {
		t.Fatal(err)
	}
	for _, f := range []string{"model", "stt", "embed", "krea2", "flux3", "laya", "yue2", "wan", "talk", "mmproj"} {
		if err := modelsConflict(map[string]bool{"models": true, f: true}); err == nil {
			t.Errorf("-models with -%s accepted", f)
		}
	}
}

// GOLEM_MODELS exported in the shell must not take over a server started
// on one model: an explicit family flag wins over the variable.
func TestModelsDirFromEnvYieldsToFamilyFlag(t *testing.T) {
	if got := modelsRoot("/m", map[string]bool{"model": true}); got != "" {
		t.Errorf("env with -model: %q", got)
	}
	if got := modelsRoot("/m", map[string]bool{"addr": true}); got != "/m" {
		t.Errorf("env alone: %q", got)
	}
	if got := modelsRoot("/m", map[string]bool{"models": true, "krea2": true}); got != "/m" {
		t.Errorf("-models given: %q (the conflict is reported later)", got)
	}
}
