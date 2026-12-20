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
