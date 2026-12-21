package main

import (
	"strings"
	"testing"
)

func TestModelsRefusesFamilyFlag(t *testing.T) {
	if err := modelsConflict(map[string]bool{"models": true, "addr": true, "vulkan": true}, false); err != nil {
		t.Fatal(err)
	}
	for _, f := range []string{"model", "stt", "embed", "krea2", "flux3", "laya", "yue2", "wan", "talk", "mmproj", "tts"} {
		if err := modelsConflict(map[string]bool{"models": true, f: true}, false); err == nil {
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
	if got := modelsRoot("/m", map[string]bool{"tts": true}); got != "" {
		t.Errorf("env with -tts: %q", got)
	}
	if got := modelsRoot("/m", map[string]bool{"addr": true}); got != "/m" {
		t.Errorf("env alone: %q", got)
	}
	if got := modelsRoot("/m", map[string]bool{"models": true, "krea2": true}); got != "/m" {
		t.Errorf("-models given: %q (the conflict is reported later)", got)
	}
}

// A flag -models does not pass on is refused rather than ignored: a
// -krea2-keep or -n given in good faith would otherwise do nothing.
func TestModelsRefusesIgnoredFlag(t *testing.T) {
	for _, f := range []string{"krea2-keep", "flux3-keep", "n", "stt-parallel", "cache-ttl"} {
		if err := modelsConflict(map[string]bool{"models": true, f: true}, false); err == nil {
			t.Errorf("-models with -%s accepted", f)
		}
	}
	for _, f := range []string{"addr", "downloads", "switch-timeout", "idle", "vulkan", "context", "parallel"} {
		if err := modelsConflict(map[string]bool{"models": true, f: true}, false); err != nil {
			t.Errorf("-models with -%s refused: %v", f, err)
		}
	}
}

// With -models coming from GOLEM_MODELS, a refused flag's message says so:
// the user never typed -models.
func TestModelsConflictNamesTheVariable(t *testing.T) {
	err := modelsConflict(map[string]bool{"n": true}, false)
	if err == nil || !strings.Contains(err.Error(), "GOLEM_MODELS") {
		t.Fatalf("%v", err)
	}
}

func TestDefaultModelsRootXDG(t *testing.T) {
	env := map[string]string{"XDG_DATA_HOME": "/x"}
	if got := defaultModelsRoot(func(k string) string { return env[k] }, "/home/u"); got != "/x/golem/models" {
		t.Fatalf("got %q", got)
	}
}

// The XDG rule: a relative XDG_DATA_HOME is ignored.
func TestDefaultModelsRootRelativeXDGIgnored(t *testing.T) {
	env := map[string]string{"XDG_DATA_HOME": "rel"}
	if got := defaultModelsRoot(func(k string) string { return env[k] }, "/home/u"); got != "/home/u/.local/share/golem/models" {
		t.Fatalf("got %q", got)
	}
}

func TestPickDefaultOnlyWithNothingSet(t *testing.T) {
	none := func(string) string { return "" }
	root, def := pickModelsRoot("", map[string]bool{"addr": true}, false, none, "/home/u")
	if root != "/home/u/.local/share/golem/models" || !def {
		t.Fatalf("got %q, default %v", root, def)
	}
}

func TestPickNoDefaultWithFamily(t *testing.T) {
	none := func(string) string { return "" }
	if root, def := pickModelsRoot("", map[string]bool{}, true, none, "/home/u"); root != "" || def {
		t.Fatalf("got %q, default %v: a family was given", root, def)
	}
}

func TestPickExplicitModelsWins(t *testing.T) {
	none := func(string) string { return "" }
	if root, def := pickModelsRoot("/m", map[string]bool{"models": true}, false, none, "/home/u"); root != "/m" || def {
		t.Fatalf("got %q, default %v", root, def)
	}
	if root, def := pickModelsRoot("/env", map[string]bool{}, false, none, "/home/u"); root != "/env" || def {
		t.Fatalf("GOLEM_MODELS: got %q, default %v", root, def)
	}
}

// Serving the default directory, a refused flag's message says so rather
// than naming a -models or a GOLEM_MODELS nobody gave.
func TestModelsConflictNamesTheDefault(t *testing.T) {
	err := modelsConflict(map[string]bool{"n": true}, true)
	if err == nil || !strings.Contains(err.Error(), "default") || strings.Contains(err.Error(), "GOLEM_MODELS") {
		t.Fatalf("err %v", err)
	}
}

// Without a home and without XDG_DATA_HOME there is no default: not a
// directory relative to wherever the server was started.
func TestDefaultModelsRootNoHome(t *testing.T) {
	none := func(string) string { return "" }
	if got := defaultModelsRoot(none, ""); got != "" {
		t.Fatalf("got %q", got)
	}
	if root, def := pickModelsRoot("", map[string]bool{}, false, none, ""); root != "" || def {
		t.Fatalf("got %q, default %v", root, def)
	}
}
