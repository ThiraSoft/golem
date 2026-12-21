package speech

import (
	"context"
	"fmt"
	"path/filepath"
	"sort"
	"strings"
	"sync"

	"github.com/ThiraSoft/golem/pockettts"
)

// pocketClipSeconds: under five seconds a voice does not carry; thirty is
// what the reference tooling recommends, well under the 70 s past which the
// model stops mid-sentence.
var pocketClipSeconds = [2]int{5, 30}

// pocketLanguage picks the language of the checkpoint in dir: the only one,
// or want, or french_24l among several.
func pocketLanguage(dir, want string) (pockettts.Language, error) {
	found, _ := filepath.Glob(filepath.Join(dir, "languages", "*", "model.safetensors"))
	var names []string
	for _, p := range found {
		names = append(names, filepath.Base(filepath.Dir(p)))
	}
	sort.Strings(names)
	name := want
	if name == "" {
		switch {
		case len(names) == 1:
			name = names[0]
		default:
			name = pockettts.DefaultLanguage
		}
	}
	has := false
	for _, n := range names {
		has = has || n == name
	}
	if !has {
		return pockettts.Language{}, fmt.Errorf("%s holds Pocket TTS for %s, not %s", dir, strings.Join(names, ", "), name)
	}
	return pockettts.LookupLanguage(name)
}

// pocketVoices lists the voices the checkpoint ships for a language.
func pocketVoices(dir, lang string) []string {
	found, _ := filepath.Glob(filepath.Join(dir, "languages", lang, "embeddings", "*.safetensors"))
	names := make([]string, 0, len(found))
	for _, p := range found {
		names = append(names, strings.TrimSuffix(filepath.Base(p), ".safetensors"))
	}
	sort.Strings(names)
	return names
}

type pocket struct {
	dir    string
	lang   pockettts.Language
	engine *pockettts.Engine
	info   Info

	mu     sync.Mutex // the engine holds state: one utterance at a time
	loaded map[string]*pockettts.Voice
	cloned *clones[*pockettts.Voice]
}

func openPocket(dir string, o Options) (*pocket, error) {
	lang, err := pocketLanguage(dir, o.Language)
	if err != nil {
		return nil, err
	}
	weights := filepath.Join(dir, lang.WeightsPath())
	tokenizer := filepath.Join(dir, lang.TokenizerPath())
	engine, err := pockettts.Open(pockettts.Options{Weights: weights, Tokenizer: tokenizer, Language: lang.Name})
	if err != nil {
		return nil, err
	}
	voices := pocketVoices(dir, lang.Name)
	def := o.Voice
	if def == "" && len(voices) > 0 {
		def = voices[0]
	}
	if def != "" && !contains(voices, def) {
		engine.Close()
		return nil, fmt.Errorf("voice %q is not among the checkpoint's: %s", def, strings.Join(voices, ", "))
	}
	p := &pocket{dir: dir, lang: lang, engine: engine, loaded: map[string]*pockettts.Voice{},
		cloned: newClones[*pockettts.Voice](keptClones),
		info:   Info{Voices: voices, Default: def, Clone: engine.CanClone(), Languages: []string{lang.Name}}}
	if p.info.Clone {
		p.info.ClipSeconds = pocketClipSeconds
	}
	if len(voices) == 0 && !p.info.Clone {
		engine.Close()
		return nil, fmt.Errorf("%s has neither voices for %s nor the weights to clone one", dir, lang.Name)
	}
	return p, nil
}

func contains(list []string, s string) bool {
	for _, x := range list {
		if x == s {
			return true
		}
	}
	return false
}

func (p *pocket) Info() Info   { return p.info }
func (p *pocket) Close() error { return p.engine.Close() }

// clean rewrites text for the language's tokenizer.
func (p *pocket) clean(text string) string {
	if strings.HasPrefix(p.lang.Name, "french") {
		return CleanFrench(text)
	}
	return CleanBasic(text)
}

func (p *pocket) Speak(ctx context.Context, r Request, frame func([]float32) error) (string, bool, error) {
	p.mu.Lock()
	defer p.mu.Unlock()

	var voice *pockettts.Voice
	used := ""
	if r.Clip != nil {
		if !p.info.Clone {
			return "", false, refuse("these weights cannot clone a voice: they are the build without voice cloning")
		}
		if err := checkClip(r.Clip, p.info.ClipSeconds); err != nil {
			return "", false, err
		}
		v, err := p.cloned.get(r.Clip, func() (*pockettts.Voice, error) { return p.engine.VoiceFromSamples(r.Clip) })
		if err != nil {
			return "", false, refuse("voice: %v", err)
		}
		voice, used = v, "clip"
	} else {
		used = r.Voice
		if !contains(p.info.Voices, used) {
			// An OpenAI client sends its usual provider's name ("alloy"):
			// the default voice answers, and X-Voice-Used says so.
			used = p.info.Default
		}
		if used == "" {
			return "", false, refuse("this checkpoint has no voices: send a clip in voice")
		}
		v, err := p.voice(used)
		if err != nil {
			return "", false, err
		}
		voice = v
	}

	text := p.clean(r.Text)
	if text == "" {
		return "", false, refuse("nothing to say once the text is cleaned")
	}
	var werr error
	settings := pockettts.DefaultSettings(p.lang)
	// gladyss's measured end threshold, rather than the engine's -4.
	settings.EndThreshold = 0
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	settings.Ctx = ctx
	settings.Frame = func(s []float32) {
		if werr != nil {
			return
		}
		if werr = frame(s); werr != nil {
			cancel()
		}
	}
	_, err := p.engine.Synthesize(text, voice, &settings)
	if werr != nil {
		return used, false, werr
	}
	return used, false, err
}

// voice loads a shipped voice once.
func (p *pocket) voice(name string) (*pockettts.Voice, error) {
	if v, ok := p.loaded[name]; ok {
		return v, nil
	}
	v, err := p.engine.LoadVoice(filepath.Join(p.dir, p.lang.EmbeddingPath(name)))
	if err != nil {
		return nil, fmt.Errorf("loading voice %q: %w", name, err)
	}
	p.loaded[name] = v
	return v, nil
}
