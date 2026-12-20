package speech

import (
	"context"
	"fmt"
	"sort"
	"strings"
	"sync"

	"github.com/ThiraSoft/golem/qwen3tts"
)

// qwenClipSeconds: the clone prompt holds 300 frames, 24 s.
var qwenClipSeconds = [2]int{5, 24}

// iso maps ISO 639-1 codes to the codec's language names.
var iso = map[string]string{
	"fr": "french", "en": "english", "es": "spanish", "de": "german", "it": "italian",
	"pt": "portuguese", "ru": "russian", "ja": "japanese", "ko": "korean", "zh": "chinese",
}

// qwenLanguage resolves a request's language against the codec's names.
func qwenLanguage(want, def string, have []string) (string, error) {
	name := strings.ToLower(strings.TrimSpace(want))
	if name == "" {
		name = def
	}
	if n, ok := iso[name]; ok {
		name = n
	}
	if !contains(have, name) {
		return "", refuse("language %q: this checkpoint speaks %s", want, strings.Join(have, ", "))
	}
	return name, nil
}

type qwen struct {
	model *qwen3tts.Model
	def   string
	info  Info
	mu    sync.Mutex
}

func openQwen(dir string, o Options) (*qwen, error) {
	cfg, err := qwen3tts.LoadConfig(dir)
	if err != nil {
		return nil, err
	}
	var langs []string
	for name := range cfg.Talker.Languages {
		langs = append(langs, name)
	}
	sort.Strings(langs)
	def, err := qwenLanguage(o.Language, "french", langs)
	if err != nil {
		return nil, fmt.Errorf("-tts-language: %v", err)
	}
	m, err := qwen3tts.Open(qwen3tts.Options{Dir: dir, Vulkan: o.Vulkan})
	if err != nil {
		return nil, err
	}
	return &qwen{model: m, def: def, info: Info{Voices: []string{}, Clone: true, ClipSeconds: qwenClipSeconds,
		NeedsVoiceText: true, Languages: langs}}, nil
}

func (q *qwen) Info() Info   { return q.info }
func (q *qwen) Close() error { return q.model.Close() }

func (q *qwen) Speak(ctx context.Context, r Request, frame func([]float32) error) (string, bool, error) {
	if r.Clip == nil {
		return "", false, refuse("this checkpoint has no voices: send a clip in voice")
	}
	if strings.TrimSpace(r.ClipText) == "" {
		return "", false, refuse("voice_text: Qwen3-TTS clones from a clip and what it says")
	}
	if err := checkClip(r.Clip, q.info.ClipSeconds); err != nil {
		return "", false, err
	}
	lang, err := qwenLanguage(r.Language, q.def, q.info.Languages)
	if err != nil {
		return "", false, err
	}
	q.mu.Lock()
	defer q.mu.Unlock()
	v, err := q.model.NewVoice(r.Clip, strings.TrimSpace(r.ClipText))
	if err != nil {
		return "", false, refuse("voice: %v", err)
	}
	s := qwen3tts.DefaultSettings()
	s.Language = lang
	_, capped, err := q.model.Speak(ctx, r.Text, v, s, frame)
	return "clip", capped, err
}
