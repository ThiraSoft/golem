// Command golem-server answers an OpenAI-compatible API over a GGUF, on the
// CPU or, with -vulkan, with the model's blocks and logit head on a Vulkan
// device.
//
//	golem-server -model gemma-4-E2B-it-QAT-Q4_0.gguf -addr :8080
//	golem-server -model Qwen3-4B-Q4_0.gguf -addr :8080
//
// The GGUF architecture selects the inference engine.
// It serves /v1/chat/completions, streamed or not, tool
// declarations included, and /v1/models. It reports the calls the model makes;
// running them is the client's part, as the protocol has it.
package main

import (
	"context"
	"flag"
	"fmt"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"strings"
	"time"

	"github.com/ThiraSoft/golem/cmd/golem-server/speech"
	"github.com/ThiraSoft/golem/cmd/golem-server/studio"
	"github.com/ThiraSoft/golem/engine"
	"github.com/ThiraSoft/golem/flux3"
	"github.com/ThiraSoft/golem/internal/version"
	"github.com/ThiraSoft/golem/krea2"
	"github.com/ThiraSoft/golem/laya"
	"github.com/ThiraSoft/golem/nomic"
	"github.com/ThiraSoft/golem/sample"
	"github.com/ThiraSoft/golem/stt"
	"github.com/ThiraSoft/golem/yue2"
)

func main() {
	model := flag.String("model", os.Getenv("GOLEM_MODEL"), "GGUF file, gemma4, qwen3, qwen35 or qwen4exp (or GOLEM_MODEL)")
	sttDir := flag.String("stt", os.Getenv("GOLEM_STT"), "directory holding a Kyutai STT checkpoint (or GOLEM_STT)")
	ttsDir := flag.String("tts", os.Getenv("GOLEM_TTS"), "directory holding a Pocket TTS or a Qwen3-TTS checkpoint, to answer /v1/audio/speech with (or GOLEM_TTS)")
	ttsLanguage := flag.String("tts-language", os.Getenv("GOLEM_TTS_LANGUAGE"), "Pocket TTS: which of the checkpoint's languages, french_24l among several; Qwen3-TTS: the language a request names none of, french by default (or GOLEM_TTS_LANGUAGE)")
	ttsVoice := flag.String("tts-voice", "", "Pocket TTS: the voice a request names none of; the first of the checkpoint's by default")
	embedPath := flag.String("embed", os.Getenv("GOLEM_EMBED"), "nomic-bert-moe GGUF to answer /v1/embeddings and ollama's /api/embed with (or GOLEM_EMBED)")
	mmproj := flag.String("mmproj", os.Getenv("GOLEM_MMPROJ"), "projector GGUF, which is what lets a model see (or GOLEM_MMPROJ)")
	assistant := flag.String("assistant", os.Getenv("GOLEM_ASSISTANT"), "drafter in a file of its own: a gemma4-assistant GGUF for a Gemma 4 model, the mtp-*.gguf prediction block of a plain (non-UD) Qwen4 quant, or a Qwen3.8 27B's for a qwen35 model published without one, such as Bonsai (or GOLEM_ASSISTANT)")
	draftN := flag.Int("draft-n", 0, "tokens drafted a step: 1 to 3 for a Gemma assistant, up to 3 by default for a qwen35 prediction block, each past the first only when the one before is sure (GOLEM_DRAFT_P_MIN, 0.75), up to 3 for Qwen4, each past the first only when the one before is sure (GOLEM_DRAFT_P_MIN, 0.9); 0 takes the model's default")
	addr := flag.String("addr", "127.0.0.1:8080", "address to listen on")
	context := flag.Int("context", 4096, "positions to keep; the files declare far more than any machine here would survive")
	maxTokens := flag.Int("n", 1024, "most tokens to draw for one answer, when the request names no limit")
	parallel := flag.Int("parallel", 1, "conversations to keep at once; the context is cut into that many slots, each holding its own")
	checkpoints := flag.Int("checkpoints", 3, "copies of a recurrent model's state each conversation keeps, so that a prompt parting from what is held starts from the last one it shares rather than from nothing; the card may grant fewer")
	ttl := flag.Duration("cache-ttl", 0, "forget a conversation's tokens after this long idle; 0 never forgets. The memory is allocated at startup and is released by neither")
	vulkan := flag.Bool("vulkan", false, "put the logit head and the expert stacks on a Vulkan device")
	sttStreams := flag.Int("stt-parallel", 1, "transcriptions to carry at once; they are stepped together, so the trunk's weights are read once for all of them")
	builtinTemplate := flag.Bool("builtin-template", false, "write conversations with golem's own template rather than the one the file carries")
	krea2Dir := flag.String("krea2", os.Getenv("GOLEM_KREA2"), "a ComfyUI directory holding Krea 2's three files, to answer /v1/images/generations with (or GOLEM_KREA2)")
	flux3Dir := flag.String("flux3", os.Getenv("GOLEM_FLUX3"), "a ComfyUI directory holding FLUX 3's three files, to answer /v1/images/generations with (or GOLEM_FLUX3)")
	layaDir := flag.String("laya", os.Getenv("GOLEM_LAYA"), "a Laya checkpoint directory as Hugging Face ships it, to answer Jev's /v1/systemone with (or GOLEM_LAYA)")
	wanDir := flag.String("wan", os.Getenv("GOLEM_WAN"), "a ComfyUI directory holding Wan 2.2's image to video files, to answer /v1/videos/generations with (or GOLEM_WAN)")
	talkDir := flag.String("talk", os.Getenv("GOLEM_TALK"), "a ComfyUI directory holding InfiniteTalk's files, to answer /v1/videos/talk with; it shares -wan's pipeline when both are given (or GOLEM_TALK)")
	faceDir := flag.String("face", os.Getenv("GOLEM_FACE"), "directory holding THA3's converted weights, to answer /v1/face/ with live animated faces (or GOLEM_FACE)")
	yue2Dir := flag.String("yue2", os.Getenv("GOLEM_YUE2"), "directory holding YuE2's GGUF files, to answer yue-server routes with (or GOLEM_YUE2)")
	yue2Context := flag.Int("yue2-context", 24576, "positions to keep in YuE2's KV cache; 24576 by default")
	krea2Keep := flag.Bool("krea2-keep", false, "keep Krea 2's twelve-gigabyte DiT on the card between pictures")
	flux3Keep := flag.Bool("flux3-keep", false, "keep FLUX 3's DiT on the card between pictures")
	showVersion := flag.Bool("version", false, "print the version and exit")
	modelsDir := flag.String("models", os.Getenv("GOLEM_MODELS"), "serve every model of this directory on demand: a request names its model, the server changes model when it must, and the studio page is at / (or GOLEM_MODELS)")
	downloads := flag.Bool("downloads", false, "with -models, allow downloading models from the page even when not listening on the loopback")
	switchTimeout := flag.Duration("switch-timeout", 10*time.Minute, "with -models, how long a request waits for its model to be loaded")
	idle := flag.Duration("idle", 30*time.Minute, "with -models, free the card after this long without a request, while no work runs (a song, a synthesis, a live transcription); 0 keeps the model until another is wanted")
	flag.Usage = func() {
		fmt.Fprintf(os.Stderr, "usage: %s [options]\n", filepath.Base(os.Args[0]))
		flag.PrintDefaults()
	}
	flag.Parse()

	if *showVersion {
		fmt.Println(filepath.Base(os.Args[0]), version.String())
		return
	}

	set := map[string]bool{}
	flag.Visit(func(f *flag.Flag) { set[f.Name] = true })
	anyFamily := *model != "" || *sttDir != "" || *ttsDir != "" || *embedPath != "" || *krea2Dir != "" || *flux3Dir != "" || *layaDir != "" || *yue2Dir != "" || *wanDir != "" || *talkDir != "" || *faceDir != ""
	home, _ := os.UserHomeDir()
	if dir, isDefault := pickModelsRoot(*modelsDir, set, anyFamily, os.Getenv, home); dir != "" {
		if isDefault {
			if err := os.MkdirAll(dir, 0o755); err != nil {
				fail(fmt.Errorf("no model, and the default models directory cannot be made (%v): pass -models, or one of -model, -stt, -tts, -embed, -krea2, -flux3, -laya, -yue2, -wan, -talk or -face", err))
			}
			fmt.Fprintf(os.Stderr, "serving the models in %s (the default; -models or GOLEM_MODELS to choose another)\n", dir)
		}
		*modelsDir = dir
		if err := modelsConflict(set, isDefault); err != nil {
			fail(err)
		}
		o := studio.Overrides{NoVulkan: set["vulkan"] && !*vulkan}
		if set["context"] {
			o.Context = *context
		}
		if set["parallel"] {
			o.Parallel = *parallel
		}
		if err := studio.Run(studio.Config{
			Addr: *addr, Root: *modelsDir, Downloads: studio.DownloadsAllowed(*addr, *downloads),
			Overrides: o, Token: os.Getenv("HF_TOKEN"), SwitchTimeout: *switchTimeout,
			Idle: *idle,
		}); err != nil {
			fail(err)
		}
		return
	}
	if !anyFamily {
		// No home and no XDG_DATA_HOME: no default directory to serve.
		fail(fmt.Errorf("no model: pass -models to serve a directory of models on demand, or one of -model, -stt, -tts, -embed, -krea2, -flux3, -laya, -yue2, -wan, -talk or -face, or set GOLEM_MODELS or XDG_DATA_HOME"))
	}
	if err := faceConflict(set); err != nil {
		fail(err)
	}
	faceSource, faceVulkan = *faceDir, *vulkan
	ttsSource, ttsOptions = *ttsDir, speech.Options{Language: *ttsLanguage, Voice: *ttsVoice, Vulkan: *vulkan}
	if (*wanDir != "" || *talkDir != "") && (*model != "" || *krea2Dir != "" || *flux3Dir != "" || *yue2Dir != "") {
		fail(fmt.Errorf("cannot combine -wan or -talk with -model, -krea2, -flux3 or -yue2 on the card"))
	}
	wanSource, talkSource = *wanDir, *talkDir
	if *krea2Dir != "" && *flux3Dir != "" {
		fail(fmt.Errorf("cannot use -krea2 and -flux3 together"))
	}
	if *yue2Dir != "" {
		if *model != "" || *krea2Dir != "" || *flux3Dir != "" {
			fail(fmt.Errorf("cannot combine -yue2 with -model, -krea2 or -flux3 on the card"))
		}
	}
	// A transcriber or an embedder alone is a whole server. It holds no
	// conversation, so nothing below this - the runner, the slots, the
	// generators - has anything to own, and building them around a model that
	// was never opened would only be a longer way of writing nil.
	if *model == "" {
		serveWithoutConversation(*sttDir, *embedPath, *krea2Dir, *krea2Keep, *flux3Dir, *flux3Keep, *layaDir, *yue2Dir, *yue2Context, *addr, *sttStreams, *vulkan)
		return
	}
	start := time.Now()
	m, err := engine.Open(*model, *context, *parallel)
	if err != nil {
		fail(err)
	}
	defer m.Close()
	if *builtinTemplate {
		m.UseBuiltinTemplate()
	}
	if *assistant != "" {
		if err := m.OpenAssistant(*assistant); err != nil {
			fail(err)
		}
	}
	m.SetDraftDepth(*draftN)
	m.SetCheckpoints(*checkpoints)
	if *vulkan {
		if err := m.UseVulkan(); err != nil {
			fail(err)
		}
		// The upload rewrites every matrix into the layout its kernels read
		// and hands the copy to the card; the copies are garbage the moment
		// they are across, but the runtime returns such memory to the system
		// at its own pace, and a server sits on it for its whole life. On
		// Bonsai 2 27B that was seven gigabytes resident for nothing.
		debug.FreeOSMemory()
	}

	params := m.Sampling

	// One goroutine owns the model; every conversation asks it for its passes,
	// and what is waiting at the moment a pass is built goes into it together.
	if *mmproj != "" {
		if err := m.OpenProjector(*mmproj); err != nil {
			fail(err)
		}
	}
	runner := NewRunner(m.Forward)
	// A card reads a prompt at five times the rate the processor's width gets
	// out of it; context.go's devicePassWidth says the measurement.
	if _, blocks := m.Vulkan(); blocks {
		runner.OnDevice()
	}
	if v, ok := m.Media(); ok {
		runner.SetVision(v)
	}
	// Weigh writes a question's options side by side when the engine can.
	if b, ok := m.Branches(); ok {
		runner.SetBranches(b)
	}
	// A drafter, when the model has one where its caches are: the checkpoint's
	// own prediction block (qwen35), or the assistant -assistant opened (gemma). It draws a second token out of the same
	// reading of the weights, for a conversation drawing alone; two of them are
	// better served by the pass that carries both, and Runner.CanDraft is what
	// weighs the two. qwen35/speculate.go says what the bargain is.
	drafting := false
	sp, reset, err := engine.NewSpeculator(m.Forward)
	if err != nil {
		fail(err)
	}
	if sp != nil {
		runner.UseDrafter(sp, reset)
		drafting = true
	}
	stop := make(chan struct{})
	defer close(stop)
	go runner.Run(stop)

	// One generator per slot: they share the weights, the vocabulary and the
	// count of calls handed out, and differ only in which cache they write.
	calls := 0
	slots := make([]*slot, m.Slots())
	for i := range slots {
		ctx := NewSlotContext(runner, i, m.Window, m.SlotContext(), time.Now, *ttl)
		ctx.SetRing(m.WindowRing())
		ctx.SetRecurrent(m.Recurrent)
		gen := NewGenerator(ctx, m.Vocab, m.Template, m.Vocabulary, *maxTokens)
		gen.calls = &calls
		slots[i] = &slot{index: i, ctx: ctx, gen: gen}
	}
	pool := NewPool(slots, time.Now)
	name := strings.TrimSuffix(filepath.Base(*model), ".gguf")
	server := NewServer(pool, m.Vocab, name, m.Template, params)
	if v, ok := m.Media(); ok {
		server.SetVision(v)
	}
	if *sttDir != "" {
		opts, err := stt.Locate(*sttDir)
		if err != nil {
			fail(err)
		}
		sttModel, err := stt.Open(opts)
		if err != nil {
			fail(err)
		}
		defer sttModel.Close()
		sttOnVulkan(sttModel, *vulkan, *sttStreams)
		server.SetSTT(sttModel)
		if group := sttGroupFor(sttModel, *sttStreams); group != nil {
			defer group.Close()
			server.SetSTTGroup(group)
		}
	}
	if ttsSource != "" {
		e := openTTS()
		defer e.Close()
		server.SetTTS(e)
	}
	if *embedPath != "" {
		e := openEmbedder(*embedPath, *vulkan)
		defer e.Close()
		server.SetEmbedder(e)
	}
	if faceSource != "" {
		server.SetFace(openFace(faceSource, faceVulkan))
	}
	if *krea2Dir != "" {
		p := openKrea2(*krea2Dir, *krea2Keep)
		defer p.Close()
		server.SetKrea2(p)
	}
	if *flux3Dir != "" {
		p := openFlux3(*flux3Dir, *flux3Keep)
		defer p.Close()
		server.SetFlux3(p)
	}
	if *layaDir != "" {
		d := openLaya(*layaDir, *vulkan)
		defer d.Close()
		server.SetDecider(d)
	}

	head := vulkanLine(m)
	draft := ""
	if drafting {
		draft = ", drafting"
	}
	fmt.Fprintf(os.Stderr, "%s: %s, %d blocks, %d positions in %d slot(s) of %d, %s%s, loaded in %s on %d cores\n",
		name, m.Name, m.Blocks, *context, m.Slots(), m.SlotContext(), head, draft,
		time.Since(start).Round(time.Millisecond), runtime.NumCPU())
	fmt.Fprintf(os.Stderr, "template: %s\n", m.TemplateFrom)

	// The image tower, when there is one. It is worth a line of its own: a
	// tower that did not fit beside the model still runs on the card, and the
	// difference is a tenth of a second an image rather than a wrong answer.
	if on, resident := m.VisionVulkan(); on {
		how := "one group of weights at a time across the bus"
		if resident {
			how = "resident"
		}
		fmt.Fprintf(os.Stderr, "image tower on vulkan, %s\n", how)
	}

	// The port is taken before it is announced: an address already in use must
	// not be reported as a server that is listening.
	listener, err := net.Listen("tcp", *addr)
	if err != nil {
		fail(err)
	}
	fmt.Fprintf(os.Stderr, "listening on http://%s/v1 - %d conversations at once, batched into one pass\n",
		listener.Addr(), m.Slots())
	if err := http.Serve(listener, logging(os.Stderr, server.Handler())); err != nil {
		fail(err)
	}
}

// sttGroupFor is the group that carries more than one transcription at once, or
// nil for a server carrying one: a group of one is a gathering window and a
// goroutine around a stream that would step alone anyway.
//
// It is a function and not four lines in main because main names a flag
// `context`, which hides the package of the same name for the rest of it.
func sttGroupFor(m *stt.Model, streams int) *stt.Group {
	if streams <= 1 {
		return nil
	}
	return m.Group(context.Background(), streams)
}

// sttOnVulkan puts the trunk's four products on the card, at the width the
// group will run. It fails loudly rather than falling back: a server told
// -vulkan and left on the processor would be a capacity plan built on a flag
// that did nothing.
func sttOnVulkan(m *stt.Model, vulkan bool, streams int) {
	if !vulkan {
		return
	}
	if streams < 1 {
		streams = 1
	}
	if err := m.UseVulkan(streams); err != nil {
		fail(fmt.Errorf("stt on vulkan: %w", err))
	}
	fmt.Fprintf(os.Stderr, "stt trunk on vulkan in %s, passes of %d\n", m.Quant(), streams)
}

// serveWithoutConversation runs a server carrying an STT, an embedder, or
// both, and no conversation. Server.Handler registers the conversation route
// only when there is a pool, so what this listens on is /v1/models and the
// routes of what it carries.
// faceSource is -face's directory, faceVulkan whether its faces pose on the
// card.
var (
	faceSource string
	faceVulkan bool
)

// ttsSource is -tts's directory, ttsOptions the flags that go with it.
var (
	ttsSource  string
	ttsOptions speech.Options
)

// openTTS opens -tts's checkpoint and says what it holds.
func openTTS() speech.Engine {
	start := time.Now()
	e, err := speech.Open(ttsSource, ttsOptions)
	if err != nil {
		fail(fmt.Errorf("tts: %w", err))
	}
	info := e.Info()
	kind, _ := speech.Detect(ttsSource)
	what := fmt.Sprintf("%d voices", len(info.Voices))
	if info.Clone {
		what += ", cloning"
	}
	fmt.Fprintf(os.Stderr, "tts: %s from %s in %s, %s, %s\n", kind, ttsSource, time.Since(start).Round(time.Millisecond), strings.Join(info.Languages, " "), what)
	if kind == "qwen" && !ttsOptions.Vulkan {
		fmt.Fprintln(os.Stderr, "tts: Qwen3-TTS on the processor runs far below real time; pass -vulkan")
	}
	return e
}

// wanSource is -wan's directory.
var wanSource, talkSource string

func serveWithoutConversation(dir, embedPath, krea2Dir string, krea2Keep bool, flux3Dir string, flux3Keep bool, layaDir, yue2Dir string, yue2Context int, addr string, streams int, vulkan bool) {
	start := time.Now()
	var name string
	var carries []string
	server := NewServer(nil, nil, "", nil, sample.Params{})

	if dir != "" {
		opts, err := stt.Locate(dir)
		if err != nil {
			fail(err)
		}
		model, err := stt.Open(opts)
		if err != nil {
			fail(err)
		}
		defer model.Close()
		name = filepath.Base(filepath.Clean(dir))
		sttOnVulkan(model, vulkan, streams)
		server.SetSTT(model)
		if group := sttGroupFor(model, streams); group != nil {
			defer group.Close()
			server.SetSTTGroup(group)
		}
		carrying := "one at a time"
		if streams > 1 {
			carrying = fmt.Sprintf("%d at a time, stepped together", streams)
		}
		carries = append(carries, "transcriptions "+carrying)
		fmt.Fprintf(os.Stderr, "%s: speech to text, trunk in %s\n", name, model.Quant())
	}
	if ttsSource != "" {
		e := openTTS()
		defer e.Close()
		server.SetTTS(e)
		if name == "" {
			name = filepath.Base(filepath.Clean(ttsSource))
		}
		carries = append(carries, "speech")
	}
	if embedPath != "" {
		e := openEmbedder(embedPath, vulkan)
		defer e.Close()
		server.SetEmbedder(e)
		if name == "" {
			name = strings.TrimSuffix(filepath.Base(embedPath), ".gguf")
		}
		carries = append(carries, "embeddings")
	}
	if faceSource != "" {
		server.SetFace(openFace(faceSource, faceVulkan))
		if name == "" {
			name = "tha3"
		}
		carries = append(carries, "faces")
	}
	if krea2Dir != "" {
		p := openKrea2(krea2Dir, krea2Keep)
		defer p.Close()
		server.SetKrea2(p)
		if name == "" {
			name = "krea2"
		}
		carries = append(carries, "pictures")
	}
	if flux3Dir != "" {
		p := openFlux3(flux3Dir, flux3Keep)
		defer p.Close()
		server.SetFlux3(p)
		if name == "" {
			name = "flux3"
		}
		carries = append(carries, "pictures")
	}
	if layaDir != "" {
		d := openLaya(layaDir, vulkan)
		defer d.Close()
		server.SetDecider(d)
		if name == "" {
			name = "laya"
		}
		carries = append(carries, "decisions")
	}
	if yue2Dir != "" {
		p, err := openYuE2(yue2Dir, yue2Context)
		if err != nil {
			fail(err)
		}
		defer p.Close()
		server.SetYuE2(p, filepath.Join(yue2Dir, "YuE2-3B-Q8_0.gguf"))
		defer server.Close()
		if name == "" {
			name = "yue2"
		}
		carries = append(carries, "songs")
	}
	if wanSource != "" || talkSource != "" {
		p, err := openWan(wanSource, talkSource)
		if err != nil {
			fail(fmt.Errorf("wan: %w", err))
		}
		defer p.Close()
		if wanSource != "" {
			server.SetWan(p)
		}
		if talkSource != "" {
			server.SetTalk(p)
		}
		if name == "" {
			name = "wan"
		}
		carries = append(carries, "videos")
		if wanSource != "" {
			fmt.Fprintf(os.Stderr, "wan from %s, every network read when a video wants it\n", wanSource)
		}
		if talkSource != "" {
			fmt.Fprintf(os.Stderr, "talk from %s, every network read when a video wants it\n", talkSource)
		}
	}
	server.name = name

	listener, err := net.Listen("tcp", addr)
	if err != nil {
		fail(err)
	}
	fmt.Fprintf(os.Stderr, "loaded in %s on %d cores\n", time.Since(start).Round(time.Millisecond), runtime.NumCPU())
	fmt.Fprintf(os.Stderr, "listening on http://%s/v1 - %s only\n", listener.Addr(), strings.Join(carries, " and "))
	if err := http.Serve(listener, logging(os.Stderr, server.Handler())); err != nil {
		fail(err)
	}
}

// openYuE2 opens YuE2's Q8_0 backbone and VAE on Vulkan and says how long it took.
func openYuE2(dir string, context int) (*yue2.Pipeline, error) {
	start := time.Now()
	p, err := yue2.Open(yue2.Options{
		Dir:     dir,
		Model:   "Q8_0",
		Context: context,
	})
	if err != nil {
		return nil, fmt.Errorf("yue2: %w", err)
	}
	fmt.Fprintf(os.Stderr, "yue2 from %s, Q8_0, context %d, loaded in %s\n",
		dir, p.Context(), time.Since(start).Round(time.Millisecond))
	return p, nil
}

// openLaya opens a Laya checkpoint, on the card when -vulkan says so, and
// says where it ended up.
func openLaya(dir string, vulkan bool) *laya.Model {
	start := time.Now()
	m, err := laya.Open(dir)
	if err != nil {
		fail(fmt.Errorf("laya: %w", err))
	}
	where := "on cpu"
	if vulkan {
		if err := m.UseVulkan(); err != nil {
			fail(fmt.Errorf("laya on vulkan: %w", err))
		}
		where = "on vulkan"
	}
	fmt.Fprintf(os.Stderr, "laya from %s, %s, loaded in %s\n", dir, where, time.Since(start).Round(time.Millisecond))
	return m
}

// openKrea2 readies Krea 2 from a ComfyUI directory. Its DiT is read at the
// first picture, and kept on the card after it when keep says so.
func openKrea2(dir string, keep bool) *krea2.Pipeline {
	o := krea2.ComfyUI(dir)
	o.Keep = keep
	if keep {
		go prefetchDiT(o.DiT)
	}
	p, err := krea2.Open(o)
	if err != nil {
		fail(fmt.Errorf("krea2: %w", err))
	}
	how := "read for each picture"
	if keep {
		how = "kept on the card after the first picture"
	}
	fmt.Fprintf(os.Stderr, "krea2 from %s, the DiT %s\n", dir, how)
	return p
}

// openFlux3 readies FLUX 3 from a ComfyUI directory. Its DiT is read at the
// first picture, and kept on the card after it when keep says so.
func openFlux3(dir string, keep bool) *flux3.Pipeline {
	o := flux3.ComfyUI(dir)
	o.Keep = keep
	if keep {
		go prefetchDiT(o.DiT)
	}
	p, err := flux3.Open(o)
	if err != nil {
		fail(fmt.Errorf("flux3: %w", err))
	}
	how := "read for each picture"
	if keep {
		how = "kept on the card after the first picture"
	}
	fmt.Fprintf(os.Stderr, "flux3 from %s, the DiT %s\n", dir, how)
	return p
}

// openEmbedder opens the embedding model, on the card when -vulkan says so,
// and says where it ended up.
func openEmbedder(path string, vulkan bool) *nomic.Model {
	start := time.Now()
	e, err := nomic.Open(path)
	if err != nil {
		fail(fmt.Errorf("embedder: %w", err))
	}
	where := "on cpu"
	if vulkan {
		if err := e.UseVulkan(); err != nil {
			fail(fmt.Errorf("embedder on vulkan: %w", err))
		}
		where = "on vulkan"
	}
	fmt.Fprintf(os.Stderr, "%s: %d blocks, %d-wide vectors, context %d, %s, loaded in %s\n",
		strings.TrimSuffix(filepath.Base(path), ".gguf"), e.Cfg.Blocks, e.Cfg.Dim, e.Cfg.Context,
		where, time.Since(start).Round(time.Millisecond))
	return e
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, "golem-server:", err)
	os.Exit(1)
}

// vulkanLine names what ended up on the card, for the startup line.
func vulkanLine(m *engine.Model) string {
	head, blocks := m.Vulkan()
	if blocks && m.Name == "qwen4exp" {
		return "routed experts and head on vulkan"
	}
	switch {
	case head && blocks:
		return "blocks and head on vulkan"
	case blocks:
		return "blocks on vulkan"
	case head:
		return "head on vulkan"
	}
	return "all on cpu"
}

// modelsConflict refuses, with -models, a flag it would not use: a family
// flag (on demand, the request names the model) or one the children do not
// get, which would otherwise be ignored without a word.
func modelsConflict(set map[string]bool, isDefault bool) error {
	via := "-models"
	switch {
	case isDefault:
		via = "the default models directory, served when no model is given,"
	case !set["models"]:
		via = "-models (here GOLEM_MODELS)"
	}
	for _, f := range []string{"model", "stt", "tts", "embed", "mmproj", "assistant", "krea2", "flux3", "laya", "yue2", "wan", "talk", "face"} {
		if set[f] {
			return fmt.Errorf("%s serves the models of its directory on demand: drop -%s", via, f)
		}
	}
	used := map[string]bool{"models": true, "addr": true, "downloads": true, "switch-timeout": true, "idle": true,
		"vulkan": true, "context": true, "parallel": true}
	for f := range set {
		if !used[f] {
			return fmt.Errorf("-%s has no effect with %s, which passes on -vulkan, -context and -parallel only", f, via)
		}
	}
	return nil
}

// defaultModelsRoot is where models live when nothing says otherwise:
// $XDG_DATA_HOME/golem/models, or ~/.local/share/golem/models when the
// variable is unset or, as the XDG rule has it, not an absolute path.
func defaultModelsRoot(getenv func(string) string, home string) string {
	if d := getenv("XDG_DATA_HOME"); filepath.IsAbs(d) {
		return filepath.Join(d, "golem", "models")
	}
	if home == "" {
		return "" // not a directory relative to wherever the server started
	}
	return filepath.Join(home, ".local", "share", "golem", "models")
}

// pickModelsRoot settles the directory served on demand: modelsRoot's, or
// the default when neither a directory nor a family was given at all.
func pickModelsRoot(dir string, set map[string]bool, anyFamily bool, getenv func(string) string, home string) (root string, isDefault bool) {
	if r := modelsRoot(dir, set); r != "" {
		return r, false
	}
	if anyFamily {
		return "", false
	}
	if d := defaultModelsRoot(getenv, home); d != "" {
		return d, true
	}
	return "", false
}

// modelsRoot is the directory to serve on demand: -models, or GOLEM_MODELS
// unless a family flag says the server is started on one model.
func modelsRoot(dir string, set map[string]bool) string {
	if set["models"] {
		return dir
	}
	for _, f := range []string{"model", "stt", "tts", "embed", "krea2", "flux3", "laya", "yue2", "wan", "talk"} {
		if set[f] {
			return ""
		}
	}
	return dir
}
