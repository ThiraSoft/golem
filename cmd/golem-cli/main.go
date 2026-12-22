// Command golem-cli holds a conversation with a GGUF model, on the CPU or, with
// -vulkan, with its blocks and its logit head on a Vulkan device.
//
//	golem-cli -model gemma-4-E2B-it-QAT-Q4_0.gguf
//	golem-cli -model Qwen3-4B-Q4_0.gguf -p "Explain a mutex in one sentence." -stats
//
// The GGUF architecture selects the inference engine.
//
// With -p it answers once and exits; without, it reads turns from the terminal
// until end of file.
package main

import (
	"bufio"
	"flag"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/ThiraSoft/golem/engine"
	"github.com/ThiraSoft/golem/grammar/schema"
	"github.com/ThiraSoft/golem/internal/version"
)

// stringList collects a flag given more than once, in the order it was given.
type stringList []string

func (s *stringList) String() string     { return strings.Join(*s, ", ") }
func (s *stringList) Set(v string) error { *s = append(*s, v); return nil }

// readAll reads the named files, still encoded: what decodes a picture is the
// engine that is about to look at it.
func readAll(paths []string) ([][]byte, error) {
	if len(paths) == 0 {
		return nil, nil
	}
	out := make([][]byte, len(paths))
	for i, path := range paths {
		raw, err := os.ReadFile(path)
		if err != nil {
			return nil, err
		}
		out[i] = raw
	}
	return out, nil
}

func main() {
	model := flag.String("model", os.Getenv("GOLEM_MODEL"), "GGUF file, gemma4, qwen3, qwen35 or qwen4exp (or GOLEM_MODEL)")
	context := flag.Int("context", 4096, "positions to keep; the files declare far more than any machine here would survive")
	system := flag.String("system", "", "system message opening the conversation")
	think := flag.Bool("think", false, "open the system turn with the thinking marker")
	draft := flag.Bool("draft", true, "let a model that can draft — a checkpoint carrying a prediction block, or one given -assistant — draft; -draft=false generates a token at a time, which is what drafting is worth measured against")
	maxTokens := flag.Int("n", 512, "most tokens to draw for one answer")
	temp := flag.Float64("temp", -1, "temperature; 0 is greedy, negative takes the file's own value")
	topK := flag.Int("top-k", -1, "candidates kept; 0 keeps all, negative takes the file's own value")
	topP := flag.Float64("top-p", -1, "share of the mass kept; negative takes the file's own value")
	seed := flag.Uint64("seed", 0, "seed of the draw; 0 for a different answer every time")
	repeatPenalty := flag.Float64("repeat-penalty", -1, "divide the logit of a token already in the conversation; 1 is no penalty, negative takes the file's own value")
	repeatLastN := flag.Int("repeat-last-n", -2, "how many of the conversation's last tokens the penalties read; 0 turns them off, -1 reads the whole conversation")
	freqPenalty := flag.Float64("frequency-penalty", -1, "subtract this once per appearance in that window; negative takes the file's own value")
	presPenalty := flag.Float64("presence-penalty", -1, "subtract this once for any appearance at all; negative takes the file's own value")
	mmproj := flag.String("mmproj", os.Getenv("GOLEM_MMPROJ"), "projector GGUF, which is what lets a model see (or GOLEM_MMPROJ)")
	assistant := flag.String("assistant", os.Getenv("GOLEM_ASSISTANT"), "drafter in a file of its own: a gemma4-assistant GGUF for a Gemma 4 model, the mtp-*.gguf prediction block of a plain (non-UD) Qwen4 quant, or a Qwen3.8 27B's for a qwen35 model published without one, such as Bonsai (or GOLEM_ASSISTANT)")
	draftN := flag.Int("draft-n", 0, "tokens drafted a step: 1 to 3 for a Gemma assistant, up to 3 by default for a qwen35 prediction block, each past the first only when the one before is sure (GOLEM_DRAFT_P_MIN, 0.75), up to 3 for Qwen4, each past the first only when the one before is sure (GOLEM_DRAFT_P_MIN, 0.9); 0 takes the model's default")
	var images stringList
	flag.Var(&images, "image", "a picture to put in the first turn; repeat for several")
	var recordings stringList
	flag.Var(&recordings, "audio", "a sound file — WAV, MP3 or FLAC — to put in the first turn; repeat for several")
	jsonOut := flag.Bool("json", false, "answer with a JSON value, whatever its shape")
	jsonSchema := flag.String("json-schema", "", "file holding a JSON Schema the answer has to satisfy")
	grammarFile := flag.String("grammar", "", "file holding a GBNF grammar the answer has to satisfy")
	prompt := flag.String("p", "", "answer this and exit, instead of reading turns")
	stats := flag.Bool("stats", false, "report tokens and speed after each answer")
	vulkan := flag.Bool("vulkan", false, "put the logit head and the expert stacks on a Vulkan device")
	sttDir := flag.String("stt", os.Getenv("GOLEM_STT"), "what transcribes: a directory holding a Kyutai STT checkpoint, or a Voxtral Realtime GGUF (or GOLEM_STT)")
	transcribe := flag.String("transcribe", "", "sound file to transcribe; prints the text and exits")
	listen := flag.Bool("listen", false, "transcribe the microphone until interrupted")
	builtinTemplate := flag.Bool("builtin-template", false, "write the conversation with golem's own template rather than the one the file carries")
	showVersion := flag.Bool("version", false, "print the version and exit")
	flag.Usage = func() {
		fmt.Fprintf(os.Stderr, "usage: %s [options]\n", filepath.Base(os.Args[0]))
		flag.PrintDefaults()
	}
	flag.Parse()

	if *showVersion {
		fmt.Println(filepath.Base(os.Args[0]), version.String())
		return
	}

	if *transcribe != "" && *listen {
		fail(fmt.Errorf("cannot use both -transcribe and -listen"))
	}
	if *transcribe != "" {
		if *sttDir == "" {
			fail(fmt.Errorf("no STT checkpoint: pass -stt, or set GOLEM_STT"))
		}
		if err := runTranscribe(*sttDir, *transcribe, *vulkan); err != nil {
			fail(err)
		}
		return
	}
	if *listen {
		if *sttDir == "" {
			fail(fmt.Errorf("no STT checkpoint: pass -stt, or set GOLEM_STT"))
		}
		if err := runListen(*sttDir, *vulkan); err != nil {
			fail(err)
		}
		return
	}

	if *model == "" {
		fail(fmt.Errorf("no model: pass -model, or set GOLEM_MODEL"))
	}
	if len(images) > 0 && *mmproj == "" {
		fail(fmt.Errorf("-image needs -mmproj: the projector is a separate file, and this model was opened without one"))
	}
	if len(recordings) > 0 && *mmproj == "" {
		fail(fmt.Errorf("-audio needs -mmproj: the projector is a separate file, and this model was opened without one"))
	}

	start := time.Now()
	m, err := engine.Open(*model, *context)
	if err != nil {
		fail(err)
	}
	defer m.Close()
	if *builtinTemplate {
		m.UseBuiltinTemplate()
	}
	if *mmproj != "" {
		if err := m.OpenProjector(*mmproj); err != nil {
			fail(err)
		}
	}
	if *assistant != "" {
		if err := m.OpenAssistant(*assistant); err != nil {
			fail(err)
		}
	}
	m.SetDraftDepth(*draftN)
	if !*draft {
		// Before the upload, not after: what a checkpoint's prediction block
		// costs on the card is decided when the weights go over, and on the
		// 27B it is the difference between a resident model and an exiled
		// logit head.
		m.SkipDraftBlock()
	}
	if *vulkan {
		if err := m.UseVulkan(); err != nil {
			fail(err)
		}
	}
	loading := time.Since(start)

	params := m.Sampling
	if *temp >= 0 {
		params.Temperature = float32(*temp)
	}
	if *topK >= 0 {
		params.TopK = *topK
	}
	if *topP >= 0 {
		params.TopP = float32(*topP)
	}
	if *repeatPenalty >= 0 {
		params.PenaltyRepeat = float32(*repeatPenalty)
	}
	// -2 is this flag's own "not given": -1 is a window of the whole
	// conversation, which is a value a caller may actually want.
	if *repeatLastN > -2 {
		params.PenaltyLastN = *repeatLastN
	}
	if *freqPenalty >= 0 {
		params.PenaltyFreq = float32(*freqPenalty)
	}
	if *presPenalty >= 0 {
		params.PenaltyPresent = float32(*presPenalty)
	}
	params.Seed = *seed
	if params.Seed == 0 {
		params.Seed = rand.Uint64()
	}

	if *stats {
		where := vulkanLine(m)
		fmt.Fprintf(os.Stderr, "%s: %s, %d blocks, %d positions, vocabulary %d, %s, loaded in %s on %d cores\n",
			filepath.Base(*model), m.Name, m.Blocks, *context, m.Vocabulary, where,
			loading.Round(time.Millisecond), runtime.NumCPU())
		fmt.Fprintf(os.Stderr, "template: %s\n", m.TemplateFrom)
		fmt.Fprintf(os.Stderr, "sampling: temperature %g, top-k %d, top-p %g, seed %d\n",
			params.Temperature, params.TopK, params.TopP, params.Seed)
		if params.PenaltyRepeat != 1 || params.PenaltyFreq != 0 || params.PenaltyPresent != 0 {
			fmt.Fprintf(os.Stderr, "penalties: repeat %g, frequency %g, presence %g, over the last %d tokens\n",
				params.PenaltyRepeat, params.PenaltyFreq, params.PenaltyPresent, params.PenaltyLastN)
		}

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
	}

	// What the answers have to look like, as GBNF, whichever of the three
	// flags asked for it.
	constraint, err := constraintOf(*jsonOut, *jsonSchema, *grammarFile)
	if err != nil {
		fail(err)
	}

	newSession := func() *Session {
		s := NewSession(m.Forward, m.Vocab, m.Template, params,
			m.Vocabulary, *context, *maxTokens, *system, *think)
		// A card reads a prompt some five times faster than the width the
		// processor's caches want; session.go's devicePassWidth measures it.
		if _, blocks := m.Vulkan(); blocks {
			s.OnDevice()
		}
		if v, ok := m.Media(); ok {
			s.SetVision(v)
		}
		if !*draft {
			s.NoDraft()
		}
		if constraint != "" {
			if err := s.Constrain(constraint); err != nil {
				fail(err)
			}
		}
		return s
	}
	session := newSession()
	out := bufio.NewWriter(os.Stdout)

	// The pictures and the recordings go with the first turn and are not
	// repeated after it: the conversation keeps them, and the model has
	// already looked and listened.
	pending, pendingAudio := images, recordings
	answer := func(text string) {
		raw, err := readAll(pending)
		if err != nil {
			fail(err)
		}
		heard, err := readAll(pendingAudio)
		if err != nil {
			fail(err)
		}
		pending, pendingAudio = nil, nil
		turn, err := session.AskWithMedia(text, raw, heard, &flushing{out})
		out.Flush()
		fmt.Println()
		if err != nil {
			fail(err)
		}
		if *stats {
			report(turn)
		}
	}

	if *prompt != "" {
		answer(*prompt)
		return
	}

	fmt.Fprintln(os.Stderr, "Type a message. /reset forgets the conversation, end of file leaves.")
	in := bufio.NewScanner(os.Stdin)
	in.Buffer(make([]byte, 0, 64<<10), 1<<20)
	for {
		fmt.Fprint(os.Stderr, "> ")
		if !in.Scan() {
			break
		}
		line := strings.TrimSpace(in.Text())
		switch {
		case line == "":
			continue
		case line == "/reset":
			m.Forward.Reset()
			session = newSession()
			fmt.Fprintln(os.Stderr, "(forgotten)")
			continue
		}
		answer(line)
	}
	if err := in.Err(); err != nil {
		fail(err)
	}
}

// flushing writes a token to the terminal as soon as it exists, rather than
// when the buffer happens to fill.
type flushing struct{ w *bufio.Writer }

func (f *flushing) Write(p []byte) (int, error) {
	n, err := f.w.Write(p)
	if err != nil {
		return n, err
	}
	return n, f.w.Flush()
}

func report(t Turn) {
	rate := func(n int, d time.Duration) float64 {
		if d <= 0 {
			return 0
		}
		return float64(n) / d.Seconds()
	}
	note := ""
	if t.Truncated {
		note = ", cut short"
	}
	if t.Drafted > 0 {
		note += fmt.Sprintf(", %d of %d drafts kept (%.0f%%)",
			t.Accepted, t.Drafted, 100*float64(t.Accepted)/float64(t.Drafted))
	}
	fmt.Fprintf(os.Stderr, "%d prompt tokens in %s (%.1f/s), %d generated in %s (%.2f/s)%s\n",
		t.Prompt, t.Prefill.Round(time.Millisecond), rate(t.Prompt, t.Prefill),
		t.Generated, t.Decode.Round(time.Millisecond), rate(t.Generated, t.Decode), note)
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, "golem-cli:", err)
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

// constraintOf reads the grammar the flags ask for. The three of them say the
// same thing in three ways, so a command line that names two of them is a
// command line that has not decided.
func constraintOf(anyJSON bool, schemaFile, grammarFile string) (string, error) {
	named := 0
	for _, on := range []bool{anyJSON, schemaFile != "", grammarFile != ""} {
		if on {
			named++
		}
	}
	switch {
	case named == 0:
		return "", nil
	case named > 1:
		return "", fmt.Errorf("-json, -json-schema and -grammar each say what an answer must look like; name one")
	case anyJSON:
		return schema.JSON(), nil
	case schemaFile != "":
		raw, err := os.ReadFile(schemaFile)
		if err != nil {
			return "", err
		}
		return schema.ToGBNF(raw)
	default:
		raw, err := os.ReadFile(grammarFile)
		if err != nil {
			return "", err
		}
		return string(raw), nil
	}
}
