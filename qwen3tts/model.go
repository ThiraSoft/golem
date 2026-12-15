package qwen3tts

import (
	"context"
	"fmt"
	"math/rand/v2"
	"path/filepath"

	"github.com/ThiraSoft/golem/nn"
	"github.com/ThiraSoft/golem/qwen"
	"github.com/ThiraSoft/golem/tensors"
	"github.com/ThiraSoft/golem/token/bytebpe"
)

// Options says where the checkpoint is and where it runs.
type Options struct {
	// Dir is the snapshot directory, the one holding config.json and
	// speech_tokenizer/. Empty means Locate().
	Dir string
	// Vulkan puts both stacks on the card, their matrices in Q8_0. Without it
	// they run on the processor in bfloat16, which is how the reference tests
	// run and far too slow to speak in real time.
	Vulkan bool
	// MaxFrames is the longest utterance the talker's cache holds, prompt
	// aside. Zero means 1500, two minutes.
	MaxFrames int
}

// Model is the talker, the code predictor, the tokenizer and the codec.
// It is not safe for concurrent use: one utterance at a time.
type Model struct {
	cfg       *Config
	dir       string
	file      *tensors.Model
	w         *talkerWeights
	talker    *qwen.Model
	predictor *qwen.Model
	vocab     *bytebpe.Vocab
	codec     *Codec
	speaker   *Speaker

	// The text projection of the three tts markers, computed once.
	ttsBOS, ttsEOS, ttsPad []float32
}

// promptFrames bounds the clone prompt: a reference longer than this many
// frames (24 s) is refused rather than cut.
const promptFrames = 300

// Open loads the model. Nothing is drawn yet.
func Open(o Options) (*Model, error) {
	dir := o.Dir
	if dir == "" {
		if dir = Locate(); dir == "" {
			return nil, fmt.Errorf("qwen3tts: %s is not in the Hugging Face cache", Repository)
		}
	}
	cfg, err := LoadConfig(dir)
	if err != nil {
		return nil, err
	}
	f, err := tensors.Open(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		return nil, err
	}
	m := &Model{cfg: cfg, dir: dir, file: f}
	fail := func(err error) (*Model, error) {
		m.Close()
		return nil, err
	}
	var tcfg, pcfg *qwen.Config
	if m.w, tcfg, pcfg, err = loadTalker(f, cfg); err != nil {
		return fail(err)
	}
	frames := o.MaxFrames
	if frames <= 0 {
		frames = 1500
	}
	// The prompt: nine positions of tags, the reference's frames, the text.
	tcfg.MaxContext = 16 + promptFrames + frames
	pcfg.MaxContext = Groups + 1
	if m.vocab, err = bytebpe.LoadFiles(dir); err != nil {
		return fail(err)
	}
	if o.Vulkan {
		toQ8_0(m.w.talker)
		toQ8_0(m.w.predictor)
	}
	m.talker = qwen.NewDense(tcfg, m.w.talker)
	m.predictor = qwen.NewDense(pcfg, m.w.predictor)
	if o.Vulkan {
		if err := m.talker.UseVulkanStack(); err != nil {
			return fail(fmt.Errorf("qwen3tts: the talker on the card: %w", err))
		}
		if err := m.predictor.UseVulkanStack(); err != nil {
			return fail(fmt.Errorf("qwen3tts: the code predictor on the card: %w", err))
		}
	}
	tags := m.projectText([]int32{cfg.TTSBOS, cfg.TTSEOS, cfg.TTSPad})
	m.ttsBOS, m.ttsEOS, m.ttsPad = tags[0], tags[1], tags[2]
	if m.speaker, err = LoadSpeaker(f); err != nil {
		return fail(err)
	}
	if m.codec, err = OpenCodec(filepath.Join(dir, "speech_tokenizer", "model.safetensors")); err != nil {
		return fail(err)
	}
	if o.Vulkan {
		if err := m.codec.Decoder.UseVulkan(); err != nil {
			return fail(err)
		}
	}
	return m, nil
}

// Close releases the card and the mappings.
func (m *Model) Close() error {
	if m.talker != nil {
		m.talker.Close()
	}
	if m.predictor != nil {
		m.predictor.Close()
	}
	if m.codec != nil {
		m.codec.Close()
	}
	if m.file != nil {
		return m.file.Close()
	}
	return nil
}

// Codec is the model's codec, for decoding codes a caller drew itself.
func (m *Model) Codec() *Codec { return m.codec }

// Tokenize writes text as the reference's tokenizer does, special tokens
// parsed.
func (m *Model) Tokenize(text string) []int32 { return m.vocab.Encode(text, false, true) }

// assistant and reference are the reference's two text layouts.
func assistant(text string) string {
	return "<|im_start|>assistant\n" + text + "<|im_end|>\n<|im_start|>assistant\n"
}
func reference(text string) string { return "<|im_start|>assistant\n" + text + "<|im_end|>\n" }

// projectText is the talker's text path: the embedding of each token, then a
// two-layer projection with a SiLU between.
func (m *Model) projectText(ids []int32) [][]float32 {
	w := m.w
	dim := w.textFC1.Cols
	in := nn.NewBatch(dim, len(ids))
	for i, id := range ids {
		w.textEmbed.Row(int(id), in.F[i])
	}
	mid := rowsOf(len(ids), w.textFC1.Rows)
	w.textFC1.MatVecBatch(in, mid)
	hidden := nn.NewBatch(w.textFC1.Rows, len(ids))
	for i := range mid {
		copy(hidden.F[i], mid[i])
		nn.SiLU(hidden.F[i])
	}
	out := rowsOf(len(ids), w.textFC2.Rows)
	w.textFC2.MatVecBatch(hidden, out)
	return out
}

func rowsOf(n, width int) [][]float32 {
	out := make([][]float32, n)
	for i := range out {
		out[i] = make([]float32, width)
	}
	return out
}

// codecRow is one row of the talker's codec embedding.
func (m *Model) codecRow(id int32) []float32 {
	out := make([]float32, m.w.codecEmbed.Cols)
	m.w.codecEmbed.Row(int(id), out)
	return out
}

// frameEmbedding is what a frame of codes enters the talker as: the sum of
// its sixteen embeddings, the first from the talker's table, the others from
// the predictor's.
func (m *Model) frameEmbedding(codes [Groups]int32) []float32 {
	out := m.codecRow(codes[0])
	row := make([]float32, len(out))
	for g := 1; g < Groups; g++ {
		m.w.cpEmbed[g-1].Row(int(codes[g]), row)
		for i, v := range row {
			out[i] += v
		}
	}
	return out
}

func add(a, b []float32) []float32 {
	out := make([]float32, len(a))
	for i := range a {
		out[i] = a[i] + b[i]
	}
	return out
}

// Prompt builds what the talker reads before the first frame, and the text
// rows it reads one a frame after, for text in v's voice. It is the
// reference's in-context clone in its streaming layout (non_streaming_mode
// off): the text is laid over the reference's codes position by position, and
// what is longer than them comes after, a row a frame.
func (m *Model) Prompt(text string, v *Voice, language string) (prompt, trailing [][]float32, err error) {
	c := &m.cfg.Talker
	lang, err := m.cfg.Language(language)
	if err != nil {
		return nil, nil, err
	}
	if len(v.Codes) == 0 || len(v.Codes) > promptFrames {
		return nil, nil, fmt.Errorf("qwen3tts: a reference of %d frames, between 1 and %d", len(v.Codes), promptFrames)
	}
	ids := m.Tokenize(assistant(text))
	if len(ids) < 9 {
		return nil, nil, fmt.Errorf("qwen3tts: nothing to say")
	}
	refIDs := m.Tokenize(reference(v.Text))

	// The tags: think, its bounds and the language, then the speaker, then a
	// pad and the codec's start. Each sits on a text row: pads, then the tts
	// start on the last.
	tags := [][]float32{m.codecRow(c.CodecThink), m.codecRow(c.CodecThinkBOS), m.codecRow(lang), m.codecRow(c.CodecThinkEOS),
		v.Speaker, m.codecRow(c.CodecPad), m.codecRow(c.CodecBOS)}
	prompt = m.projectText(ids[:3]) // <|im_start|>assistant\n
	for i := 0; i < len(tags)-1; i++ {
		text := m.ttsPad
		if i == len(tags)-2 {
			text = m.ttsBOS
		}
		prompt = append(prompt, add(text, tags[i]))
	}

	// The reference's transcript then the text, closed by the tts end, over
	// the codec's start then the reference's frames.
	textRows := m.projectText(append(append([]int32(nil), refIDs[3:len(refIDs)-2]...), ids[3:len(ids)-5]...))
	textRows = append(textRows, m.ttsEOS)
	codecRows := [][]float32{m.codecRow(c.CodecBOS)}
	for _, f := range v.Codes {
		codecRows = append(codecRows, m.frameEmbedding(f))
	}
	for i, cr := range codecRows {
		text := m.ttsPad
		if i < len(textRows) {
			text = textRows[i]
		}
		prompt = append(prompt, add(text, cr))
	}
	if len(textRows) > len(codecRows) {
		trailing = textRows[len(codecRows):]
	} else {
		trailing = [][]float32{m.ttsPad}
	}
	return prompt, trailing, nil
}

// Generate draws text's codes in v's voice and hands each frame to frame as
// soon as it is drawn; an error from frame stops it. It returns how many
// frames were drawn and whether the cap, rather than the model, ended them.
func (m *Model) Generate(ctx context.Context, text string, v *Voice, s Settings, frame func([Groups]int32) error) (int, bool, error) {
	prompt, trailing, err := m.Prompt(text, v, s.Language)
	if err != nil {
		return 0, false, err
	}
	limit := s.MaxFrames
	if limit <= 0 {
		limit = FrameCap(len([]rune(text)))
	}
	if room := m.talker.Cfg.MaxContext - len(prompt); limit > room {
		limit = room
	}
	return m.generate(ctx, prompt, trailing, s, limit, frame)
}

func (m *Model) generate(ctx context.Context, prompt, trailing [][]float32, s Settings, limit int, frame func([Groups]int32) error) (int, bool, error) {
	c := &m.cfg.Talker
	rng := rand.New(rand.NewPCG(s.Seed, s.Seed^0x9e3779b97f4a7c15))
	m.talker.Reset()
	at := qwen.Run(m.talker.Cache(), 0, len(prompt))
	hidden := m.talker.ForwardEmbeddings(prompt, at)
	last := append([]float32(nil), hidden[len(prompt)-1]...)
	logits := make([]float32, c.Vocab)
	product(m.w.codecHead, last, logits)

	drawn := map[int32]bool{}
	for step := 0; step < limit; step++ {
		if err := ctx.Err(); err != nil {
			return step, false, err
		}
		m.process(logits, drawn, step, s.RepetitionPenalty)
		first := draw(logits, s.Temperature, s.TopK, s.TopP, rng, s.Greedy)
		if first == c.CodecEOS {
			return step, false, nil
		}
		drawn[first] = true
		var codes [Groups]int32
		codes[0] = first
		m.predict(last, codes[:], s, rng)
		if err := frame(codes); err != nil {
			return step + 1, false, err
		}
		text := m.ttsPad
		if step < len(trailing) {
			text = trailing[step]
		}
		in := add(m.frameEmbedding(codes), text)
		hidden = m.talker.ForwardEmbeddings([][]float32{in}, qwen.Run(m.talker.Cache(), len(prompt)+step, 1))
		copy(last, hidden[0])
		product(m.w.codecHead, last, logits)
	}
	return limit, true, nil
}

// process is the talker's logits processors, in Hugging Face's order: the
// repetition penalty over the first codes drawn so far, the codes above the
// codebook suppressed but for the end, and the end itself forbidden for the
// first two frames.
func (m *Model) process(logits []float32, drawn map[int32]bool, step int, penalty float64) {
	c := &m.cfg.Talker
	if penalty != 0 && penalty != 1 {
		p := float32(penalty)
		for id := range drawn {
			if logits[id] > 0 {
				logits[id] /= p
			} else {
				logits[id] *= p
			}
		}
	}
	neg := float32(negInf())
	for id := c.Vocab - 1024; id < c.Vocab; id++ {
		if int32(id) != c.CodecEOS {
			logits[id] = neg
		}
	}
	if step < 2 {
		logits[c.CodecEOS] = neg
	}
}

// predict draws codes[1:] after codes[0], from the talker's hidden state that
// drew codes[0].
func (m *Model) predict(talkerHidden []float32, codes []int32, s Settings, rng *rand.Rand) {
	w, p := m.w, m.predictor
	dim := w.cpProj.Rows
	x0 := make([]float32, dim)
	x1 := make([]float32, dim)
	product(w.cpProj, talkerHidden, x0)
	product(w.cpProj, m.codecRow(codes[0]), x1)
	p.Reset()
	h := p.ForwardEmbeddings([][]float32{x0, x1}, qwen.Run(p.Cache(), 0, 2))
	last := append([]float32(nil), h[1]...)
	logits := make([]float32, w.cpHead[0].Rows)
	row := make([]float32, w.cpEmbed[0].Cols)
	for g := 0; g < Groups-1; g++ {
		product(w.cpHead[g], last, logits)
		codes[g+1] = draw(logits, s.SubTemperature, s.SubTopK, s.SubTopP, rng, s.Greedy)
		if g == Groups-2 {
			break
		}
		w.cpEmbed[g].Row(int(codes[g+1]), row)
		product(w.cpProj, row, x0)
		h = p.ForwardEmbeddings([][]float32{x0}, qwen.Run(p.Cache(), 2+g, 1))
		copy(last, h[0])
	}
}
