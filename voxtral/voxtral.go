package voxtral

import (
	"bytes"
	"context"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"unicode/utf8"

	"github.com/ThiraSoft/golem/audio/decode"
	"github.com/ThiraSoft/golem/audio/resample"
	"github.com/ThiraSoft/golem/nn"
	"github.com/ThiraSoft/golem/qwen"
	"github.com/ThiraSoft/golem/tensors"
	"github.com/ThiraSoft/golem/token/bytebpe"
	"github.com/ThiraSoft/golem/vk"
)

// Options is how a model is opened.
type Options struct {
	// Weights is the GGUF file, tokenizer included.
	Weights string
	// Delay is how long the model listens past a sound before it writes it
	// down, in steps of eighty milliseconds, and zero is DefaultDelay. The
	// model was trained from one step to thirty: shorter answers sooner and
	// hears less well.
	Delay int
}

// A Model is the weights and the memory of one transcription: one Live at a
// time runs on it, and Stream waits for its turn.
type Model struct {
	cfg   *config
	w     *weights
	file  *tensors.GGUF
	vocab *bytebpe.Vocab
	delay int

	encoder, decoder *qwen.Model
	dev              *vk.Device

	turn chan struct{} // holds a token while a Live runs
}

// Open maps the file and binds it. The weights stay where they are and are
// read as they are needed.
func Open(o Options) (*Model, error) {
	if o.Delay == 0 {
		o.Delay = DefaultDelay
	}
	if o.Delay < 1 || o.Delay > 30 {
		return nil, fmt.Errorf("voxtral: a delay of %d steps, where the model knows 1 to 30", o.Delay)
	}
	g, err := tensors.OpenGGUF(o.Weights)
	if err != nil {
		return nil, err
	}
	m := &Model{file: g, delay: o.Delay, turn: make(chan struct{}, 1)}
	if m.cfg, err = loadConfig(g); err == nil {
		if m.w, err = loadWeights(g, m.cfg, o.Delay); err == nil {
			m.vocab, err = bytebpe.Load(g, bytebpe.DecodeOnly())
		}
	}
	if err != nil {
		g.Close()
		return nil, err
	}
	m.encoder = qwen.NewDense(m.cfg.encoder, m.w.encoder)
	m.decoder = qwen.NewDense(m.cfg.decoder, m.w.decoder)
	return m, nil
}

// Close waits for the transcription in flight and gives everything back.
func (m *Model) Close() error {
	m.turn <- struct{}{}
	defer func() { <-m.turn }()
	m.encoder.Close()
	m.decoder.Close()
	if m.dev != nil {
		m.dev.Close()
		m.dev = nil
	}
	return m.file.Close()
}

// A Segment is a piece of the transcript, to be put after the ones before it.
type Segment struct {
	Text string
	// Step is the decoder step that wrote it, counted from the start of the
	// sound: Step*80 ms had been heard, and what it says was said Delay steps
	// earlier or more.
	Step int
}

// Live transcribes sound while it arrives. Write hands sound over and returns
// at once; the model runs on a goroutine of its own, and when it is slower
// than the voice it catches up by taking several steps in one read of its
// weights.
type Live struct {
	m    *Model
	ctx  context.Context
	text chan Segment
	done chan struct{}

	mu     sync.Mutex
	inbox  []float32
	ended  bool
	signal chan struct{}
	err    error

	mel  *spectrogram
	stem *stem

	rows     [][]float32 // what the projector made and the decoder has not read
	frames   int         // the encoder's position
	pos      int         // the decoder's
	last     int32
	received int
	started  bool
	finished bool
	partial  []byte // the bytes of a character that is not whole yet
	wrote    bool
	logits   [][]float32
	steps    atomic.Int64

	// passes and guessed count the decoder's passes and the steps its guesses
	// saved, for the measurements.
	passes, guessed int
}

// Stream begins a transcription. It waits for the one before it to end, or
// for ctx.
func (m *Model) Stream(ctx context.Context) (*Live, error) {
	select {
	case m.turn <- struct{}{}:
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	m.encoder.Reset()
	m.decoder.Reset()
	l := &Live{
		m: m, ctx: ctx,
		text: make(chan Segment, 64), done: make(chan struct{}), signal: make(chan struct{}, 1),
		mel: newSpectrogram(m.w, m.cfg.mels), stem: newStem(m.w),
	}
	l.mel.push(make([]float32, leftPadSteps*StepSamples))
	go l.run()
	return l, nil
}

// Text is the transcript as it is written. It closes when the transcription
// is over.
func (l *Live) Text() <-chan Segment { return l.text }

// Write hands over mono samples at SampleRate, of any length.
func (l *Live) Write(samples []float32) {
	l.mu.Lock()
	if !l.ended {
		l.inbox = append(l.inbox, samples...)
	}
	l.mu.Unlock()
	l.wake()
}

// End says there is no more sound. What was heard is still being written:
// Text closes when it all is.
func (l *Live) End() {
	l.mu.Lock()
	l.ended = true
	l.mu.Unlock()
	l.wake()
}

// Close is End, and waits for the transcription to be over. Somebody has to
// be reading Text, or ctx has to end.
func (l *Live) Close() error {
	l.End()
	<-l.done
	return l.Err()
}

// Err is what ended the transcription early, or nil.
func (l *Live) Err() error {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.err
}

// Steps is how far the sound is transcribed, on the clock of Segment.Step: what
// was said up to there is in Text already. A Step long past means silence,
// where a model that is late would show the same lack of words.
func (l *Live) Steps() int { return int(l.steps.Load()) }

// Passes is how many times the decoder read its weights since the prompt, and
// how many steps were taken on a guess and saved it one more. It is for after
// Close.
func (l *Live) Passes() (passes, guessed int) { return l.passes, l.guessed }

func (l *Live) wake() {
	select {
	case l.signal <- struct{}{}:
	default:
	}
}

func (l *Live) run() {
	defer func() {
		// The device's failures reach here as panics, from package qwen.
		if p := recover(); p != nil {
			l.fail(fmt.Errorf("voxtral: %v", p))
		}
		l.mu.Lock()
		l.ended, l.inbox = true, nil // what is still written goes nowhere
		l.mu.Unlock()
		close(l.text)
		<-l.m.turn
		close(l.done)
	}()
	for {
		more := l.receive()
		for l.listen() {
			if !l.speak() {
				return
			}
		}
		if !more {
			l.flush()
			return
		}
		select {
		case <-l.signal:
		case <-l.ctx.Done():
			l.fail(l.ctx.Err())
			return
		}
	}
}

func (l *Live) fail(err error) {
	l.mu.Lock()
	if l.err == nil {
		l.err = err
	}
	l.mu.Unlock()
}

// receive empties the inbox into the spectrogram, and at the end of the sound
// adds the silence the last words need to come out. It says whether there may
// be more.
func (l *Live) receive() bool {
	l.mu.Lock()
	in, ended := l.inbox, l.ended
	l.inbox = nil
	l.mu.Unlock()
	l.mel.push(in)
	l.received += len(in)
	if ended && !l.finished {
		l.finished = true
		silence := (l.m.delay + rightPadSteps) * StepSamples
		if rest := l.received % StepSamples; rest != 0 {
			silence += StepSamples - rest
		}
		// And the half window the last frame looks past the end for.
		l.mel.push(make([]float32, silence+window/2-hop))
	}
	return !ended
}

// listen encodes what sound there is, up to a pass of it, and says whether
// that made anything to decode.
func (l *Live) listen() bool {
	steps := min(l.mel.ready()/melsPerRow, maxSteps)
	if l.m.dev == nil {
		steps = min(steps, maxStepsOnCPU)
	}
	if steps == 0 {
		return false
	}
	rows := l.stem.apply(l.mel.take(steps*melsPerRow), steps*melsPerRow)
	at := make([]qwen.Place, len(rows))
	for i := range at {
		at[i] = qwen.Place{Cache: l.m.encoder.Cache(), Pos: l.frames + i}
	}
	l.frames += len(rows)
	l.rows = append(l.rows, l.m.project(l.m.encoder.ForwardEmbeddings(rows, at))...)
	return true
}

// project joins the encoder's frames four by four and carries them to the
// decoder's width.
func (m *Model) project(frames [][]float32) [][]float32 {
	n := len(frames) / encPerRow
	dim := m.cfg.encoder.Dim
	joined := nn.NewBatch(encPerRow*dim, n)
	for t := range joined.F {
		for i := 0; i < encPerRow; i++ {
			copy(joined.F[t][i*dim:], frames[t*encPerRow+i])
		}
	}
	joined.Quantize()
	hidden := nn.NewBatch(m.cfg.decoder.Dim, n)
	m.w.linear1.MatVecBatch(joined, hidden.F)
	for _, row := range hidden.F {
		nn.GELUErf(row)
	}
	hidden.Quantize()
	out := make([][]float32, n)
	for t := range out {
		out[t] = make([]float32, m.cfg.decoder.Dim)
	}
	m.w.linear2.MatVecBatch(hidden, out)
	return out
}

// speak runs the decoder over the rows that are ready, and says whether the
// transcription goes on.
func (l *Live) speak() bool {
	if !l.started {
		// The prompt is the beginning of the text and as many pads as the model
		// is late, and it is read once there is a row for each of its tokens.
		prompt := make([]int32, 1+leftPadSteps+l.m.delay)
		if len(l.rows) < len(prompt) {
			return true
		}
		for i := range prompt {
			prompt[i] = l.m.cfg.pad
		}
		prompt[0] = bosToken
		hidden := l.forward(prompt)
		l.started = true
		if !l.accept(l.best(hidden[len(hidden)-1:])[0]) {
			return false
		}
		l.steps.Store(int64(max(l.pos-leftPadSteps, 0)))
	}
	for len(l.rows) > 0 {
		if err := l.ctx.Err(); err != nil {
			l.fail(err)
			return false
		}
		n := min(len(l.rows), maxGuess)
		if l.m.dev != nil {
			n = min(n, maxGuessOnCard)
		}
		if l.last != l.m.cfg.pad && l.m.vocab.Kind(l.last) == bytebpe.Control {
			n = 1 // the mark a word begins with, and a word is not a pad
		}
		if !l.step(n) {
			return false
		}
		l.steps.Store(int64(max(l.pos-leftPadSteps, 0)))
	}
	return true
}

// maxGuess is how many steps one pass of the decoder may take. On an i7-9700K
// a pass of one step is 65 ms, nearly all of it reading the weights, and each
// step more is 7. On a card, past four the pass takes the kernels of eight.
const (
	maxGuess       = 8
	maxGuessOnCard = 4
)

// step takes between one step and n of them, in one pass.
//
// The decoder's next input needs the token it has just written, so a pass is
// one step, except that this model writes pads most of the time. When it is
// behind the voice there are rows waiting, so the steps after the first are
// taken along with it as if every token between them were a pad. Those up to
// the first one that is not were right, bit for bit, and cost no read of the
// weights; what follows it is forgotten and its places in the cache are
// written again.
func (l *Live) step(n int) bool {
	tokens := make([]int32, n)
	tokens[0] = l.last
	for i := 1; i < n; i++ {
		tokens[i] = l.m.cfg.pad
	}
	rows, pos := l.rows, l.pos
	hidden := l.forward(tokens)
	l.passes++
	// The head is three hundred megabytes, read once for each token it is
	// asked for, so it is asked no further than the guesses hold: one token at
	// a time on a card, and two on the processor, whose kernel reads a row
	// once for the pair.
	ahead := 2
	if l.m.dev != nil {
		ahead = 1
	}
	var next []int32
	for i := range hidden {
		if i == len(next) {
			next = append(next, l.best(hidden[i:min(i+ahead, n)])...)
		}
		token := next[i]
		l.rows, l.pos = rows[i+1:], pos+i+1
		if !l.accept(token) {
			return false
		}
		if token != l.m.cfg.pad {
			break
		}
		if i > 0 {
			l.guessed++
		}
	}
	return true
}

// forward runs the decoder over a run of tokens, each with its row.
func (l *Live) forward(tokens []int32) [][]float32 {
	at := make([]qwen.Place, len(tokens))
	in := make([][]float32, len(tokens))
	for i, token := range tokens {
		at[i] = qwen.Place{Cache: l.m.decoder.Cache(), Pos: l.pos + i}
		in[i] = make([]float32, l.m.cfg.decoder.Dim)
		qwen.Embed(l.m.w.decoder, token, in[i])
		for j, v := range l.rows[i] {
			in[i][j] += v
		}
	}
	l.rows = l.rows[len(tokens):]
	l.pos += len(tokens)
	return l.m.decoder.ForwardEmbeddings(in, at)
}

// best is the likeliest token after each hidden state.
func (l *Live) best(hidden [][]float32) []int32 {
	for len(l.logits) < len(hidden) {
		l.logits = append(l.logits, make([]float32, l.m.cfg.decoder.Vocab))
	}
	logits := l.logits[:len(hidden)]
	l.m.decoder.LogitsBatch(hidden, logits)
	out := make([]int32, len(hidden))
	for i, row := range logits {
		top := row[0]
		for id, v := range row {
			if v > top {
				top, out[i] = v, int32(id)
			}
		}
	}
	return out
}

// accept keeps one token and sends what it says. It is false when the
// transcription is over.
func (l *Live) accept(token int32) bool {
	l.last = token
	if token == eosToken {
		l.flush()
		return false
	}
	if token == l.m.cfg.pad {
		return true
	}
	l.partial = append(l.partial, l.m.vocab.Piece(token, false)...)
	whole := wholeRunes(l.partial)
	if whole == 0 {
		return true
	}
	text := string(l.partial[:whole])
	l.partial = append(l.partial[:0], l.partial[whole:]...)
	return l.send(text)
}

// wholeRunes is how much of b ends on a whole character: a token may stop in
// the middle of one.
func wholeRunes(b []byte) int {
	for back := 1; back <= min(utf8.UTFMax-1, len(b)); back++ {
		if c := b[len(b)-back]; utf8.RuneStart(c) {
			if !utf8.FullRune(b[len(b)-back:]) {
				return len(b) - back
			}
			break
		}
	}
	return len(b)
}

func (l *Live) flush() {
	if len(l.partial) > 0 {
		l.send(strings.ToValidUTF8(string(l.partial), "\uFFFD"))
		l.partial = nil
	}
}

func (l *Live) send(text string) bool {
	if !l.wrote {
		if text = strings.TrimLeft(text, " \n"); text == "" {
			return true
		}
		l.wrote = true
	}
	select {
	case l.text <- Segment{Text: text, Step: max(l.pos-leftPadSteps, 0)}:
		return true
	case <-l.ctx.Done():
		l.fail(l.ctx.Err())
		return false
	}
}

// TranscribeStream transcribes a whole sound file, calling each as the text
// is written.
func (m *Model) TranscribeStream(ctx context.Context, file []byte, each func(Segment)) error {
	samples, rate, channels, err := decode.Decode(bytes.NewReader(file))
	if err != nil {
		return err
	}
	return m.TranscribeSamples(ctx, resample.To(resample.Mono(samples, channels), rate, SampleRate), each)
}

// TranscribeSamples is TranscribeStream for samples already at SampleRate.
func (m *Model) TranscribeSamples(ctx context.Context, samples []float32, each func(Segment)) error {
	l, err := m.Stream(ctx)
	if err != nil {
		return err
	}
	l.Write(samples)
	l.End()
	for s := range l.Text() {
		each(s)
	}
	<-l.done
	return l.Err()
}

// Transcribe returns the whole text of a sound file.
func (m *Model) Transcribe(ctx context.Context, file []byte) (string, error) {
	var b strings.Builder
	err := m.TranscribeStream(ctx, file, func(s Segment) { b.WriteString(s.Text) })
	return strings.TrimSpace(b.String()), err
}
