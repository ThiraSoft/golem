package krea2

// A picture from a sentence, or from a picture and a sentence: the text
// encoder, the VAE's encoder for a starting picture, the sampler over the
// DiT, the VAE's decoder, in the order ComfyUI's graph runs them, phased so
// that the card holds one network's working memory at a time.

import (
	"fmt"
	"image"
	"path/filepath"
	"strings"
	"time"

	"github.com/ThiraSoft/golem/internal/promptcache"
	"github.com/ThiraSoft/golem/token/bytebpe"
	"github.com/ThiraSoft/golem/vk"
)

// Options says where the files are and what may stay on the card.
type Options struct {
	// The three checkpoints and the tokenizer; empty means ComfyUI's.
	Encoder, DiT, VAE, Tokenizer string
	// LoRAs is the directory a request's LoRA is named in; empty means
	// ComfyUI's.
	LoRAs string
	// Keep leaves the DiT's twelve gigabytes on the card between pictures,
	// which is most of the time a picture takes when it is not kept.
	Keep bool
	// MaxPixels bounds width × height and sizes the VAE; 1024 × 1024 when 0.
	MaxPixels int
}

// Precision selects the arithmetic of DiT projections independently of resolution.
type Precision = vk.K2Precision

const (
	PrecisionFP16       = vk.K2FP16
	PrecisionFP8Native  = vk.K2FP8Native
	PrecisionFP8Dynamic = vk.K2FP8Dynamic
)

// Request is one picture, with the fields the mobile front sends.
type Request struct {
	Prompt   string  `json:"prompt"`
	Negative string  `json:"negative"`
	Width    int     `json:"width"`
	Height   int     `json:"height"`
	Steps    int     `json:"steps"`
	CFG      float32 `json:"cfg"`
	Seed     uint64  `json:"seed"`
	// Lora is a file in Options.LoRAs, as the front's lora_name, and
	// LoraStrength how much of it, from 0 to 2; none when either is zero.
	Lora         string  `json:"lora,omitempty"`
	LoraStrength float32 `json:"lora_strength,omitempty"`
	// Loras are more LoRAs on top of that one, each with its strength: their
	// changes add up (Combine).
	Loras []LoRAUse `json:"loras,omitempty"`
	// Chroma, when set, is the colour the background is drawn in, #rrggbb,
	// for a picture meant to be keyed out afterwards. ChromaStrength is how
	// much of the colour's shift the noise takes, 1 by default, and
	// ChromaSpread how wide the middle it spares is.
	Chroma         string  `json:"chroma,omitempty"`
	ChromaStrength float32 `json:"chroma_strength,omitempty"`
	ChromaSpread   float32 `json:"chroma_spread,omitempty"`
	// HidePrompt leaves the prompt and the negative prompt out of the
	// picture's metadata, and is left out itself; the settings, the seed
	// and the LoRA stay.
	HidePrompt bool `json:"hide_prompt,omitempty"`
	// Image, when set with a Denoise under 1, is the picture to start from,
	// as ComfyUI's VAEEncode into KSampler: cropped to Width × Height when
	// it is that size once cut to multiples of 16, else scaled and cropped
	// as ImageScale does with "bilinear" and "center" (StartPixels), encoded, and noised to the first sigma
	// of the last Steps of int(Steps / Denoise). A Width and a Height of 0
	// are the image's own (StartSize). At a Denoise of 1, or 0, the image is
	// not read and the picture is the one the sentence alone draws.
	Image   image.Image `json:"-"`
	Denoise float64     `json:"denoise,omitempty"`
	// Ramp, a lab setting the server does not read, is the size of each
	// step as a fraction of the full one (sampleRamp); nil for the full
	// size throughout. Text to picture only, with no chroma.
	Ramp []float64 `json:"-"`
	// Speed is SpeedRamp for a Ramp of RampFor, the normal way when empty;
	// a set Ramp wins.
	Speed     string    `json:"speed,omitempty"`
	Precision Precision `json:"precision,omitempty"`
	// RampWay, a lab setting the server does not read: how a ramp goes from
	// one size to the next (RampDefault, RampRestart, RampHist, RampKeep).
	RampWay string `json:"-"`
	// Skip and SkipTo, lab settings the server does not read: steps 2 to
	// SkipTo-1 guessed from the first two (sampleSkip). CFG 1 only.
	Skip   string `json:"-"`
	SkipTo int    `json:"-"`
}

// MaxLoRAStrength is the front's bound on a LoRA's strength.
const MaxLoRAStrength = 2

// MaxLoRAs is how many LoRAs a picture may have at once.
const MaxLoRAs = 4

// LoRAUse is a LoRA by its file name and how much of it.
type LoRAUse struct {
	Name     string  `json:"name"`
	Strength float32 `json:"strength"`
}

// LoRAs is every LoRA the request asks for with a strength that is not
// zero: Lora first, then Loras.
func (r Request) LoRAs() []LoRAUse {
	var out []LoRAUse
	if r.Lora != "" && r.LoraStrength != 0 {
		out = append(out, LoRAUse{r.Lora, r.LoraStrength})
	}
	for _, u := range r.Loras {
		if u.Name != "" && u.Strength != 0 {
			out = append(out, u)
		}
	}
	return out
}

// Timings is where a picture's time went.
type Timings struct {
	Encode, Load, Sample, Decode, Total time.Duration
}

// Pipeline holds the device, the tokenizer, the text encoder in system
// memory, the VAE, and the DiT while it is kept.
type Pipeline struct {
	positive, negative promptcache.Entry
	o                  Options
	d                  *vk.Device
	vocab              *bytebpe.Vocab
	enc                *Encoder
	dit                *DiT
	vae                *VAE
	loras              map[string]*LoRA // the last ones asked for, by file name
	combo              *LoRA            // the last several combined
	comboKey           string

	// chroma is the latent shift of each colour asked for so far: finding
	// one costs seventeen little decodes, and a picture after the first in
	// the same colour should not pay them again.
	chroma map[Colour][16]float32
}

// Open readies a pipeline. The DiT is read at the first picture.
func Open(o Options) (*Pipeline, error) {
	if o.Encoder == "" {
		o.Encoder = EncoderPath()
	}
	if o.DiT == "" {
		o.DiT = DiTPath()
	}
	if o.VAE == "" {
		o.VAE = VAEPath()
	}
	if o.Tokenizer == "" {
		o.Tokenizer = TokenizerDir()
	}
	if o.LoRAs == "" {
		o.LoRAs = LoRADir()
	}
	if o.MaxPixels == 0 {
		o.MaxPixels = 1024 * 1024
	}
	p := &Pipeline{o: o}
	fail := func(err error) (*Pipeline, error) {
		p.Close()
		return nil, err
	}
	var err error
	if p.vocab, err = bytebpe.LoadFiles(o.Tokenizer); err != nil {
		return fail(fmt.Errorf("krea2: tokenizer: %w", err))
	}
	if p.d, err = vk.Open(); err != nil {
		return fail(err)
	}
	if p.enc, err = OpenEncoder(p.d, o.Encoder, true); err != nil {
		return fail(err)
	}
	p.enc.Trim()
	if p.vae, err = OpenVAE(p.d, o.VAE, o.MaxPixels/64); err != nil {
		return fail(err)
	}
	p.vae.Trim()
	return p, nil
}

// MaxPixels is the largest width × height the pipeline draws.
func (p *Pipeline) MaxPixels() int { return p.o.MaxPixels }

// Check refuses what Generate would, before anything is drawn.
func (p *Pipeline) Check(r Request) error {
	if err := r.Precision.Validate(); err != nil {
		return err
	}
	if r.Precision != "" && r.Precision != PrecisionFP16 && (p.d == nil || !p.d.Float8()) {
		return fmt.Errorf("krea2: precision %s requires FP8 cooperative matrices", r.Precision)
	}
	switch {
	case r.Width < 64 || r.Height < 64 || r.Width%16 != 0 || r.Height%16 != 0:
		return fmt.Errorf("krea2: %d × %d: width and height are multiples of 16, from 64", r.Width, r.Height)
	case r.Width*r.Height > p.o.MaxPixels:
		return fmt.Errorf("krea2: %d × %d is past the %d pixels this pipeline was opened for", r.Width, r.Height, p.o.MaxPixels)
	case r.Steps < 1 || r.Steps > 100:
		return fmt.Errorf("krea2: %d steps", r.Steps)
	case r.CFG <= 0:
		return fmt.Errorf("krea2: a CFG of %g", r.CFG)
	case r.LoraStrength < 0 || r.LoraStrength > MaxLoRAStrength:
		return fmt.Errorf("krea2: a LoRA strength of %g, from 0 to %d", r.LoraStrength, MaxLoRAStrength)
	case r.Lora != "" && (r.Lora != filepath.Base(r.Lora) || strings.HasPrefix(r.Lora, ".")):
		return fmt.Errorf("krea2: LoRA %q is not a file name", r.Lora)
	case len(r.LoRAs()) > MaxLoRAs:
		return fmt.Errorf("krea2: %d LoRAs, at most %d", len(r.LoRAs()), MaxLoRAs)
	case r.ChromaStrength < 0 || r.ChromaStrength > MaxChromaStrength:
		return fmt.Errorf("krea2: a chroma strength of %g, from 0 to %d", r.ChromaStrength, MaxChromaStrength)
	case r.ChromaSpread < 0 || r.ChromaSpread > 1:
		return fmt.Errorf("krea2: a chroma spread of %g, from 0 to 1", r.ChromaSpread)
	case r.Speed != SpeedNormal && r.Speed != SpeedRamp:
		return fmt.Errorf("krea2: speed %q: normal or ramp", r.Speed)
	case !(r.Denoise >= 0 && r.Denoise <= 1):
		return fmt.Errorf("krea2: a denoise of %g, from 0 to 1", r.Denoise)
	case Partial(r.Denoise) && r.Image == nil:
		return fmt.Errorf("krea2: a denoise of %g wants a picture to start from", r.Denoise)
	case Partial(r.Denoise) && float64(r.Steps)/r.Denoise > flowTimesteps:
		return fmt.Errorf("krea2: %d steps at a denoise of %g", r.Steps, r.Denoise)
	}
	for _, u := range r.Loras {
		if u.Strength < 0 || u.Strength > MaxLoRAStrength {
			return fmt.Errorf("krea2: a LoRA strength of %g, from 0 to %d", u.Strength, MaxLoRAStrength)
		}
		if u.Name != filepath.Base(u.Name) || strings.HasPrefix(u.Name, ".") {
			return fmt.Errorf("krea2: LoRA %q is not a file name", u.Name)
		}
	}
	if r.Chroma != "" {
		if _, err := ParseColour(r.Chroma); err != nil {
			return err
		}
	}
	return nil
}

// MaxChromaStrength is as far as the noise may be moved towards a colour:
// past it the picture is the colour and nothing else.
const MaxChromaStrength = 4

// chromaFor is the latent shift of the request's colour, found once per
// colour. It is asked for while the DiT is off the card, since it decodes.
func (p *Pipeline) chromaFor(r Request) (*[16]float32, error) {
	if r.Chroma == "" {
		return nil, nil
	}
	col, err := ParseColour(r.Chroma)
	if err != nil {
		return nil, err
	}
	if d, ok := p.chroma[col]; ok {
		return &d, nil
	}
	d, err := p.vae.ChromaLatent(col)
	p.vae.Trim()
	if err != nil {
		return nil, err
	}
	if p.chroma == nil {
		p.chroma = map[Colour][16]float32{}
	}
	p.chroma[col] = d
	return &d, nil
}

// loraFor is the change the request's LoRAs make and the strength to put it
// on at: the one LoRA and its strength, or several combined with theirs
// folded in, at 1; nil for none. The LoRAs read last stay in memory.
func (p *Pipeline) loraFor(r Request) (*LoRA, float32, error) {
	uses := r.LoRAs()
	if len(uses) == 0 {
		return nil, 0, nil
	}
	key := ""
	for _, u := range uses {
		key += fmt.Sprintf("%s:%g;", u.Name, u.Strength)
	}
	if len(uses) > 1 && p.combo != nil && p.comboKey == key {
		return p.combo, 1, nil
	}
	if p.loras == nil {
		p.loras = map[string]*LoRA{}
	}
	var need []string
	for _, u := range uses {
		if p.loras[u.Name] == nil {
			need = append(need, u.Name)
		}
	}
	if len(need) > 0 && p.dit != nil {
		// The change on the card goes before more are read: it is in
		// memory only for the card's sake.
		if err := p.dit.SetLoRA(nil, 0); err != nil {
			return nil, 0, err
		}
	}
	// Only the LoRAs this picture wants stay.
	for name := range p.loras {
		keep := false
		for _, u := range uses {
			keep = keep || u.Name == name
		}
		if !keep {
			delete(p.loras, name)
		}
	}
	for _, name := range need {
		l, err := OpenLoRA(filepath.Join(p.o.LoRAs, name))
		if err != nil {
			return nil, 0, err
		}
		p.loras[name] = l
	}
	if len(uses) == 1 {
		p.combo, p.comboKey = nil, ""
		return p.loras[uses[0].Name], uses[0].Strength, nil
	}
	ls := make([]*LoRA, len(uses))
	ss := make([]float32, len(uses))
	for i, u := range uses {
		ls[i], ss[i] = p.loras[u.Name], u.Strength
	}
	c, err := Combine(ls, ss)
	if err != nil {
		return nil, 0, err
	}
	p.combo, p.comboKey = c, key
	return c, 1, nil
}

// Generate draws one picture. progress, if set, hears about each step.
func (p *Pipeline) Generate(r Request, progress Progress) (*image.NRGBA, Timings, error) {
	var tm Timings
	start := time.Now()
	if r.Image != nil && r.Width == 0 && r.Height == 0 {
		r.Width, r.Height = StartSize(r.Image, p.o.MaxPixels)
	}
	if err := p.Check(r); err != nil {
		return nil, tm, err
	}
	cfg := r.CFG != 1

	// The text, then the encoder's working memory back.
	encode := func(slot *promptcache.Entry, text string) ([]float32, int, error) {
		return slot.Get(text, func() ([]float32, int, error) { return p.enc.Encode(Tokenize(p.vocab, text)) })
	}
	pos, posLen, err := encode(&p.positive, r.Prompt)
	var neg []float32
	var negLen int
	if err == nil && cfg {
		neg, negLen, err = encode(&p.negative, r.Negative)
	}
	p.enc.Trim()
	if err != nil {
		return nil, tm, err
	}
	tm.Encode = time.Since(start)

	// The colour's shift and the starting picture's latent are found
	// before the DiT takes the card.
	chroma, err := p.chromaFor(r)
	if err != nil {
		return nil, tm, err
	}
	h, w := r.Height/8, r.Width/8
	var start0 []float32
	// A schedule whose tail still starts at 1 weighs the picture by
	// nothing: it is not encoded.
	if Partial(r.Denoise) && SigmasDenoise(r.Steps, r.Denoise)[0] < 1 {
		t := time.Now()
		start0, err = p.vae.Encode(StartPixels(r.Image, r.Width, r.Height), h, w)
		p.vae.Trim()
		if err != nil {
			return nil, tm, err
		}
		LatentIn(start0)
		tm.Encode += time.Since(t)
	}

	t := time.Now()
	lora, strength, err := p.loraFor(r)
	if err != nil {
		return nil, tm, err
	}
	if p.dit == nil {
		if p.dit, err = OpenDiT(p.d, p.o.DiT); err != nil {
			return nil, tm, err
		}
	}
	// Trim clears recorded steps after every retained request. Select the
	// kernels before recording the next one, including a return to FP16.
	text, patches := max(posLen, negLen), (h/ditPatch)*(w/ditPatch)
	if err := p.dit.k.SetArenaSize(p.dit.layout(text, patches)); err != nil {
		p.dit.Close()
		p.dit = nil
		return nil, tm, err
	}
	p.dit.k.ReserveAttention(text+patches, ditKVHeads)
	// A refused precision leaves the weights as they were: no reason to
	// read twelve gigabytes again.
	if err := p.dit.k.SetPrecision(r.Precision); err != nil {
		return nil, tm, err
	}
	if err := p.dit.SetLoRA(lora, strength); err != nil {
		return nil, tm, err
	}
	tm.Load = time.Since(t)
	t = time.Now()
	if r.Ramp == nil {
		r.Ramp, _ = RampFor(r.Speed, r.Steps)
	}
	var latent []float32
	if r.Skip != SkipNone && start0 == nil && chroma == nil && !cfg {
		latent, err = p.sampleSkip(pos, posLen, r, h, w, r.SkipTo, progress)
	} else if r.Ramp != nil && start0 == nil && chroma == nil {
		latent, err = p.sampleRamp(pos, posLen, neg, negLen, cfg, r, h, w, progress)
	} else {
		latent, err = p.sample(pos, posLen, neg, negLen, cfg, r, h, w, chroma, start0, progress)
	}
	if p.o.Keep {
		p.dit.Trim()
	} else {
		p.dit.Close()
		p.dit = nil
	}
	if err != nil {
		return nil, tm, err
	}
	tm.Sample = time.Since(t)

	t = time.Now()
	LatentOut(latent)
	rgb, err := p.vae.Decode(latent, h, w)
	p.vae.Trim()
	if err != nil {
		return nil, tm, err
	}
	tm.Decode = time.Since(t)
	tm.Total = time.Since(start)
	return Image(rgb, r.Width, r.Height), tm, nil
}

// sample is KSampler's er_sde over the simple schedule, with ComfyUI's CFG
// when it is not 1: the negative's denoised plus CFG times the difference.
// start, when set, is the starting picture's latent (process_latent_in
// applied), which the noise is mixed with at the first sigma.
func (p *Pipeline) sample(pos []float32, posLen int, neg []float32, negLen int, cfg bool, r Request, h, w int, chroma *[16]float32, start []float32, progress Progress) ([]float32, error) {
	if err := p.dit.SetText(0, pos, posLen); err != nil {
		return nil, err
	}
	if cfg {
		if err := p.dit.SetText(1, neg, negLen); err != nil {
			return nil, err
		}
	}
	denoise := func(slot int, x []float32, sigma float32) ([]float32, error) {
		v, err := p.dit.Step(slot, x, h, w, sigma)
		if err != nil {
			return nil, err
		}
		for i := range v {
			v[i] = x[i] - sigma*v[i]
		}
		return v, nil
	}
	d := func(step int, x []float32, sigma float32) ([]float32, error) {
		c, err := denoise(0, x, sigma)
		if err != nil || !cfg {
			return c, err
		}
		u, err := denoise(1, x, sigma)
		if err != nil {
			return nil, err
		}
		for i := range c {
			c[i] = u[i] + (c[i]-u[i])*r.CFG
		}
		return c, nil
	}
	// The starting latent is torch's CPU noise at the first sigma. From
	// text that sigma is 1 and the empty latent it is mixed with is weighed
	// by nothing; from a picture it is the schedule's tail's first.
	x := TorchCPURandn(r.Seed, 16*h*w)
	if chroma != nil {
		strength := r.ChromaStrength
		if strength == 0 {
			strength = 1
		}
		ChromaNoise(x, h, w, *chroma, strength, r.ChromaSpread)
	}
	sigmas := SigmasDenoise(r.Steps, r.Denoise)
	if start != nil {
		NoiseScaling(x, start, sigmas[0])
	}
	return SampleERSDE(d, x, sigmas, NewCUDARandn(r.Seed), progress)
}

// Close frees everything.
func (p *Pipeline) Close() {
	if p.dit != nil {
		p.dit.Close()
		p.dit = nil
	}
	if p.vae != nil {
		p.vae.Close()
		p.vae = nil
	}
	if p.enc != nil {
		p.enc.Close()
		p.enc = nil
	}
	if p.d != nil {
		p.d.Close()
		p.d = nil
	}
}
