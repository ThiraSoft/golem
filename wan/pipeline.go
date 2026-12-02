package wan

// Image to video the way ComfyUI's Wan 2.2 template makes it: the start
// image and the prompt to 1 + 4k frames, the high-noise expert for the
// first half of the steps and the low-noise one for the rest, euler over
// the simple schedule at a shift of 5, and by default lightx2v's LoRAs at
// four steps without guidance.
//
// One network on the card at a time: the text encoder (its weights in
// system memory), the VAE's encoder, the high expert, the low expert, the
// VAE's decoder. Each expert is 14 GB and loads at its turn; the card
// holds as many of its blocks as fit and reads the rest across the bus.

import (
	"fmt"
	"image"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"strings"
	"time"

	"github.com/ThiraSoft/golem/krea2"
	"github.com/ThiraSoft/golem/tensors"
	"github.com/ThiraSoft/golem/vk"
)

// The template's defaults.
const (
	DefaultWidth    = 640
	DefaultHeight   = 640
	DefaultFrames   = 81
	DefaultSteps    = 4
	DefaultCFG      = 1.0
	DefaultFPS      = 16
	QualitySteps    = 20 // without the LoRAs
	QualityCFG      = 3.5
	DefaultNegative = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，" +
		"JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，" +
		"手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)

// Request is one video.
type Request struct {
	Image    image.Image
	Prompt   string
	Negative string // "" for the template's
	Width    int    // 0 for the defaults; multiples of 16
	Height   int
	Frames   int // 1 + 4k
	Steps    int
	CFG      float32
	Seed     uint64
	// Switch is the step the low-noise expert takes over at; 0 for half.
	Switch int
	// NoLoRA leaves the four-step LoRAs off, for the twenty-step template.
	NoLoRA bool
	// Context, when set, is the frames the video starts from instead of
	// Image: the last frames of a video it goes on from, 1 + 4k of them
	// (more are cut to that). The model sees them as known and goes on
	// moving the way they move; the answer begins with them, remade.
	Context []image.Image
	// HoldColour pulls every frame's brightness, contrast and colour that
	// part of the way, from 0 to 1, towards those of Reference (colour.go),
	// against the drift a clip has and a clip going on from another adds
	// to. 0 leaves the frames as the model makes them.
	HoldColour float32
	// Reference is the frame the colour is held to: the first of the video
	// a clip goes on from. When nil, the start image, or the first frame of
	// Context.
	Reference image.Image
	// LoRAs are more LoRAs of Wan, files in Options.LoRAs, on top of
	// lightx2v's: a file named for the high-noise expert goes on that one
	// and its low-noise twin on the other; a file named for neither goes on
	// both.
	LoRAs []LoRAUse

	start []float32 // in tests, the start frame already sized
}

// LoRAUse is a LoRA and how much of it: High and Low name its files for
// each expert (either may be empty); Name, when they are not given, is one
// file whose twin is found by its name (twinFor).
type LoRAUse struct {
	Name     string  `json:"name,omitempty"`
	High     string  `json:"high,omitempty"`
	Low      string  `json:"low,omitempty"`
	Strength float32 `json:"strength"`
}

// MaxLoRAs is how many LoRAs a video may have besides lightx2v's.
const MaxLoRAs = 4

// Timings is where a video's time went.
type Timings struct {
	Text, VAEEncode, Load, Sample, Decode, Total time.Duration
	Steps                                        []time.Duration
}

// Progress is told what is happening: a stage, and a step of steps.
type Progress func(stage string, step, steps int)

// Pipeline holds the card and what stays loaded between videos.
type Pipeline struct {
	o     Options
	d     *vk.Device
	tok   *Tokenizer
	vae   *VAE
	vaeHW [2]int
	conds map[string][]float32
	order []string
	// probe, in tests, sees the latents along the way.
	probe func(name string, x []float32)
}

// Open opens the card and the tokenizer; the networks load as a video
// wants them.
func Open(o Options) (*Pipeline, error) {
	for _, f := range []string{o.High, o.Low, o.Encoder, o.VAE} {
		if _, err := os.Stat(f); err != nil {
			return nil, fmt.Errorf("wan: %w", err)
		}
	}
	d, err := vk.Open()
	if err != nil {
		return nil, err
	}
	tok, err := OpenTokenizer(o.Encoder)
	if err != nil {
		d.Close()
		return nil, err
	}
	return &Pipeline{o: o, d: d, tok: tok, conds: map[string][]float32{}}, nil
}

// Resolve fills in a request's defaults and checks it.
func (p *Pipeline) Resolve(r *Request) error {
	if r.Width == 0 {
		r.Width = DefaultWidth
	}
	if r.Height == 0 {
		r.Height = DefaultHeight
	}
	if r.Frames == 0 {
		r.Frames = DefaultFrames
	}
	lora := !r.NoLoRA && p.o.LoRAHigh != "" && p.o.LoRALow != ""
	if r.Steps == 0 {
		r.Steps = DefaultSteps
		if !lora {
			r.Steps = QualitySteps
		}
	}
	if r.CFG == 0 {
		r.CFG = DefaultCFG
		if !lora {
			r.CFG = QualityCFG
		}
	}
	if r.Switch == 0 {
		r.Switch = r.Steps / 2
	}
	if r.Negative == "" {
		r.Negative = DefaultNegative
	}
	switch {
	case r.Image == nil && len(r.Context) == 0:
		return fmt.Errorf("wan: no start image")
	case len(r.Context) >= r.Frames:
		return fmt.Errorf("wan: %d frames to go on from for a video of %d", len(r.Context), r.Frames)
	case r.HoldColour < 0 || r.HoldColour > 1:
		return fmt.Errorf("wan: colour held at %g, from 0 to 1", r.HoldColour)
	case len(r.LoRAs) > MaxLoRAs:
		return fmt.Errorf("wan: %d LoRAs, at most %d", len(r.LoRAs), MaxLoRAs)
	case r.Width%16 != 0 || r.Height%16 != 0 || r.Width < 16 || r.Height < 16:
		return fmt.Errorf("wan: %d × %d, want multiples of 16", r.Width, r.Height)
	case r.Width*r.Height > 1280*720:
		return fmt.Errorf("wan: %d × %d is past 1280 × 720", r.Width, r.Height)
	case r.Frames < 1 || (r.Frames-1)%4 != 0 || r.Frames > 161:
		return fmt.Errorf("wan: %d frames, want 1 + 4k up to 161", r.Frames)
	case r.Steps < 1 || r.Steps > 100 || r.Switch < 0 || r.Switch > r.Steps:
		return fmt.Errorf("wan: %d steps switching at %d", r.Steps, r.Switch)
	}
	if len(r.Context) > 0 {
		r.Context = r.Context[:1+(len(r.Context)-1)/4*4]
	}
	rank := 0
	for e := 0; e < 2; e++ {
		files, err := p.loraFiles(*r, e)
		if err != nil {
			return err
		}
		n := 0
		for _, f := range files {
			k, err := loraRankOf(f.path)
			if err != nil {
				return err
			}
			n += k
		}
		rank = max(rank, n)
	}
	tokens := (1 + (r.Frames-1)/4) * (r.Height / 16) * (r.Width / 16)
	if limit := MaxTokens(max(rank, 32)); tokens > limit {
		most := 1 + 4*(limit/((r.Height/16)*(r.Width/16))-1)
		return fmt.Errorf("wan: %d frames of %d × %d is past what the card holds: at most %d at that size", r.Frames, r.Width, r.Height, most)
	}
	return nil
}

// loraFile is one LoRA put on an expert.
type loraFile struct {
	path     string
	strength float32
}

// loraFiles is the LoRAs expert e (0 high, 1 low) wears for r: lightx2v's,
// then the request's, each named for the expert or for both.
func (p *Pipeline) loraFiles(r Request, e int) ([]loraFile, error) {
	var out []loraFile
	if !r.NoLoRA {
		light := []string{p.o.LoRAHigh, p.o.LoRALow}[e]
		if light != "" {
			out = append(out, loraFile{light, 1})
		}
	}
	for _, u := range r.LoRAs {
		if u.Strength == 0 {
			continue
		}
		if u.Strength < 0 || u.Strength > 2 {
			return nil, fmt.Errorf("wan: LoRA %s at %g, from 0 to 2", u.Name, u.Strength)
		}
		var name string
		if u.High != "" || u.Low != "" {
			name = []string{u.High, u.Low}[e]
		} else {
			name = twinFor(p.o.LoRAs, u.Name, e)
		}
		if name != "" && (name != filepath.Base(name) || strings.HasPrefix(name, ".")) {
			return nil, fmt.Errorf("wan: LoRA %q is not a file name", name)
		}
		if name == "" {
			continue
		}
		out = append(out, loraFile{filepath.Join(p.o.LoRAs, name), u.Strength})
	}
	return out, nil
}

// twinFor is the file of a LoRA's pair for expert e: Wan 2.2's LoRAs come as
// a high-noise file and a low-noise one, named alike. A name with neither in
// it is the same file for both; a name for one expert whose twin is not
// there goes on that expert alone.
func twinFor(dir, name string, e int) string {
	lower := strings.ToLower(name)
	hi, lo := strings.Contains(lower, "high"), strings.Contains(lower, "low")
	if hi == lo {
		return name
	}
	mine := (hi && e == 0) || (lo && e == 1)
	if mine {
		return name
	}
	from, to := "high", "low"
	if lo {
		from, to = "low", "high"
	}
	for _, c := range [][2]string{{from, to}, {strings.ToUpper(from), strings.ToUpper(to)},
		{strings.ToUpper(from[:1]) + from[1:], strings.ToUpper(to[:1]) + to[1:]}} {
		if i := strings.LastIndex(name, c[0]); i >= 0 {
			twin := name[:i] + c[1] + name[i+len(c[0]):]
			if _, err := os.Stat(filepath.Join(dir, twin)); err == nil {
				return twin
			}
		}
	}
	return ""
}

// loraRankOf is the rank of a LoRA file, from its header.
func loraRankOf(path string) (int, error) {
	m, err := tensors.Open(path)
	if err != nil {
		return 0, fmt.Errorf("wan: LoRA %s: %w", path, err)
	}
	defer m.Close()
	r := 0
	for _, n := range m.Names() {
		if strings.HasSuffix(n, ".lora_down.weight") || strings.HasSuffix(n, ".lora_A.weight") {
			t, _ := m.Get(n)
			if len(t.Shape) == 2 {
				r = max(r, t.Shape[0])
			}
		}
	}
	return r, nil
}

// encode is the prompt's conditioning, from a cache of the last few.
func (p *Pipeline) encode(prompts ...string) ([][]float32, error) {
	out := make([][]float32, len(prompts))
	var missing []int
	for i, s := range prompts {
		if c, ok := p.conds[s]; ok {
			out[i] = c
		} else {
			missing = append(missing, i)
		}
	}
	if len(missing) == 0 {
		return out, nil
	}
	e, err := OpenEncoder(p.d, p.o.Encoder)
	if err != nil {
		return nil, err
	}
	defer e.Close()
	for _, i := range missing {
		c, err := e.Encode(p.tok.Encode(prompts[i]))
		if err != nil {
			return nil, err
		}
		out[i] = c
		p.conds[prompts[i]] = c
		p.order = append(p.order, prompts[i])
		if len(p.order) > 8 {
			delete(p.conds, p.order[0])
			p.order = p.order[1:]
		}
	}
	return out, nil
}

func (p *Pipeline) openVAE(h, w int) (*VAE, error) {
	if p.vae != nil && p.vaeHW == [2]int{h, w} {
		return p.vae, nil
	}
	if p.vae != nil {
		p.vae.Close()
		p.vae = nil
	}
	v, err := OpenVAE(p.d, p.o.VAE, h, w)
	if err != nil {
		return nil, err
	}
	p.vae, p.vaeHW = v, [2]int{h, w}
	return v, nil
}

// Generate makes the video and hands each frame to emit as the decoder
// makes it.
func (p *Pipeline) Generate(r Request, emit func(i int, frame *image.NRGBA) error, progress Progress) (Timings, error) {
	var tm Timings
	start := time.Now()
	if progress == nil {
		progress = func(string, int, int) {}
	}
	if err := p.Resolve(&r); err != nil {
		return tm, err
	}
	cfg := r.CFG != 1
	// The LoRAs read while the prompt and the start image are encoded.
	type loraRead struct {
		l   *LoRA
		err error
	}
	var loras [2]chan loraRead
	for e := 0; e < 2; e++ {
		files, err := p.loraFiles(r, e)
		if err != nil {
			return tm, err
		}
		if len(files) == 0 {
			continue
		}
		loras[e] = make(chan loraRead, 1)
		go func(c chan loraRead, files []loraFile) {
			ls := make([]*LoRA, len(files))
			ss := make([]float32, len(files))
			for i, f := range files {
				l, err := OpenLoRA(f.path)
				if err != nil {
					c <- loraRead{nil, err}
					return
				}
				ls[i], ss[i] = l, f.strength
			}
			if len(ls) == 1 && ss[0] == 1 {
				c <- loraRead{ls[0], nil}
				return
			}
			l, err := Combine(ls, ss)
			c <- loraRead{l, err}
		}(loras[e], files)
	}
	defer func() { // a video that fails early leaves none behind
		for _, c := range loras {
			if c != nil {
				go func() { <-c }()
			}
		}
	}()
	progress("text", 0, 1)
	t0 := time.Now()
	prompts := []string{r.Prompt}
	if cfg {
		prompts = append(prompts, r.Negative)
	}
	conds, err := p.encode(prompts...)
	if err != nil {
		return tm, err
	}
	tm.Text = time.Since(t0)

	// The conditioning video: the start frame, then grey.
	progress("vae encode", 0, 1)
	t0 = time.Now()
	v, err := p.openVAE(r.Height, r.Width)
	if err != nil {
		return tm, err
	}
	// The frames it starts from: the start image, or the context's.
	var known [][]float32
	switch {
	case r.start != nil:
		known = [][]float32{r.start}
	case len(r.Context) > 0:
		for _, c := range r.Context {
			known = append(known, StartFrame(c, r.Width, r.Height))
		}
	default:
		known = [][]float32{StartFrame(r.Image, r.Width, r.Height)}
	}
	grey := make([]float32, len(known[0]))
	for i := range grey {
		grey[i] = 0.5
	}
	frames := make([][]float32, r.Frames)
	copy(frames, known)
	for i := len(known); i < r.Frames; i++ {
		frames[i] = grey
	}
	img, err := v.Encode(frames, r.Height, r.Width)
	if err != nil {
		return tm, err
	}
	v.Trim()
	latentIn(img)
	tm.VAEEncode = time.Since(t0)

	T, h, w := 1+(r.Frames-1)/4, r.Height/8, r.Width/8
	plane := T * h * w
	cond := make([]float32, ditIn*plane)
	// The mask: the latent frames the known frames fill are known
	// (WanImageToVideo's ((frames - 1) // 4) + 1 of them).
	knownT := (len(known)-1)/4 + 1
	for c := 0; c < 4; c++ {
		for i := 0; i < knownT*h*w; i++ {
			cond[(16+c)*plane+i] = 1
		}
	}
	copy(cond[20*plane:], img)
	x := krea2.TorchCPURandn(r.Seed, 16*plane)
	sig := Sigmas(r.Steps, Shift)
	// noise_scaling: sigma·noise + (1 - sigma)·latent, the latent being
	// process_latent_in of the empty one's zeros.
	for c := 0; c < 16; c++ {
		empty := -latentMean[c] / latentStd[c]
		for i := c * plane; i < (c+1)*plane; i++ {
			x[i] = sig[0]*x[i] + (1-sig[0])*empty
		}
	}
	if p.probe != nil {
		p.probe("cond", cond)
	}

	t0 = time.Now()
	for _, expert := range []int{0, 1} {
		first, last := 0, r.Switch
		path := p.o.High
		if expert == 1 {
			first, last = r.Switch, r.Steps
			path = p.o.Low
		}
		if first == last {
			continue
		}
		progress("load", expert, 2)
		tl := time.Now()
		rank := LightRank
		if c := loras[expert]; c != nil {
			// The combined LoRA's rank sizes the expert's room for it.
			got := <-c
			if got.err != nil {
				return tm, got.err
			}
			rank = max(rank, got.l.Rank())
			ready := make(chan loraRead, 1)
			ready <- got
			loras[expert] = ready
		}
		m, err := OpenDiTLoRA(p.d, path, plane/4, ditReserve, rank)
		if err != nil {
			return tm, err
		}
		if c := loras[expert]; c != nil {
			got := <-c
			loras[expert] = nil
			err := got.err
			if err == nil {
				err = m.SetLoRA(got.l, 1)
			}
			// The LoRA is on the card: its 1.2 GB of floats go back to the
			// system, which the streamed blocks' pinned copies want.
			got.l = nil
			runtime.GC()
			debug.FreeOSMemory()
			if err != nil {
				m.Close()
				return tm, err
			}
		}
		tm.Load += time.Since(tl)
		if os.Getenv("GOLEM_WAN_DEBUG") != "" {
			c, h, cb, hb := m.Placement()
			fmt.Fprintf(os.Stderr, "expert %d: %d blocks on the card (%d MB), %d streamed (%d MB), card free %d MB\n",
				expert, c, cb>>20, h, hb>>20, p.d.DeviceLocalFree()>>20)
		}
		for s := first; s < last; s++ {
			progress("sample", s, r.Steps)
			ts := time.Now()
			copy(cond, x)
			if err := m.SetText(conds[0]); err != nil {
				m.Close()
				return tm, err
			}
			vel, err := m.Call(cond, T, h, w, sig[s]*1000)
			if err != nil {
				m.Close()
				return tm, err
			}
			if cfg {
				if err := m.SetText(conds[1]); err != nil {
					m.Close()
					return tm, err
				}
				un, err := m.Call(cond, T, h, w, sig[s]*1000)
				if err != nil {
					m.Close()
					return tm, err
				}
				for i := range vel {
					vel[i] = un[i] + r.CFG*(vel[i]-un[i])
				}
			}
			if p.probe != nil {
				p.probe(fmt.Sprintf("v%d", s), vel)
			}
			euler(x, vel, sig[s], sig[s+1])
			tm.Steps = append(tm.Steps, time.Since(ts))
		}
		m.Close()
		if p.probe != nil {
			out := append([]float32(nil), x...)
			latentOut(out)
			p.probe([]string{"high", "low"}[expert], out)
		}
	}
	tm.Sample = time.Since(t0) - tm.Load

	progress("decode", 0, r.Frames)
	t0 = time.Now()
	latentOut(x)
	// Going on from frames, the answer begins with them remade, and the VAE
	// and the model leave those a little off in colour (a few levels of red
	// on the clip this was found on): what turns them back into the frames
	// they were, a gain and an offset a channel, is put on the whole video,
	// which would otherwise flash where it joins the one before.
	//
	// That is not all of it: right after the known frames the model's colour
	// jumps, a step of up to ten levels in one frame on the clip it was
	// found on, and then goes its own way. The step, from the last known
	// frame to the first new one, is taken off the new frames and let go
	// over a second (stepFade frames), so that the video drifts into the
	// colour the model chose instead of jumping there.
	var ref levels
	if r.HoldColour > 0 {
		if r.Reference != nil {
			ref = measure(StartFrame(r.Reference, r.Width, r.Height))
		} else {
			ref = measure(known[0])
		}
	}
	var held [][]float32
	var gain, off, step [3]float32
	gain = [3]float32{1, 1, 1}
	out := func(i int, rgb []float32) error {
		for j := range rgb {
			c := j % 3
			rgb[j] = rgb[j]*gain[c] + off[c]
		}
		if k := len(known); r.Context != nil && i >= k {
			if i == k {
				got, want := meanRGB(rgb), meanRGB(known[k-1])
				for c := range step {
					step[c] = want[c] - got[c]
				}
			}
			f := float32(math.Exp(-float64(i-k) / stepFade))
			for j := range rgb {
				rgb[j] += step[j%3] * f
			}
		}
		for j := range rgb {
			rgb[j] = min(max(rgb[j], 0), 1)
		}
		// Going on from frames that were held already, the hold starts at
		// nothing where the clips join and comes up to its strength over a
		// second: at full strength from the join it would pull the new
		// frames a second time towards the reference, away from the held
		// ones before them, which is a jump of its own.
		hold := r.HoldColour
		if r.Context != nil {
			if i < len(known) {
				hold = 0
			} else {
				hold *= float32(1 - math.Exp(-float64(i-len(known)+1)/stepFade))
			}
		}
		var before [3]float32
		if debugJoin && r.Context != nil && i >= len(known)-1 && i <= len(known)+1 {
			before = meanRGB(rgb)
		}
		holdColour(rgb, ref, hold)
		if debugJoin && r.Context != nil && i >= len(known)-1 && i <= len(known)+1 {
			fmt.Fprintf(os.Stderr, "frame %d: before hold %v, after %v, last known %v, step %v, hold %.3f\n", i, before, meanRGB(rgb), meanRGB(known[len(known)-1]), step, hold)
		}
		return emit(i, Frame(rgb, r.Width, r.Height))
	}
	err = v.Decode(x, T, h, w, func(i int, rgb []float32) error {
		progress("decode", i+1, r.Frames)
		if r.Context == nil || len(known) < 2 {
			return out(i, rgb)
		}
		if i < len(known) {
			held = append(held, rgb)
			if i < len(known)-1 {
				return nil
			}
			gain, off = matchColour(held, known)
			for j, f := range held {
				if err := out(j, f); err != nil {
					return err
				}
			}
			return nil
		}
		return out(i, rgb)
	})
	v.Trim()
	tm.Decode = time.Since(t0)
	tm.Total = time.Since(start)
	return tm, err
}

// euler is one step of ComfyUI's euler for a flow model: the denoised
// latent is x - sigma·v, the derivative (x - denoised) / sigma, and x moves
// along it to the next sigma.
func euler(x, v []float32, sigma, next float32) {
	for i := range x {
		den := x[i] - v[i]*sigma
		d := (x[i] - den) / sigma
		x[i] += d * (next - sigma)
	}
}

// Close frees the card.
func (p *Pipeline) Close() {
	if p.vae != nil {
		p.vae.Close()
		p.vae = nil
	}
	if p.d != nil {
		p.d.Close()
		p.d = nil
	}
}

// ditReserve is what an expert leaves free on the card beside its blocks and
// its arena. With half a gigabyte the arena, asked for last, landed partly in
// system memory in the pipeline (where the VAE's weights are on the card
// too), and a step at 832 × 480 took 29 s where it takes 18.
const ditReserve = 1 << 30

// matchColour is the gain and offset a channel that take the frames got to
// the frames want, matching their means and their spreads over all of them.
func matchColour(got, want [][]float32) (gain, off [3]float32) {
	var sg, sw, qg, qw [3]float64
	n := 0
	for k := range got {
		for j := range got[k] {
			c := j % 3
			g, w := float64(got[k][j]), float64(want[k][j])
			sg[c] += g
			sw[c] += w
			qg[c] += g * g
			qw[c] += w * w
		}
		n += len(got[k]) / 3
	}
	for c := 0; c < 3; c++ {
		mg, mw := sg[c]/float64(n), sw[c]/float64(n)
		dg := math.Sqrt(max(qg[c]/float64(n)-mg*mg, 1e-12))
		dw := math.Sqrt(max(qw[c]/float64(n)-mw*mw, 1e-12))
		g := dw / dg
		// A spread is a weaker measure than a mean: keep the gain near one.
		g = min(max(g, 0.8), 1.25)
		gain[c] = float32(g)
		off[c] = float32(mw - g*mg)
	}
	return gain, off
}

var debugJoin = os.Getenv("GOLEM_WAN_DEBUG") != ""

// stepFade is how many frames the colour step at a join takes to fade: a
// second at the model's 16 a second.
const stepFade = 16

func meanRGB(rgb []float32) [3]float32 {
	var s [3]float64
	for j, v := range rgb {
		s[j%3] += float64(v)
	}
	n := float64(len(rgb) / 3)
	return [3]float32{float32(s[0] / n), float32(s[1] / n), float32(s[2] / n)}
}
