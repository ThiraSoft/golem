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
	"slices"
	"strings"
	"sync"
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
	// End, when set, is the frame the video ends on, known to the model
	// like the start image, the way ComfyUI's WanFirstLastFrameToVideo
	// gives it: the last frame of the frames encoded, and the last of the
	// mask's four in the last latent frame. A clip that leaves a pose and
	// comes back to it. Not with SVI.
	End image.Image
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
	// SVI makes the clip Stable Video Infinity 2.0 Pro's way (svi.go): its
	// LoRAs on top of lightx2v's, the start image the only known frame and
	// zeros after it; going on from Motion, that clip's last latent frames
	// right after the start image's.
	SVI bool
	// Motion is the clip this one goes on from, as Latent was handed it.
	// It sets SVI; Image is then not needed when Motion has an anchor, and
	// the size is Motion's. The frames emitted begin past the
	// 1 + 4·MotionLatents that remake the end of that clip.
	Motion *Latent
	// MotionLatents is how many of Motion's last latent frames the clip is
	// given; 0 for DefaultMotionLatents.
	MotionLatents int
	// Light is lightx2v's strength on each expert, high-noise then low; 0
	// for 1, or SVILight with SVI.
	Light [2]float32
	// Latent, when set, is handed the clip's final latent as the sampler
	// leaves it, before decoding: what a clip going on from this one wants.
	Latent func(*Latent)

	// Preview makes the video quickly and a little worse: at PreviewScale
	// of the size asked for (a clip going on from another keeps that one's)
	// and the self attention in eight bits (vk.K2.WanAttn8).
	//
	// One expert for every step went quicker still, the other never read,
	// but the low-noise one alone zooms in and loses the face, and the
	// high-noise one alone burns the picture; and keeping both between
	// clips, the high-noise one in pinned memory beside the other on the
	// card, is past the sixteen gigabytes of GTT the driver gives.
	Preview bool

	// Attn8 puts the self attention in eight bits without the rest of the
	// preview: about a tenth quicker a step, 1 to 3 % off ComfyUI.
	Attn8 bool

	start  []float32 // in tests, the start frame already sized
	shrunk bool      // the preview's scale applied, by an earlier Resolve
}

// PreviewScale is the side of a preview against the size asked for.
const PreviewScale = 0.6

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
	// Last single-image conditioning, on the host. The VAE is deterministic.
	lastStart, lastCondition []float32
	lastShape                [3]int
	// probe, in tests, sees the latents along the way.
	probe func(name string, x []float32)
	// talkFP8, in tests, rounds InfiniteTalk's audio projection to fp8 as
	// the wrapper does (AudioProj.roundFP8).
	talkFP8 bool
	// talkTimes, in the profile tests, gets where Talk's time went by
	// part.
	talkTimes map[string]time.Duration

	// ahead is the expert being read into system memory for its turn
	// (prefetch.go), and idle frees it when no video comes to use it.
	aheadMu sync.Mutex
	ahead   *fileImage
	idle    *time.Timer
}

// aheadIdle is how long an expert read ahead for a next clip waits for it.
const aheadIdle = 3 * time.Minute

// NoReadAhead leaves the experts to be read from the disk at their turn.
var NoReadAhead = os.Getenv("GOLEM_WAN_NO_AHEAD") != ""

// readAhead starts reading path into system memory, unless it is already.
func (p *Pipeline) readAhead(path string, reserve int64) {
	if NoReadAhead {
		return
	}
	p.aheadMu.Lock()
	defer p.aheadMu.Unlock()
	if p.ahead != nil {
		if p.ahead.path == path {
			return
		}
		p.ahead.free()
		p.ahead = nil
	}
	// The garbage of what came before (the LoRAs' floats, the text
	// encoder's) goes back first, or it counts against the room.
	runtime.GC()
	debug.FreeOSMemory()
	p.ahead = readImage(path, reserve)
	if debugJoin {
		var have int64
		if p.ahead != nil {
			have = p.ahead.have
		}
		fmt.Fprintf(os.Stderr, "read ahead %s: %d MB, %d MB left\n", filepath.Base(path), have>>20, memAvailable()>>20)
	}
}

// fitAhead gives back what of the expert held in memory stands in the way of
// reserve bytes about to be asked for.
func (p *Pipeline) fitAhead(reserve int64) {
	p.aheadMu.Lock()
	defer p.aheadMu.Unlock()
	avail := int64(memAvailable())
	if p.ahead == nil || avail == 0 {
		return
	}
	have := aheadRoom(p.ahead.have, avail+p.ahead.have, reserve)
	if have == 0 {
		p.ahead.free()
		p.ahead = nil
		return
	}
	p.ahead.trim(have)
}

// takeAhead hands over path's image, read or being read, or nil.
func (p *Pipeline) takeAhead(path string) *fileImage {
	p.aheadMu.Lock()
	defer p.aheadMu.Unlock()
	img := p.ahead
	if img == nil || img.path != path {
		return nil
	}
	p.ahead = nil
	return img
}

// dropAhead frees what was read ahead.
func (p *Pipeline) dropAhead() {
	p.aheadMu.Lock()
	defer p.aheadMu.Unlock()
	p.ahead.free()
	p.ahead = nil
}

// Open opens the card and the tokenizer; the networks load as a video
// wants them.
func Open(o Options) (*Pipeline, error) {
	files := []string{o.Encoder, o.VAE}
	// A pipeline for InfiniteTalk alone does without Wan 2.2's experts.
	if o.Talk == (TalkFiles{}) || o.High != "" || o.Low != "" {
		files = append(files, o.High, o.Low)
	}
	for _, f := range append(files, o.Talk.files()...) {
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
	if r.Motion != nil {
		r.SVI = true
		if (r.Width == 0 && r.Height == 0) || r.Preview {
			// A preview's next clip asks for the size before the scale.
			r.Width, r.Height = 8*r.Motion.W, 8*r.Motion.H
		}
		if r.MotionLatents == 0 {
			r.MotionLatents = DefaultMotionLatents
		}
	}
	if r.Width == 0 {
		r.Width = DefaultWidth
	}
	if r.Height == 0 {
		r.Height = DefaultHeight
	}
	if r.Preview && r.Motion == nil && !r.shrunk {
		r.shrunk = true
		r.Width = max(16, int(math.Round(float64(r.Width)*PreviewScale/16))*16)
		r.Height = max(16, int(math.Round(float64(r.Height)*PreviewScale/16))*16)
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
	case r.Image == nil && r.start == nil && len(r.Context) == 0 && (r.Motion == nil || r.Motion.Anchor == nil):
		return fmt.Errorf("wan: no start image")
	case r.SVI && len(r.Context) > 0:
		return fmt.Errorf("wan: SVI goes on from a latent, not from frames")
	case r.End != nil && (r.SVI || r.Motion != nil):
		return fmt.Errorf("wan: an end frame is not for SVI")
	case r.End != nil && r.Frames < 5:
		return fmt.Errorf("wan: an end frame wants 5 frames or more, not %d", r.Frames)
	case r.SVI && (p.o.SVIHigh == "" || p.o.SVILow == ""):
		return fmt.Errorf("wan: SVI's LoRAs are not there")
	case r.Motion != nil && (r.Motion.H != r.Height/8 || r.Motion.W != r.Width/8):
		return fmt.Errorf("wan: going on from a latent of %d × %d, the video is %d × %d", 8*r.Motion.W, 8*r.Motion.H, r.Width, r.Height)
	case r.Motion != nil && (r.MotionLatents < 1 || r.MotionLatents > r.Motion.T || 2+r.MotionLatents > 1+(r.Frames-1)/4):
		return fmt.Errorf("wan: %d latent frames to go on from, of %d, for %d frames", r.MotionLatents, r.Motion.T, r.Frames)
	case r.Light[0] < 0 || r.Light[0] > 2 || r.Light[1] < 0 || r.Light[1] > 2:
		return fmt.Errorf("wan: lightx2v at %g and %g, from 0 to 2", r.Light[0], r.Light[1])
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
		s := r.Light[e]
		if s == 0 {
			s = 1
			if r.SVI {
				s = SVILight[e]
			}
		}
		if light != "" {
			out = append(out, loraFile{light, s})
		}
	}
	if r.SVI {
		out = append(out, loraFile{[]string{p.o.SVIHigh, p.o.SVILow}[e], 1})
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
		if strings.HasSuffix(n, ".lora_down.weight") || strings.HasSuffix(n, ".lora_A.weight") || strings.HasSuffix(n, ".lora_A.default.weight") {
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
	if debugJoin {
		fmt.Fprintf(os.Stderr, "card free at the start %d MB\n", p.d.DeviceLocalFree()>>20)
	}
	cfg := r.CFG != 1
	// The experts in the order they come, each read ahead while the card
	// does what comes before it.
	var experts []int
	if r.Switch > 0 {
		experts = append(experts, 0)
	}
	if r.Switch < r.Steps {
		experts = append(experts, 1)
	}
	expertPath := func(e int) string {
		if e == 0 {
			return p.o.High
		}
		return p.o.Low
	}
	p.aheadMu.Lock()
	if p.idle != nil {
		p.idle.Stop()
	}
	p.aheadMu.Unlock()
	defer func() {
		// What was read for a next clip waits a few minutes for it.
		p.aheadMu.Lock()
		p.idle = time.AfterFunc(aheadIdle, p.dropAhead)
		p.aheadMu.Unlock()
	}()
	// The LoRAs read while the prompt and the start image are encoded, the
	// low-noise expert's once the high-noise one is on the card: two
	// experts' LoRAs as floats beside an expert read ahead are more than
	// the system has.
	type loraRead struct {
		l   *LoRA
		err error
	}
	var loras [2]chan loraRead
	readLoRAs := func(e int, then func()) error {
		files, err := p.loraFiles(r, e)
		if err != nil {
			return err
		}
		if len(files) == 0 {
			if then != nil {
				then()
			}
			return nil
		}
		loras[e] = make(chan loraRead, 1)
		go func(c chan loraRead, files []loraFile) {
			// The expert's reading starts before the LoRA is handed over,
			// or the expert could ask for it before it began.
			l, err := combineFiles(files)
			if then != nil {
				then()
			}
			c <- loraRead{l, err}
		}(loras[e], files)
		return nil
	}
	loraRoom := func(e int) int64 {
		files, err := p.loraFiles(r, e)
		if err != nil {
			return 0 // readLoRAs says it
		}
		return loraMemory(files)
	}
	if len(experts) > 0 {
		// The expert held since the last clip was measured before anything
		// else took memory: it and the LoRAs together pushed the system
		// into its swap for minutes.
		p.fitAhead(loraRoom(experts[0]))
		if err := readLoRAs(experts[0], nil); err != nil {
			return tm, err
		}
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
	// The first expert reads while the start image is encoded: during the
	// prompt it would share the disk with the text encoder.
	if len(experts) > 0 {
		p.readAhead(expertPath(experts[0]), loraRoom(experts[0]))
	}

	// The conditioning video: the start frame, then grey.
	progress("vae encode", 0, 1)
	t0 = time.Now()
	v, err := p.openVAE(r.Height, r.Width)
	if err != nil {
		return tm, err
	}
	T, h, w := 1+(r.Frames-1)/4, r.Height/8, r.Width/8
	plane := T * h * w
	cond := make([]float32, ditIn*plane)
	// The frames it starts from: the start image, or the context's.
	var known [][]float32
	switch {
	case r.start != nil:
		known = [][]float32{r.start}
	case len(r.Context) > 0:
		for _, c := range r.Context {
			known = append(known, StartFrame(c, r.Width, r.Height))
		}
	case r.Image != nil:
		known = [][]float32{StartFrame(r.Image, r.Width, r.Height)}
	}
	// anchor is the start image's latent frame, normalised: what Latent
	// hands on, and SVI's frame 0.
	var anchor []float32
	if r.SVI {
		var motion []float32
		if r.Motion != nil {
			anchor = r.Motion.Anchor
			motion = r.Motion.motion(r.MotionLatents)
		}
		if anchor == nil {
			// The start image alone: the VAE is causal, latent frame 0
			// is frame 0's whatever follows it.
			if anchor, err = v.Encode(known[:1], r.Height, r.Width); err != nil {
				return tm, err
			}
			latentIn(anchor)
		}
		sviCond(cond, anchor, motion, r.MotionLatents, T, h, w)
	} else {
		shape := [3]int{r.Height, r.Width, r.Frames}
		var end []float32
		if r.End != nil {
			end = StartFrame(r.End, r.Width, r.Height)
		}
		img := p.lastCondition
		// Only a start image alone is kept for the next clip: with an end
		// frame the condition is another.
		cacheable := len(known) == 1 && end == nil
		if !cacheable || shape != p.lastShape || !slices.Equal(known[0], p.lastStart) {
			img, err = v.Encode(conditionFrames(known, end, r.Frames), r.Height, r.Width)
			if err != nil {
				return tm, err
			}
			latentIn(img)
			if cacheable {
				p.lastStart, p.lastCondition, p.lastShape = slices.Clone(known[0]), img, shape
			} else {
				p.lastStart = nil
			}
		}
		markKnown(cond, len(known), end != nil, T, h, w)
		copy(cond[20*plane:], img)
		if len(r.Context) == 0 {
			// Latent frame 0 of each channel.
			anchor = make([]float32, 16*h*w)
			for c := 0; c < 16; c++ {
				copy(anchor[c*h*w:(c+1)*h*w], img[c*plane:])
			}
		}
	}
	v.Trim()
	tm.VAEEncode = time.Since(t0)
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
		img := p.takeAhead(path)
		// Start the low expert while the last high blocks are uploaded.
		// Leave the usual schedule for large LoRA combinations or tight RAM.
		var nearEnd func()
		if expert == 0 && len(experts) > 1 && img != nil && !r.SVI && len(r.LoRAs) == 0 {
			nearEnd = func() { p.tryNext(p.o.Low, loraRoom(1)) }
		}
		m, err := openDiT(p.d, path, "", img, plane/4, ditReserve, rank, nearEnd)
		img.free()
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
		// The next expert reads while this one samples: the low-noise one,
		// or the high-noise one of a clip that goes on from this, with room
		// left for that clip's LoRAs. Only now that this one's LoRAs are
		// out of system memory.
		if expert == 0 && len(experts) > 1 {
			if err := readLoRAs(1, func() { p.readAhead(p.o.Low, 0) }); err != nil {
				m.Close()
				return tm, err
			}
		} else {
			p.readAhead(expertPath(experts[0]), loraRoom(experts[0]))
		}
		m.Attn8 = r.Preview || r.Attn8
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
		if debugJoin {
			fmt.Fprintf(os.Stderr, "card free after expert %d %d MB\n", expert, p.d.DeviceLocalFree()>>20)
		}
		if p.probe != nil {
			out := append([]float32(nil), x...)
			latentOut(out)
			p.probe([]string{"high", "low"}[expert], out)
		}
	}
	tm.Sample = time.Since(t0) - tm.Load

	if r.Latent != nil {
		r.Latent(keepLatent(x, anchor, T, h, w, KeepLatents))
	}
	progress("decode", 0, r.Frames)
	t0 = time.Now()
	latentOut(x)
	// Going on from frames, the answer begins with them remade, and the VAE
	// and the model leave those a little off in tone: the curves that turn
	// them back into the frames they were (histogram matching, a channel at
	// a time) go on the whole clip.
	//
	// Right after the known frames the model changes its look besides: the
	// shadows go darker, a lamp's glow and a window's blue richer, over five
	// or ten frames, which a mean and a spread barely see and the eye sees
	// at once. Each new frame is matched to the last known one by a weight
	// that lets go over two seconds (stepFade frames), so that the video
	// drifts into the look the model chose instead of jumping there.
	var ref levels
	if r.HoldColour > 0 {
		switch {
		case r.Reference != nil:
			ref = measure(StartFrame(r.Reference, r.Width, r.Height))
		case len(known) > 0:
			ref = measure(known[0])
		}
	}
	// Going on from a latent, the first frames remake the anchor and the
	// end of the clip before: they are decoded, for the frames after them,
	// and not emitted. Its colour is held the same way as that clip's, at
	// full strength from the first new frame: the latent handed on was the
	// sampler's, before any hold, so the new frames start from the look
	// the old ones had before it.
	skip := 0
	if r.Motion != nil {
		skip = 1 + 4*r.MotionLatents
	}
	var held [][]float32
	var overlap, step curves
	out := func(i int, rgb []float32) error {
		overlap.apply(rgb, 1)
		if k := len(known); r.Context != nil && i >= k {
			// Every new frame's own curves to the last known one: the
			// model does not jump in one frame but slides into its new
			// look over five or ten, and a curve taken once would let the
			// rest of the slide through.
			w := float32(math.Exp(-float64(i-k) / stepFade))
			if w > 0.02 {
				step = matchCurves([][]float32{rgb}, known[k-1:])
				step.apply(rgb, w)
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
			fmt.Fprintf(os.Stderr, "frame %d: before hold %v, after %v, last known %v, hold %.3f\n", i, before, meanRGB(rgb), meanRGB(known[len(known)-1]), hold)
		}
		return emit(i, Frame(rgb, r.Width, r.Height))
	}
	err = v.Decode(x, T, h, w, func(i int, rgb []float32) error {
		progress("decode", i+1, r.Frames)
		if r.HoldColour > 0 && i == 0 && r.Reference == nil && len(known) == 0 {
			// No picture to hold to: the anchor, as the decoder makes it.
			ref = measure(rgb)
		}
		if skip > 0 {
			if i < skip {
				return nil
			}
			return out(i-skip, rgb)
		}
		if r.Context == nil || len(known) < 2 {
			return out(i, rgb)
		}
		if i < len(known) {
			held = append(held, rgb)
			if i < len(known)-1 {
				return nil
			}
			overlap = matchCurves(held, known)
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

// loraMemory is the system memory putting files on an expert takes: their
// fp16 values as floats, twice the files, and the fp16 copy the card gets.
func loraMemory(files []loraFile) int64 {
	var n int64
	for _, f := range files {
		if st, err := os.Stat(f.path); err == nil {
			n += 3 * st.Size()
		}
	}
	return n
}

// combining is held while LoRAs are read, for the collector's setting.
var combining sync.Mutex

// combineFiles reads LoRA files and puts them together at their strengths.
func combineFiles(files []loraFile) (*LoRA, error) {
	// Gigabytes of floats: at Go's usual pace the heap would grow to twice
	// what is live before the garbage among them is collected.
	combining.Lock()
	defer combining.Unlock()
	defer debug.SetGCPercent(debug.SetGCPercent(20))
	ls := make([]*LoRA, len(files))
	ss := make([]float32, len(files))
	for i, f := range files {
		l, err := OpenLoRA(f.path)
		if err != nil {
			return nil, err
		}
		ls[i], ss[i] = l, f.strength
	}
	if len(ls) == 1 && ss[0] == 1 {
		return ls[0], nil
	}
	l, err := combine(ls, ss, true)
	ls = nil
	runtime.GC()
	return l, err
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
	p.aheadMu.Lock()
	if p.idle != nil {
		p.idle.Stop()
	}
	p.aheadMu.Unlock()
	p.dropAhead()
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

var debugJoin = os.Getenv("GOLEM_WAN_DEBUG") != ""

// stepFade is how many frames the look of a join takes to fade: two
// seconds at the model's 16 a second.
const stepFade = 32

func meanRGB(rgb []float32) [3]float32 {
	var s [3]float64
	for j, v := range rgb {
		s[j%3] += float64(v)
	}
	n := float64(len(rgb) / 3)
	return [3]float32{float32(s[0] / n), float32(s[1] / n), float32(s[2] / n)}
}
