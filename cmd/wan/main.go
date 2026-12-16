// Command wan makes a video from a picture and a sentence with Wan 2.2's
// 14B image-to-video experts, the way ComfyUI's Wan 2.2 template makes it:
// the same files, the same sampler, and lightx2v's four-step LoRAs.
//
//	wan -image start.jpg -prompt "the cat turns its head" -out cat.mp4
//
// 640 × 640 and 81 frames (five seconds at 16 a second) by default.
//
// With -extend N it goes on N times from the clip before, the way -mode
// says: "svi" from its last latent frames (Stable Video Infinity 2.0 Pro,
// SVI's LoRAs on every clip after the first), "frames" from its last 17
// frames as known (golem-krea's Prolonger before SVI). It prints the frames
// where the clips join, for ref/wan/joins.py.
package main

import (
	"flag"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"math/rand"
	"os"
	"time"

	"github.com/ThiraSoft/golem/wan"
	_ "golang.org/x/image/webp"
)

func main() {
	img := flag.String("image", "", "the start image")
	prompt := flag.String("prompt", "", "what happens")
	negative := flag.String("negative", "", "what not to see, read when -cfg is not 1; the template's by default")
	width := flag.Int("width", wan.DefaultWidth, "width, a multiple of 16")
	height := flag.Int("height", wan.DefaultHeight, "height, a multiple of 16")
	frames := flag.Int("frames", wan.DefaultFrames, "frames, 1 + 4k")
	steps := flag.Int("steps", 0, "steps; 4 with the LoRAs, 20 without")
	cfg := flag.Float64("cfg", 0, "guidance; 1 with the LoRAs, 3.5 without")
	noLoRA := flag.Bool("no-lora", false, "leave lightx2v's LoRAs off (the twenty-step template)")
	seed := flag.Int64("seed", -1, "the seed; -1 draws one")
	fps := flag.Int("fps", wan.DefaultFPS, "frames a second of the file")
	out := flag.String("out", "wan.mp4", "the MP4 to write")
	comfy := flag.String("comfy", "", "a ComfyUI directory to read the models from (default: GOLEM_WAN_COMFY or this machine's)")
	extend := flag.Int("extend", 0, "clips to go on with after the first")
	mode := flag.String("mode", "svi", "how a clip goes on: svi or frames")
	sviFirst := flag.Bool("svi-first", false, "the first clip SVI's way too")
	lightHigh := flag.Float64("light-high", 0, "lightx2v on the high-noise expert; 0 for the default (1, 0.5 with SVI)")
	lightLow := flag.Float64("light-low", 0, "lightx2v on the low-noise expert; 0 for the default (1)")
	motion := flag.Int("motion", 0, "SVI: latent frames to go on from; 0 for 1")
	hold := flag.Float64("hold", 0.6, "colour held to the first frame, 0 to 1")
	overlap := flag.Int("overlap", 17, "frames: how many to go on from")
	steps2 := flag.Int("steps-next", 0, "steps of the clips after the first; 0 for -steps")
	preview := flag.Bool("preview", false, "quickly and a little worse: smaller, the attention in eight bits")
	attn8 := flag.Bool("attn8", false, "the self attention in eight bits, at the size asked for")
	flag.Parse()
	if *img == "" || *prompt == "" {
		fmt.Fprintln(os.Stderr, "wan: -image and -prompt are required")
		os.Exit(2)
	}
	if *seed < 0 {
		*seed = rand.Int63n(1 << 48)
	}
	f, err := os.Open(*img)
	if err != nil {
		fail(err)
	}
	start, _, err := image.Decode(f)
	f.Close()
	if err != nil {
		fail(err)
	}
	o := wan.Default()
	if *comfy != "" {
		o = wan.ComfyUI(*comfy)
	}
	p, err := wan.Open(o)
	if err != nil {
		fail(err)
	}
	defer p.Close()
	var mp4 *wan.MP4
	var all []*image.NRGBA // every frame so far, for "frames"
	var joins []int
	var latent *wan.Latent
	last := time.Now()
	total := 0
	for clip := 0; clip <= *extend; clip++ {
		r := wan.Request{Prompt: *prompt, Negative: *negative, Width: *width, Height: *height,
			Frames: *frames, Steps: *steps, CFG: float32(*cfg), NoLoRA: *noLoRA, Seed: uint64(*seed) + 42*uint64(clip),
			HoldColour: float32(*hold), Reference: start, Latent: func(l *wan.Latent) { latent = l }, Preview: *preview, Attn8: *attn8}
		if clip == 0 {
			r.Image = start
			r.SVI = *sviFirst
		} else {
			if *steps2 > 0 {
				r.Steps = *steps2
			}
			switch *mode {
			case "svi":
				r.Motion, r.MotionLatents = latent, *motion
			case "frames":
				for _, fr := range all[len(all)-*overlap:] {
					r.Context = append(r.Context, fr)
				}
			default:
				fail(fmt.Errorf("-mode %q, want svi or frames", *mode))
			}
		}
		if r.SVI || r.Motion != nil {
			r.Light = [2]float32{float32(*lightHigh), float32(*lightLow)}
		} else if *lightHigh != 0 || *lightLow != 0 {
			r.Light = [2]float32{float32(*lightHigh), float32(*lightLow)}
		}
		skip := 0
		if r.Context != nil {
			skip = len(r.Context)
		}
		if clip > 0 {
			joins = append(joins, total)
		}
		tm, err := p.Generate(r, func(i int, fr *image.NRGBA) error {
			if i < skip {
				return nil
			}
			if mp4 == nil {
				var err error
				if mp4, err = wan.NewMP4(*out, fr.Rect.Dx(), fr.Rect.Dy(), *fps); err != nil {
					return err
				}
			}
			if *mode == "frames" {
				all = append(all, fr)
			}
			total++
			return mp4.Write(fr)
		},
			func(stage string, step, steps int) {
				if stage != "decode" || step == 0 || step == steps {
					fmt.Fprintf(os.Stderr, "%s %d/%d (+%.1fs)\n", stage, step, steps, time.Since(last).Seconds())
					last = time.Now()
				}
			})
		if err != nil {
			if mp4 != nil {
				mp4.Close()
			}
			fail(err)
		}
		fmt.Fprintf(os.Stderr, "clip %d, seed %d: text %.1fs, vae encode %.1fs, load %.1fs, sample %.1fs %v, decode %.1fs, total %.1fs\n",
			clip, r.Seed, tm.Text.Seconds(), tm.VAEEncode.Seconds(), tm.Load.Seconds(), tm.Sample.Seconds(), tm.Steps,
			tm.Decode.Seconds(), tm.Total.Seconds())
	}
	if mp4 != nil {
		if err := mp4.Close(); err != nil {
			fail(err)
		}
	}
	fmt.Fprintf(os.Stderr, "%d frames -> %s\n", total, *out)
	if len(joins) > 0 {
		fmt.Print("joins")
		for _, j := range joins {
			fmt.Printf(" %d", j)
		}
		fmt.Println()
	}
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, "wan:", err)
	os.Exit(1)
}
