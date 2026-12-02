// Command wan makes a video from a picture and a sentence with Wan 2.2's
// 14B image-to-video experts, the way ComfyUI's Wan 2.2 template makes it:
// the same files, the same sampler, and lightx2v's four-step LoRAs.
//
//	wan -image start.jpg -prompt "the cat turns its head" -out cat.mp4
//
// 640 × 640 and 81 frames (five seconds at 16 a second) by default.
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
	last := time.Now()
	tm, err := p.Generate(wan.Request{Image: start, Prompt: *prompt, Negative: *negative, Width: *width, Height: *height,
		Frames: *frames, Steps: *steps, CFG: float32(*cfg), NoLoRA: *noLoRA, Seed: uint64(*seed)},
		func(i int, fr *image.NRGBA) error {
			if mp4 == nil {
				var err error
				if mp4, err = wan.NewMP4(*out, fr.Rect.Dx(), fr.Rect.Dy(), *fps); err != nil {
					return err
				}
			}
			return mp4.Write(fr)
		},
		func(stage string, step, steps int) {
			if stage != "decode" || step == 0 || step == steps {
				fmt.Fprintf(os.Stderr, "%s %d/%d (+%.1fs)\n", stage, step, steps, time.Since(last).Seconds())
				last = time.Now()
			}
		})
	if mp4 != nil {
		if cerr := mp4.Close(); err == nil {
			err = cerr
		}
	}
	if err != nil {
		fail(err)
	}
	fmt.Fprintf(os.Stderr, "seed %d: text %.1fs, vae encode %.1fs, load %.1fs, sample %.1fs %v, decode %.1fs, total %.1fs -> %s\n",
		*seed, tm.Text.Seconds(), tm.VAEEncode.Seconds(), tm.Load.Seconds(), tm.Sample.Seconds(), tm.Steps,
		tm.Decode.Seconds(), tm.Total.Seconds(), *out)
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, "wan:", err)
	os.Exit(1)
}
