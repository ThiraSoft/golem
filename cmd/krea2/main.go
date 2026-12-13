// Command krea2 draws a picture from a sentence with Krea 2, the way the
// ComfyUI mobile front draws it: the same three files, the same sampler, and
// for the same seed the same picture.
//
//	krea2 -prompt "a cat on a wooden table" -seed 42 -out cat.png
//	krea2 -prompt "..." -lora style.safetensors -lora-strength 0.8
//	krea2 -prompt "the same cat, in a red hat" -image cat.png -denoise 0.7
//
// It needs a Vulkan device with cooperative matrices and about thirteen
// gigabytes on it.
package main

import (
	"flag"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/ThiraSoft/golem/flux3"
	"github.com/ThiraSoft/golem/krea2"
)

func main() {
	prompt := flag.String("prompt", "", "what to draw")
	negative := flag.String("negative", "", "what not to draw; read only when -cfg is not 1")
	width := flag.Int("width", 768, "width, a multiple of 16")
	height := flag.Int("height", 1024, "height, a multiple of 16")
	steps := flag.Int("steps", 8, "sampling steps")
	cfg := flag.Float64("cfg", 1, "classifier-free guidance; 1 skips the negative prompt")
	seed := flag.Int64("seed", -1, "the seed; -1 draws one")
	out := flag.String("out", "krea2.png", "where to write the picture")
	n := flag.Int("n", 1, "draw this many pictures, the seed going up by one each time, the DiT kept between them")
	dit := flag.String("dit", krea2.DiTPath(), "the DiT, fp8")
	encoder := flag.String("encoder", krea2.EncoderPath(), "the text encoder, Qwen3-VL-4B fp8-scaled")
	vae := flag.String("vae", krea2.VAEPath(), "the VAE")
	tokenizer := flag.String("tokenizer", krea2.TokenizerDir(), "a directory with vocab.json, merges.txt and tokenizer_config.json")
	lora := flag.String("lora", "", "a LoRA of the DiT: a file in -loras, or a path")
	loraStrength := flag.Float64("lora-strength", 1, "how much of the LoRA, from 0 to 2")
	loras := flag.String("loras", krea2.LoRADir(), "the directory -lora names a file in")
	chroma := flag.String("chroma", "", "draw the background in this colour, #rrggbb, to key it out afterwards")
	chromaStrength := flag.Float64("chroma-strength", 1, "how much of the colour the noise takes, from 0 to 4")
	chromaSpread := flag.Float64("chroma-spread", 0, "how much of the middle the colour spares, from 0 to 1; 0 is the default spread")
	hidePrompt := flag.Bool("hide-prompt", false, "leave the prompt and the negative prompt out of the PNG's metadata")
	start := flag.String("image", "", "a picture to start from, PNG or JPEG; drawn at its own size (cut to multiples of 16) unless -width or -height is given")
	denoise := flag.Float64("denoise", 0.7, "with -image, how much of the schedule is run: 1 is the picture from the prompt alone")
	flag.Parse()
	sized := false
	flag.Visit(func(f *flag.Flag) { sized = sized || f.Name == "width" || f.Name == "height" })
	if strings.ContainsRune(*lora, filepath.Separator) {
		*loras, *lora = filepath.Split(*lora)
	}
	if *prompt == "" {
		fmt.Fprintln(os.Stderr, "krea2: -prompt is required")
		os.Exit(2)
	}
	if *seed < 0 {
		*seed = rand.Int63()
	}
	var img0 image.Image
	if *start != "" {
		f, err := os.Open(*start)
		if err != nil {
			fail(err)
		}
		// LoadImage turns a photo upright by its EXIF orientation, and so
		// does this.
		img0, err = flux3.DecodeImage(f)
		f.Close()
		if err != nil {
			fail(fmt.Errorf("%s: %w", *start, err))
		}
		if !sized {
			*width, *height = krea2.StartSize(img0, 1024*1024)
		}
	}

	began := time.Now()
	p, err := krea2.Open(krea2.Options{Encoder: *encoder, DiT: *dit, VAE: *vae, Tokenizer: *tokenizer, LoRAs: *loras,
		Keep: *n > 1, MaxPixels: max(*width**height, 1024*1024)})
	if err != nil {
		fail(err)
	}
	defer p.Close()
	fmt.Fprintf(os.Stderr, "open %v\n", time.Since(began).Round(time.Millisecond))

	for i := 0; i < *n; i++ {
		r := krea2.Request{Prompt: *prompt, Negative: *negative, Width: *width, Height: *height, Steps: *steps,
			CFG: float32(*cfg), Seed: uint64(*seed + int64(i)), Lora: *lora, LoraStrength: float32(*loraStrength),
			Chroma: *chroma, ChromaStrength: float32(*chromaStrength), ChromaSpread: float32(*chromaSpread), HidePrompt: *hidePrompt}
		if img0 != nil {
			r.Image, r.Denoise = img0, *denoise
		}
		img, tm, err := p.Generate(r, func(step, steps int) { fmt.Fprintf(os.Stderr, "\rstep %d/%d", step, steps) })
		if err != nil {
			fail(err)
		}
		path := *out
		if *n > 1 {
			path = fmt.Sprintf("%s.%d.png", *out, r.Seed)
		}
		f, err := os.Create(path)
		if err != nil {
			fail(err)
		}
		if err := p.WritePNG(f, img, r); err != nil {
			fail(err)
		}
		f.Close()
		fmt.Fprintf(os.Stderr, "\r%s: seed %d, encode %v, load %v, sample %v, decode %v, total %v\n", path, r.Seed,
			tm.Encode.Round(time.Millisecond), tm.Load.Round(time.Millisecond), tm.Sample.Round(time.Millisecond),
			tm.Decode.Round(time.Millisecond), tm.Total.Round(time.Millisecond))
	}
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, "krea2:", err)
	os.Exit(1)
}
