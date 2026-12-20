# krea2

Krea 2 from a sentence to a picture, the way the ComfyUI mobile front draws
it: the same three files, the same sampler, and for the same prompt and seed
the same picture.

| file, under ComfyUI's `models/` | what it is |
|---|---|
| `unet/krea2_turbo_fp8.safetensors` | the 12B single-stream DiT, fp8 e4m3 |
| `text_encoders/qwen3vl_4b_fp8_scaled.safetensors` | Qwen3-VL-4B, fp8 with a scale a tensor, read at twelve of its layers |
| `vae/qwen_image_vae.safetensors` | the Wan 2.1 VAE, of which the decoder |

They are not in this repository. `ref/krea2/README.md` says how the fixtures
the tests compare against are recorded.

```go
p, err := krea2.Open(krea2.ComfyUI("/mnt/data/dev/ComfyUI")) // or krea2.Options{...}
img, times, err := p.Generate(krea2.Request{
	Prompt: "a red fox in the snow, photo",
	Width: 768, Height: 1024, Steps: 8, CFG: 1, Seed: 5,
}, nil)
```

`cmd/krea2` draws one from the command line, and `golem-server -krea2 DIR`
serves `/v1/images/generations`.

A LoRA of the DiT is named as the front names it, a file in ComfyUI's
`models/loras` and a strength from 0 to 2: `Request.Lora` and
`Request.LoraStrength`, `-lora` and `-lora-strength`, `lora` and
`lora_strength` in the server's request. The picture's metadata carries it,
`<lora:name:strength>` after the prompt. `HidePrompt` (`-hide-prompt`,
`hide_prompt`) leaves the prompt and the negative prompt out of it.

It wants a Vulkan device with cooperative matrices and about fourteen
gigabytes on it: the DiT is twelve, the rest is working memory, taken and
given back one network at a time. The text encoder stays in system memory and
the card reads it across the bus, half a second a prompt, so that
`Options.Keep` can leave the DiT on the card between pictures.

## From a picture

`Request.Image` with `Request.Denoise` under 1 (`-image` and `-denoise`,
one of `images` and `denoise` in the server's request) starts from a
picture, the way ComfyUI's VAEEncode into KSampler does:

```go
w, h := krea2.StartSize(start, p.MaxPixels()) // the picture's own size, as WritePNG should be told
img, _, err := p.Generate(krea2.Request{Prompt: "...", Image: start, Denoise: 0.7,
	Width: w, Height: h, Steps: 8, CFG: 1, Seed: 5}, nil)
```

The picture is encoded by the VAE's encoder (`vaeenc.go`, the Wan 2.1
encoder for one frame, which makes it 2D as the decoder is), taken into the
sampler's space, and mixed with the seed's noise at the first sigma of the
last `Steps` of `int(Steps / Denoise)` steps: at 8 steps and 0.7, the last
nine of eleven steps' sigmas. The sampler then runs those eight steps as it
runs the whole schedule. With no size asked for it is drawn at its own, scaled down to `MaxPixels`
and cut to multiples of 16 (`StartSize`; the server does so unless `size`
is given, or with `match_image`). A picture that is the size once cut is
cropped around its middle as VAEEncode crops, and not resampled; any other is
cropped to the aspect and scaled as ImageScale does with "bilinear" and
"center", which aliases a large photo brought down several times. PNG is
read as LoadImage reads it, to the bit; Go's JPEG decoder is not libjpeg and
lands a few levels away. At a denoise of
1 the picture is not read and the answer is the one from the sentence alone,
to the bit.

The encoder's weights go to the card the first time a picture is encoded,
about a hundred megabytes, and its working memory is the decoder's.

Against ComfyUI on the same graph (`img2img/`, `img2img_accept/`): the
encode is 0.05% (rms) from ComfyUI's fp16 one, the latent the sampler starts
from 0.004%, and fed ComfyUI's model answers the sampler goes through its
latents to the bit. What is left is the DiT's arithmetic, as from text: the
cat at 256 × 256 is 26.6 dB from ComfyUI's, the portrait at 768 × 1024 25.7
dB, the same woman and dress with other folds. The encode takes 0.16 s at
768 × 1024.

This is not the front's edit graph, which adds the picture to the
conditioning as well (`Krea2EditRebalance`) and samples with euler: only the
latent starts from the picture here.

## The same seed

ComfyUI draws two kinds of noise and both are drawn here bit for bit: the
starting latent is torch's CPU `randn` (mt19937 and its sixteen-wide
Box-Muller), and the noise ER-SDE adds at each step is torch's `randn` on a
ROCm card, which is rocrand's Philox4x32-10 spread over threads the way torch
launches its kernel on the RX 9070 XT (`rng.go`). Fed the model answers
ComfyUI recorded, the sampler goes through every latent ComfyUI went through,
to 1.5e-6.

The networks are float arithmetic done in another order, and there the two
part a little. ComfyUI computes the DiT in bf16: on one call it is 1.8% (rms)
from the same modules run in float32 on the CPU, and 6% by the middle of the
schedule. golem keeps float32 and feeds the matrix cores fp16, and is 0.7%
and 1.5% from float32. Rounding like bf16 was tried and brought the picture
further from ComfyUI's, not nearer: ComfyUI's rounding is ROCm's products',
which torch in bf16 on the CPU does not reproduce either.

So the pictures are the same to the eye and not to the bit. At the front's
defaults the recorded portrait is 30.7 dB from ComfyUI's, and 24 dB at seeds
43 and 44 (`seeds/`); at 256 × 256, a size
the model was not made for, it is the same cat with other whiskers, 22 dB.

## LoRA

ComfyUI folds a LoRA into the weights two ways according to where it put the
module: one it holds on the card is patched once and rounded back to fp8
stochastically, one it left in system memory is patched in bf16 at every
call. The second is the arithmetic; the first adds a noise, weight by weight,
larger than the change. Which modules are which follows the card's free
memory: on the recording, 210 of the 256 changed weights were of the second
kind.

golem leaves the fp8 weights alone and adds s·B·(A·x) inside the same
product, which is what both stand for and what ComfyUI's bypass loader does
(`lora.go`, `shaders/krea2_mm.comp`). A LoRA is then a few hundred megabytes
beside the DiT, and with the DiT kept another strength costs nothing and
another LoRA the time to upload it, not the time to read twelve gigabytes.

With the front's LoRA a DiT call is 0.73% from the same call in float32 and
2.4% from ComfyUI's, what the call without one is. The portrait at seeds 43
and 44 is 23 to 25 dB from ComfyUI's with the LoRA and 24 without, the same
picture to the eye; ComfyUI's two loaders part by 26 and 31 dB there. At
seed 42 it is 21 dB with the LoRA, the same woman and dress with other lace,
and ComfyUI's two loaders 23.

A step at 768 × 1024:

| | a DiT step | putting it on |
|---|---:|---:|
| no LoRA | 1.02 s | |
| a LoRA of rank 32 (the front's) | 1.03 s | 0.3 to 1.2 s |
| a LoRA of rank 256 | 1.49 s, before the fp16 operands below | 2.5 to 5 s |
| another strength | same | 60 µs |

## A colour to key out

`Request.Chroma` (`-chroma`, `chroma`) is a colour, `#rrggbb`, and the
picture comes out on it: a wash even enough to be keyed away afterwards, and
one that goes between the locks of hair as well as around them, which is what
cutting a character out of a white background never gets right.

```go
krea2.Request{Prompt: "...", Chroma: "#00c05a", ChromaStrength: 2, ChromaSpread: 0.6}
```

Nothing is trained and no weight is touched. It is TKG-DM (arXiv 2411.15580):
the noise the sampler starts from stays a standard normal in the middle of
the frame, where the subject is drawn, and away from it the mean of each of
the sixteen channels slides towards the latent of the colour, a Gaussian
between the two. `ChromaStrength` is how far it slides, 1 by default and 4 at
most, `ChromaSpread` how wide the middle it spares is, as a share of the
half-diagonal, 0.4 by default.

The colour's latent is looked for by asking the decoder, since what counts
is what the decoder makes of it: one probe a channel gives the
slope of each colour there, the shortest shift that lands on the colour is
taken, and it is corrected a few times because the decoder is not quite a
straight line. Seventeen decodes of eight latent pixels a side, under a tenth
of a second, done before the DiT takes the card and kept for the colours a
pipeline has already been asked for.

Two things to know. The colour drawn is in the family of the colour asked for
and not the colour itself: ask for `#00c05a` at strength 2 and a teal comes
back, flat to three values out of 255, so read the background off the corners
rather than trusting the request. And the spared middle frames the subject
smaller than the same seed would draw it without a colour, which is
resolution lost on a face; `ChromaSpread` buys it back.

## Faster: the first steps smaller

`Request.Speed` (`speed` in the server's request) draws the first steps of a
picture from text at a smaller size, for another picture of the same quality
a third sooner:

| `speed` | sizes of the 8 steps | 768 × 1024, cfg 1 |
|---|---|---:|
| `""` or `normal` | full throughout | 7.58 s |
| `ramp` | 0.5, 0.5, 0.625, 0.75, 0.875, then full for three | 5.25 s (−31 %) |

Means over ten pictures, five prompts and two seeds, the DiT kept. At
another number of steps `RampFor` scales the same shape, the last three
eighths at full size. A picture from an image, or with a chroma colour, is drawn the
normal way. The picture's metadata says `Speed: ramp`.

Why it works: a step's time follows its tokens (below), and the first steps
of a schedule only place the large shapes, which half the resolution holds;
the last steps, where the small detail is made, are drawn at full size. At a
change of size the last estimate of the clean latent is scaled up (bilinear,
`Upscale`) and noised to the step's sigma with noise of its own, as a start
from a picture is. `ramp` also scales up the solver's history, so that
er_sde keeps its second and third order across the changes instead of
starting over at first order (`ramp2.go`, `RampHist`); in a blind comparison
on ten pictures that version was found to have the better small details
eight times out of ten, for 70 ms more a picture. It has a known flaw: in
about one picture out of eighty it leaves a smear, a grey-blue streak across
the subject, which the same seed without the history (`RampRestart`) does
not have. Comparing the half-size estimate, scaled up and soft, with the
next one at full size reads detail and fresh noise as a trend, and the
solver extends it; leaving out only the third order where the size just
changed (`RampHist1`) does not remove it. Drawing the picture again with
another seed does.

A seed draws another picture than at the normal speed: the same subject and
light, another composition. The normal speed is still the one to ask for
when a seed must give back a known picture.

## FP8 products

`Request.Precision` (`precision` in the server's request) chooses the
arithmetic of the DiT's projections, apart from `speed`. `fp16`, the default,
turns the fp8 weights into halves before the product. `fp8_dynamic` turns the
activations into E4M3 with one scale for each sixteen columns and 32 inputs.
`fp8_native` converts them as they are, clipped to ±448. Both FP8 modes
accumulate in FP32. A projection with a LoRA keeps its fused FP16 kernel.

| `precision` | sampling, 768 × 1024, 8 steps | PSNR against ComfyUI |
|---|---:|---:|
| `fp16` | 6.98 s | 30.7 dB |
| `fp8_dynamic` | 6.53 s (−6 %) | 28.2 dB |
| `fp8_native` | 5.32 s (−24 %) | 23.1 dB |

Measured on 2026-12-20 with the accept request (seed 42), the DiT kept and
the card's DPM in `auto`, which costs every mode the same. All three pictures
are clean: the seed gives the same subject and composition, and the FP8 modes
change details (`fp8_native` adds a ribbon in the hair). This is one picture,
not a blind comparison. The metadata says `Precision:` for an FP8 mode.
`vk/bench-krea2-fp8.sh` measures the projections alone and draws the three
pictures.

### What a step costs, and what did not work

A DiT step at 1024, 2048 and 4096 image tokens (512², 512 × 1024 and 1024²)
takes 326 ms, 613 ms and 1205 ms (`TestStepScaling`): each doubling costs
1.9 to 2 times as much, the card being full from 2048 tokens on. That rules
out what needs the card to have room to spare:

- **Speculative sampling** (De Bortoli et al., 2025), with the model or a
  small one as the draft: its verification evaluates several states at once,
  which here costs as many steps. Two states at 512² would save 6 %, on the
  small steps only.
- **Reusing a step's answer** (TeaCache-like caches): at 8 steps two steps
  are far apart, and leaving steps 3 to 5 out with the second estimate kept
  (`skip.go`, `SkipHold`) gives a plausible but oversaturated, smeared picture,
  worse than 5 plain steps in the same time. A straight line through the
  first two estimates (`SkipExtrap`) overshoots and destroys it.
- **The first estimate shared between seeds**: for one prompt it is 0.64 to
  1.13 (relative distance, 1.41 for unrelated latents) from one seed to
  another (`TestFirstStepAcrossSeeds`): little to share, and a step at most
  to save.
- **The small steps in the middle**, the first at full size: no closer to the
  normal picture's composition, slower than `ramp`, more artefacts.
- **A single jump**, three steps at half size then five at full: 5.59 s,
  slower than the ramp, which has fewer steps at full size, and not told
  apart from it in a blind comparison.
- **Keeping the noisy latent at a change of size** (`RampKeep`), scaled up
  and topped up with the noise the scaling took away: the scaled noise is too
  smooth, the model reads it as picture, and the result falls apart.

`TestRampBench`, `TestRampWayBench` and `TestSkipBench` (heavy, with
`GOLEM_FULL_TEST=1`) draw the comparisons; `TestRampWayBench` takes its
prompts from `GOLEM_BENCH_PROMPT` or a file in `GOLEM_BENCH_PROMPTS`, and a
LoRA from `GOLEM_BENCH_LORA`.

## Measured

RX 9070 XT, RADV, 768 × 1024, 8 steps, cfg 1:

| | golem |
|---|---:|
| a DiT step | 1.02 s |
| the eight steps | 8.2 s |
| text encoder | 0.36 s |
| VAE decode | 0.28 s |
| a picture, DiT kept | 8.9 s |
| reading the DiT, cold / cached | 14 s / 2.3 s |

A step at that size is recorded as seven submissions of four blocks: the
driver allows a submission two seconds before it declares the card hung.

The products are what a step is made of, and what held them back was
reading their operand, not the matrix cores (183 TFLOPS on this card,
measured on registers alone). So the norms and the elementwise steps before
them write it in fp16, rounded and clamped as the product would round it,
and the product reads it as it is: half the bytes, and the same picture to
the bit. The large ones take tiles of 256 × 256, which read half the bytes
per product again; k and v, too small to fill the card with those, keep
tiles of 128. Back to back, as a step runs them, they run at 90 to 100 TFLOPS
(k and v at 60), and the attention at about 39.

The step's host work is out of the way too: the rope table, which only
depends on the sizes, is worked out once a picture, and the sampler's noise
is drawn while the card runs the step.
