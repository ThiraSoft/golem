# wan

Wan 2.2's image to video, the way ComfyUI's "Image to Video (Wan 2.2)"
template makes it: the same six files, the same sampler, the same defaults.

| file, under ComfyUI's `models/` | what it is |
|---|---|
| `diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors` | the expert for the first half of the steps, 40 blocks of 5120, fp8 with a scale a tensor |
| `diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors` | the expert for the second half |
| `loras/wan2.2_i2v_lightx2v_4steps_lora_v1_{high,low}_noise.safetensors` | lightx2v's four-step LoRAs, rank 64 on every product |
| `text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors` | umT5-XXL's encoder, and its tokenizer as a tensor of bytes |
| `vae/wan_2.1_vae.safetensors` | the Wan 2.1 VAE, causal in time |

They are not in this repository. `ref/wan/README.md` says how the fixtures the
tests compare against are recorded.

```go
p, err := wan.Open(wan.Default()) // or wan.ComfyUI(dir)
tm, err := p.Generate(wan.Request{Image: start, Prompt: "the cat turns its head", Seed: 42},
	func(i int, frame *image.NRGBA) error { return mp4.Write(frame) }, nil)
```

`cmd/wan` makes one from the command line into an MP4 (through ffmpeg), and
`golem-server -wan DIR` serves `POST /v1/videos/generations`.

The defaults are the template's: 640 × 640, 81 frames (five seconds at 16 a
second), shift 5, euler over the simple schedule, four steps with the LoRAs
and no guidance, the high-noise expert for the first two. `NoLoRA` is the
template's other half: twenty steps at a guidance of 3.5 with its negative
prompt.

## Going on: Stable Video Infinity 2.0 Pro

A clip goes on from another the way SVI 2.0 Pro does (`svi.go`, notes in
`docs/superpowers/specs/2026-12-02-wan-svi-notes.md`): `Request.Latent` hands
out the clip's last latent frames as the sampler leaves them and the anchor
(its start image's latent frame); `Request.Motion` takes them back. The new
clip's conditioning is the anchor, known, the last latent frame, to make,
and zeros; SVI's LoRAs
(`loras/SVI_Wan2.2-I2V-A14B_{high,low}_noise_lora_v2.0_pro.safetensors`,
`epfl-vita/svi-model` on Hugging Face) go on at 1 beside lightx2v's, which go
down to 0.5 on the high-noise expert as SVI's authors advise. The first five
frames remake the anchor and the end of the clip before and are not emitted:
a clip of 81 adds 76. golem-server reads `latent` and answers `b64_latent`.

Against ComfyUI running KJNodes' `WanImageToVideoSVIPro` on the tiny clip:
the conditioning 0.01%, a call of the high expert 1%, of the low one 5% (not
explained; the frames still end 2.7% off, as the first clip's 2.8%).

The golem at 832 × 480, three clips of 81 frames, four steps, seed 1234
(`cmd/wan -extend 2`, measured by `ref/wan/joins.py`: the mean luma
difference between frames side by side):

| going on from | into the joins | median elsewhere | a clip after the first |
|---|---:|---:|---:|
| the last 17 frames as known (before) | 5.11, 5.72 | 2.38 | 130 s |
| SVI, lightx2v 0.5 / 1 | 3.49, 3.35 | 1.77 | 132 s |
| SVI, lightx2v 1 / 1 | 3.35, 3.41 | 2.10 | 132 s |
| SVI, two motion latents | 4.39, 5.85 | 2.07 | 132 s |

With SVI the step at a join is the size of the frames around it (2.7 to 3.4
after it): the camera keeps pushing in and the golem keeps moving, no stop
and go. Lightx2v at 1 joins as well and moves a little more, but the
golem's eyes lose their glow by the third clip; 0.5 keeps them. The colour
hold still matters: without it the red mean climbs 15.5 levels over three
clips, with 0.6 it climbs 6.3 (the latent handed on is the sampler's,
before the hold).

At rank 192 (lightx2v's 64 and SVI's 128) the LoRAs are 1.8 GB on the card:
an expert now keeps their room before it places its blocks, or they landed
in system memory when the card was full and a step took 29 s instead of 19.

## The same video

Each network is checked against ComfyUI's float32 forward on the CPU with the
same inputs (`ref/wan/dump.py`):

| what | rms error |
|---|---:|
| the tokens, the template's Chinese negative prompt included | the same ids |
| umT5's conditioning | 0.02 - 0.07% |
| one call of an expert, without LoRA | 0.10% (high), 0.13% (low) |
| one call with the LoRA (ComfyUI's bypass loader) | 0.14 - 0.51% |
| the VAE: a conditioning video encoded, a clip with motion encoded and decoded | 0.02% |
| a whole tiny clip, 96 × 64, 9 frames: the frames | 2.8% (about 39 dB) |

The products read their operand as fp16 where ComfyUI on the CPU stays in
float32; the low-noise expert takes the high one's small part and makes it 2%
of its last answer.

## Speed

One RX 9070 XT (16 GB), 832 × 480, 81 frames, four steps with the LoRAs,
from `cmd/wan`:

| stage | time | before |
|---|---:|---:|
| the prompt (umT5, its weights in system memory) | 5.0 s | 5.4 s |
| the conditioning video through the VAE's encoder | 3.1 s | 6.7 s |
| the two experts and their LoRAs read and put on the card | 10.3 s | 24.0 s |
| four steps | 74.8 s (18.7 s each) | 74.0 s |
| 81 frames decoded | 8.1 s | 21.1 s |
| **total** | **101.4 s** | **131.3 s** |

A clip going on from another (SVI) takes 98 to 104 s where it took 134.

- **The next expert reads while the card works** (`prefetch.go`): the
  high-noise one during the start image's encoding, the low-noise one during
  the high-noise steps, the next clip's high-noise one during the low-noise
  steps and the decoder, into system memory with O_DIRECT, as much of it as
  the memory has room for, its pages handed back as they go on the card. The
  low-noise expert's LoRAs read only once the high-noise one is on the card:
  both experts' LoRAs as floats beside an expert read ahead swapped, 281 s.
- **The VAE's convolutions on a kernel of their own**
  (`vk/shaders/wan_conv.comp`): the shared dimension tap-major, so a step of
  32 meets one tap of one frame and a thread works out where its pixel is once
  a step, a causal convolution's three frames one product, and the next step
  read while the matrix cores work. About 55 TFLOPS where it was 16.

The high-noise steps at half size each way, the low-noise ones at full (the
ramp `krea2.Request.Speed` makes for pictures) was tried and dropped. The
high-noise steps took 2.6 s where they take 12.6 at 480 × 640, but the
low-noise expert, read from the disk while they run, was not ready when they
ended and the card waited 11 s for it: 15 % off a clip in all. And the
high-noise expert places the motion, which half the size draws worse: the
clip came out slower, most of all at its end, with artefacts the two
low-noise steps, from a sigma of 0.83, did not take away.

`Request.Preview` makes it at 0.6 of the size each way with the self
attention in eight bits (`vk.K2.WanAttn8`, SageAttention 2's way: int8
scores with the keys less their mean, fp8 values and probabilities; 173 ms a
block where fp16 takes 224, a call 1 to 3% off ComfyUI's): 38 s a clip of
832 × 480 asked for. One expert alone was quicker and worse (the low-noise
one zooms in and loses the face, the high-noise one burns the picture), and
keeping both between clips is past the driver's 16 GB of GTT.

It was 216 s before four things:

- **An expert does not fit.** 14.3 GB of weights and the 4.4 GB of arena a
  step at this size wants: 28 of its 40 blocks go on the card and the rest
  stay in system memory. Read across the bus by the products, a block took
  1.55 s where one on the card takes 0.44: a product reads its weights again
  for every band of columns. Copied into slots on the card before it runs
  (`vk.K2.CopyWeights`, 28 ms a block at 12.5 GB/s), it takes 0.46. A step
  went from 30.6 to 17.9 s.
- **The models sit on an NTFS volume** (ntfs3), where a read through the page
  cache goes at a hundred megabytes a second. Read with O_DIRECT, eight
  pieces at a time (`direct.go`), an expert loads in 12 s where it took 22,
  and a LoRA in 1.8 s.
- **The conditioning video is one frame and eighty grey ones.** The encoder's
  first two levels look back a bounded number of frames, so past 26 equal
  frames in a row their answer cannot change: they are skipped, and the
  latent is the same to the bit (`TestVAESteadyFramesExact`). 12.3 to 5.8 s.
- **A gigabyte left beside each expert.** With half of one, the arena, asked
  for last, landed partly in system memory when the VAE's weights were on
  the card too, and a step took 29 s.

Where a step goes, a block on the card (`TestStepProfile`, 32 760 tokens):
the attention over every patch of every frame 224 ms (51%, about 98 TFLOPS,
FLUX 3's kernel), the feed forward 82 ms, the eight other products 110 ms,
the norms, the rotary position and the cross attention the rest.

The decoder's history copies are the next thing there: 29% of a frame at the
top two levels (`TestVAEProfile`).

ComfyUI was not timed against it: on this card, with these files, it crashes.
