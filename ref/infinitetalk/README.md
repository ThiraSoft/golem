# ref/infinitetalk: InfiniteTalk as Kijai's wrapper runs it

The reference is ComfyUI-WanVideoWrapper (Kijai), at commit a7439db in
`/mnt/data/dev/ComfyUI/custom_nodes/ComfyUI-WanVideoWrapper`, with the local
fix in `multitalk/wav2vec2.py` that walks the encoder's layers by hand when
transformers 5.27 returns no hidden states. `dump.py` loads the wrapper into
the process and drives its nodes the way
`/mnt/data/krea2-mobile/nova-avatar/infinitetalk_workflow.py` wires them
(itself the wrapper's `wanvideo_2_1_14B_I2V_InfiniteTalk_example_03`), on the
CPU in float32 (`--cpu`, the GPU hidden from torch altogether).

| file | under `models/` |
|---|---|
| `Wan2_1-I2V-14B-480P_fp8_e4m3fn.safetensors` | `diffusion_models/WanVideo/` |
| `Wan2_1-InfiniteTalk-Single_fp8_e4m3fn_scaled_KJ.safetensors` | `diffusion_models/WanVideo/InfiniteTalk/` |
| `lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors` | `loras/` |
| `wav2vec2-chinese-base_fp16.safetensors` | `wav2vec2/` |
| `umt5_xxl_fp8_e4m3fn_scaled.safetensors` | `text_encoders/` |
| `wan_2.1_vae.safetensors` | `vae/` |

The VAE is the one golem reads (the workflow names `Wan2_1_VAE_bf16`, the
same 194 bf16 tensors under the same names).

## Settings

What the workflow sets, except where the CPU could not keep up:

- the DiT: base precision fp32, quantization `fp8_e4m3fn` (the weights stay
  fp8 and are widened at each product), attention `sdpa`, no block swap
- the LoRA: lightx2v at strength **1.0**, not merged (`merge_loras` false):
  the wrapper adds its product to each weight at every call
- wav2vec2: fp32, `normalize_loudness` (−23 LUFS), 25 frames a second,
  `audio_scale` 1, `audio_cfg_scale` 1, one speaker
- the sampler: **euler** (the workflow has `dpm++_sde`), shift 11, cfg 1,
  **2 steps** (6), seed **7** (2)
- the clip: **96 × 64** (640 × 640), windows of **9 frames** (81) going on
  from the last **5** (9), `mode` infinitetalk, no colormatch, no clip vision
- the start image `assets/krea2-golem.jpg`, through LoadImage and ImageScale
  (lanczos, centre crop)
- the voice `assets/nova-voice-3s.wav`: 3 s of
  `/mnt/data/dev/legumemusic/out/story-nova-2412.mp4` from 1.4 s, 16 kHz mono:

  ```sh
  ffmpeg -ss 1.4 -i story-nova-2412.mp4 -t 3 -vn -ac 1 -ar 16000 -c:a pcm_s16le assets/nova-voice-3s.wav
  ```

- the prompt: `a clay golem talks to the camera, natural subtle head
  movements, its mouth moving with the words`; the workflow's negative,
  which cfg 1 never uses

The sampler's `rope_function` is left out, as the workflow leaves it, so it
is the function's default (`default`).

## Recording

One stage a process, each in a memory scope, in this order:

```sh
for s in audio text proj dit loop; do
  systemd-run --user --scope -q -p MemoryMax=26G -p MemorySwapMax=8G \
    /mnt/data/dev/ComfyUI/.venv/bin/python ref/infinitetalk/dump.py \
      /mnt/data/dev/ComfyUI testdata/infinitetalk $s
done
```

`testdata/infinitetalk` is a link to `/mnt/data/golem-testdata/infinitetalk`.
Times on this machine (8 threads): audio 6 s, text 50 s, proj 10 s, dit
1.5 min, loop 28 min (18 windows of 1.5 min). The DiT stages peak at 23 GB.

## What is recorded

Raw little-endian float32, shapes in `meta.json`:

| name | shape | what |
|---|---|---|
| `audio/raw` | [48000] | the voice as LoadAudio gives it, 16 kHz |
| `audio/pcm` | [48000] | after pyloudnorm to −23 LUFS |
| `audio/conv` | [512, 149] | wav2vec2's convolutions, before the interpolation to 25 frames a second |
| `audio/feat_proj` | [75, 768] | the feature projection, after the interpolation |
| `audio/enc_in` | [75, 768] | the encoder's input after its layer norm (`hidden_states[0]`) |
| `audio/hidden` | [75, 12, 768] | `hidden_states[1:]`, what the wrapper keeps |
| `text/prompt`, `text/negative` | [512, 4096] | umt5's output, padded to 512; their tokens in `tokens/` |
| `proj/window0` | [9, 5, 12, 768] | the first window's audio, frames −2 … 2 around each frame |
| `proj/out` | [3, 32, 768] | the audio projection on it, its weights in float32 as stored |
| `proj/out_fp8` | [3, 32, 768] | the same with its four weight matrices rounded to fp8 (see below) |
| `dit/x`, `dit/y`, `dit/t` | [16, 3, 8, 12], [20, 3, 8, 12], [1] | the first DiT call: the latent, the mask and conditioning latent, the timestep |
| `dit/context` | [512, 4096] | the text it gets (equal to `text/prompt`) |
| `dit/audio_window` | [9, 5, 12, 768] | the audio window it gets (equal to `proj/window0`) |
| `dit/audio` | [3, 32, 768] | the tokens its projection makes (equal to `proj/out_fp8`) |
| `dit/out` | [16, 3, 8, 12] | its output, with the LoRA |
| `dit/patch`, `dit/text`, `dit/tproj` | | the patch, text and time embeddings |
| `dit/b0_self`, `b0_cross`, `b0_norm_x`, `b0_audio`, `b0_ffn` | [72, 5120] | inside block 0: the attentions' outputs, `norm_x`, the audio attention's output before `audio_scale`, the FFN |
| `dit/block{0,1,20,39}`, `dit/head` | [72, 5120], [72, 64] | blocks' outputs, the head's |
| `dit/cond_image`, `loop/cond_image` | [3, 1, 64, 96] | the start image as the loop gets it, in [−1, 1] |
| `loop/noise_init` | [16, 3, 8, 12] | the sampler's draw before the loop, which the loop never uses |
| `loop/noise_w{n}` | [16, 3, 8, 12] | each window's noise, the only other draws from the seed |
| `loop/w{n}/cond_video` | [3, 9, 64, 96] | the video encoded into `y`: the condition frames, zeros after |
| `loop/w{n}/motion` | [16, 1, 8, 12], then [16, 2, 8, 12] | the latent of the condition frames (the start image, then the last 5 frames), put over the first latent frames |
| `loop/w{n}/y` | [20, 3, 8, 12] | the mask and conditioning latent the DiT gets |
| `loop/w{n}/audio` | [3, 32, 768] | the window's audio tokens |
| `loop/w{n}/call{s}/{x,t,out}` | | every DiT call |
| `loop/latent_w{n}` | [16, 3, 8, 12] | each window's latent once sampled |
| `loop/frames` | [77, 64, 96, 3] | the video, in [0, 1] as WanVideoPassImagesFromSamples gives it |

## What the wrapper does that is worth knowing

- With fp8 quantization its `load_weights` keeps in float32 only the
  parameters its `params_to_keep` names, and `audio_proj` is not among them:
  the audio projection's weight matrices (stored in F32) are rounded to
  `float8_e4m3fn` without a scale. Its biases and its norm are not. The DiT
  gets `proj/out_fp8`, 1.6 % RMS away from `proj/out`.
- The voice is 75 frames. Windows start every 9 − 5 = 4 frames, and the loop
  stops when a window reaches the end: 18 windows, the last of which runs past
  the voice by 2 frames. The features are then padded with the last
  `77 − 75 + 3 = 5` frames of `encoded_silence.safetensors`. The video is
  `9 + 17 × 4 = 77` frames, two more than the voice.
- In `infinitetalk` mode the motion frames are not noised: their latent
  simply replaces the first latent frames before each call and after each
  step. The first window's condition is the start image alone.
- Euler at shift 11 over 2 steps calls the DiT at t = 1000 then 108.04.
  Window 0's first call is the one the `dit` stage records (equal to
  `loop/w0/call0`).
