# Stable Video Infinity (SVI 2.0 Pro) for wan/: notes before implementing

Why: going on from a video by feeding Wan 2.2 I2V the last 9 or 17 frames
as known (what `Request.Context` does today) makes the model restart its
motion after them: a jump of 6.8 to 9.1 levels of mean frame difference at
the join, against 2 to 3 elsewhere, a "stop and go" the eye sees. Wan 2.2
I2V was trained from one start frame. SVI's LoRAs were trained to go on.

Read on 2026-12-02 from the official repository, branch `svi_wan22`, commit
`7dac0f9` (`diffsynth/pipelines/wan_video_svi_pro.py`,
`inference_svi_2.0_pro.py`, `docs/svi/svi_2.0_pro.md`), and community pages.
What was not verified is marked so.

## The conditioning (the 20 channels beside the noise)

```python
total_latents = (num_frames - 1) // 4 + 1          # 81 frames -> 21
if is_first_clip:
    y = concat([anchor_latent, zeros(total_latents - 1)])
else:
    motion_latent = prev_last_latent[:, -num_motion_latent:]
    y = concat([anchor_latent, motion_latent, zeros(total_latents - 1 - num_motion_latent)])
msk = ones(1, num_frames, h, w); msk[:, 1:] = 0     # only frame 0 known
# folded to 4 channels × 21 latent frames as WanImageToVideo's
y = concat([msk, y])
```

- **Anchor**: the first frame of the whole video, VAE-encoded, latent frame
  0, mask 1, in every clip.
- **Motion latent**: the previous clip's last latent frame(s), taken from the
  final denoised latent before decoding: no decode, no re-encode. One by
  default (`num_motion_latent=1`); community tries of 2 or 3, mixed.
- **Mask marks only the anchor known.** The motion latent is given as
  conditioning but marked to generate.
- **Padding is zero latents**, not VAE-encoded grey frames (what golem and
  WanImageToVideo do today). Unverified: whether zeros are taken before or
  after the Wan21 latent normalisation (KJNodes' `WanImageToVideoSVIPro`
  reportedly passes them through `process_out`; DiffSynth's are raw zeros in
  its own latent space). To settle by reading KJNodes' code.

## Stitching

Each clip is 81 frames; every clip after the first drops its first 5
(`num_overlap_frame=5`) and adds 76. Seeds differ per clip (`i * 42`). A
prompt per clip. The same negative throughout.

## Weights and settings

- `vita-video-gen/svi-model` on Hugging Face, `version-2.0/`:
  `SVI_Wan2.2-I2V-A14B_{high,low}_noise_lora_v2.0_pro.safetensors`, strength
  1 on each expert. Kijai repacks them in `Kijai/WanVideo_comfy`,
  `LoRAs/Stable-Video-Infinity/v2.0` (names unverified).
- Official: 50 steps, cfg 4, shift 5, the switch at timestep 875, Wan 2.1 VAE,
  832 × 480 (sic, height 832 width 480 in their command), 15 fps.
- **lightx2v conflicts with SVI** (branch README; details in
  `docs/svi/comfyui.md`, not read). Community: lightx2v at about 0.6, ~10
  steps, cfg 3.5 high / 4 low. To measure here: 4 steps at full lightx2v may
  not hold.

## What golem needs

1. Keep the final latent of a clip (before `latentOut`) with the MP4, or give
   the API a way to hand it back: the page re-extracts frames today.
2. A conditioning mode: anchor latent at 0 (mask 1), motion latents next
   (mask 0), zero latents after, instead of encoding a video of context
   frames and grey.
3. The SVI LoRAs as a pair on top of lightx2v (golem already stacks pairs,
   with rank padding and bias/norm diffs).
4. The page: store `<video>.latent` beside each MP4, send it back on
   Prolonger; seed changed per clip.
