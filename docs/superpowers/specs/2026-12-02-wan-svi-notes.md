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
  WanImageToVideo do today), zeros in the model's normalised latent space.
  Verified (KJNodes `nodes/nodes.py`, `WanImageToVideoSVIPro.execute`, read
  2026-12-02): the padding is `Wan21().process_out(zeros)`, raw latents equal
  to the mean, and ComfyUI's `WAN21.concat_cond` runs `process_latent_in` on
  `concat_latent_image`, which turns them back into 0. The anchor is the
  start image encoded alone (one latent frame), the motion
  `prev_samples[:, :, -motion_latent_count:]`, the mask
  `ones(1, 1, T, H, W)` with frame 0 at 0, which `concat_cond` inverts: 1
  (known) on latent frame 0 only. Same as DiffSynth.

## Stitching

Each clip is 81 frames; every clip after the first drops its first 5
(`num_overlap_frame=5`) and adds 76. Seeds differ per clip (`i * 42`). A
prompt per clip. The same negative throughout.

## Weights and settings

- `vita-video-gen/svi-model` (now `epfl-vita/svi-model`) on Hugging Face, `version-2.0/`:
  `SVI_Wan2.2-I2V-A14B_{high,low}_noise_lora_v2.0_pro.safetensors`, strength
  1 on each expert. Kijai repacks them in `Kijai/WanVideo_comfy`,
  `LoRAs/Stable-Video-Infinity/v2.0` (names unverified).
- Official: 50 steps, cfg 4, shift 5, the switch at timestep 875, Wan 2.1 VAE,
  832 × 480 (sic, height 832 width 480 in their command), 15 fps.
- **lightx2v conflicts with SVI**. `docs/svi/comfyui.md` (read 2026-12-02):
  at 1.0, lightx2v gives "clearly worse dynamics and text-following", and
  the reference frame can reappear; their best setting is 0.5 on the
  high-noise expert (large motions) and 1.0 on the low; 0.6 moves less than
  0.5. Their 2.0 workflow (`comfyui_workflow/SVI-Wan22-1210-4-Clips.json`,
  WanVideoWrapper) uses 6 steps, cfg 1.5 to 2, shift 8, dpm++_sde, the
  high/low switch at step 3 of 6. For 2.0 Pro they only say the earlier
  workflows do not apply. Measured here: see the README of wan/.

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

## Loading the LoRAs

The Pro LoRAs are PEFT's: `blocks.N.<product>.lora_{A,B}.default.weight`,
rank 128, bf16, no alpha (a scale of 1). ComfyUI reads the `.default`
names, but its key map for Wan wants `diffusion_model.` in front: without
it, it warns "lora key not loaded" for every one and runs without them.
