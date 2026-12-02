# ref/wan: Wan 2.2 I2V 14B as ComfyUI runs it

The reference is ComfyUI itself (the worktree `/mnt/data/dev/ComfyUI-flux3`
at origin/master, sharing the main checkout's `.venv`), driven through its own
nodes in-process, on the CPU in float32 (`--cpu`): ComfyUI on this card with
these files is not what anyone can wait on, and the CPU is the arithmetic
without the card's rounding.

| file | under `models/` |
|---|---|
| `wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors` | `diffusion_models/` |
| `wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors` | `diffusion_models/` |
| `wan2.2_i2v_lightx2v_4steps_lora_v1_{high,low}_noise.safetensors` | `loras/` |
| `umt5_xxl_fp8_e4m3fn_scaled.safetensors` | `text_encoders/` |
| `wan_2.1_vae.safetensors` | `vae/` |

They are the files of ComfyUI's "Image to Video (Wan 2.2)" template
(`blueprints/Image to Video (Wan 2.2).json`), whose defaults golem keeps:
640 × 640, 81 frames at 16 a second, shift 5, euler over the simple
schedule, four steps with the LoRAs and no guidance, the high-noise expert
for the first two.

## Recording

One stage a process (two 14B experts do not fit in 31 GB together), each in a
memory scope so that a runaway Python cannot take the machine down, in this
order:

```sh
for s in text vae i2v_high i2v_low dit_high dit_low; do
  systemd-run --user --scope -q -p MemoryMax=26G -p MemorySwapMax=8G \
    /mnt/data/dev/ComfyUI/.venv/bin/python ref/wan/dump.py \
      /mnt/data/dev/ComfyUI-flux3 testdata/wan $s
done
```

About ten minutes in all. `testdata/wan` is a link to
`/mnt/data/golem-testdata/wan` (220 MB). The clip is tiny on purpose: 96 × 64,
9 frames, seed 7, the start image `assets/krea2-golem.jpg`. The LoRAs are
put on through ComfyUI's bypass loader, whose arithmetic is the one without
rounding the change into the fp8 weights (see `krea2/lora.go`).
