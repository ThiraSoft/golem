"""Records what ComfyUI does with Wan 2.2 I2V 14B, for wan/'s tests.

Drives ComfyUI's own nodes, on the CPU, on the files its Wan 2.2 image to
video template loads (ComfyUI/blueprints/Image to Video (Wan 2.2).json):

- diffusion_models/wan2.2_i2v_{high,low}_noise_14B_fp8_scaled.safetensors
- loras/wan2.2_i2v_lightx2v_4steps_lora_v1_{high,low}_noise.safetensors
- text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors
- vae/wan_2.1_vae.safetensors

and writes what goes in and out of every stage as raw little-endian float32,
with meta.json giving each file's shape.

    systemd-run --user --scope -q -p MemoryMax=26G -p MemorySwapMax=8G \\
      /mnt/data/dev/ComfyUI/.venv/bin/python ref/wan/dump.py \\
        /mnt/data/dev/ComfyUI-flux3 testdata/wan STAGE

One stage a process: two 14B experts do not fit in this machine's memory
together. Stages, in the order they depend on each other:

- text: the prompt and the template's negative, tokens and encoder output
- vae: the conditioning video of the tiny clip encoded; a 17-frame clip
  encoded and decoded
- i2v_high: the tiny clip's first two steps on the high-noise expert with
  its LoRA in bypass, every DiT call's inputs and output, the latent after
- i2v_low: the last two steps on the low-noise expert, the latent, the frames
- dit_high, dit_low: one call of each expert without LoRA on the inputs
  i2v recorded, with waypoints inside
- svi_high, svi_low: a second tiny clip going on from i2v's, the way
  Stable Video Infinity 2.0 Pro makes it (KJNodes' WanImageToVideoSVIPro,
  its code copied below): the start image's latent as the anchor, i2v's last
  latent frame as the motion, zeros after; lightx2v at 0.5 on the high
  expert and 1 on the low, SVI's LoRAs at 1, all through the bypass loader;
  seed 8. Every call, the latents, the frames.
"""

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COMFY = sys.argv[1]
OUT = os.path.abspath(sys.argv[2])
STAGE = sys.argv[3]
sys.path.insert(0, COMFY)
os.chdir(COMFY)
sys.argv = [sys.argv[0], "--cpu", "--disable-mmap", "--deterministic", "--fp32-vae", "--fp32-text-enc"]

import torch  # noqa: E402
import comfy.options  # noqa: E402
comfy.options.enable_args_parsing()
import nodes  # noqa: E402
import comfy.sample  # noqa: E402
import comfy.samplers  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.model_management  # noqa: E402
import comfy.utils  # noqa: E402
from comfy_extras.nodes_wan import WanImageToVideo  # noqa: E402
from comfy_extras.nodes_model_advanced import ModelSamplingSD3  # noqa: E402

torch.set_num_threads(os.cpu_count())

HIGH = "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors"
LOW = "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"
LORA_HIGH = "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors"
LORA_LOW = "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors"
SVI_HIGH = "SVI_Wan2.2-I2V-A14B_high_noise_lora_v2.0_pro.safetensors"
SVI_LOW = "SVI_Wan2.2-I2V-A14B_low_noise_lora_v2.0_pro.safetensors"
SVI_SEED = 8
CLIP = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
VAE = "wan_2.1_vae.safetensors"
SHIFT = 5.0
PROMPT = "a clay golem reading a book at a desk turns a page and looks up, camera slowly pushes in"
# The template's negative prompt, as its CLIPTextEncode node holds it.
NEGATIVE = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
            "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，"
            "手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")
# The tiny clip every pipeline stage records: 9 frames (3 latent frames) of
# 96 x 64, 4 steps, cfg 1, euler/simple, the switch after step 2.
WIDTH, HEIGHT, LENGTH, STEPS, SWITCH, SEED = 96, 64, 9, 4, 2, 7
IMAGE = os.path.join(ROOT, "assets/krea2-golem.jpg")

meta = {}


def save(rel, t):
    path = os.path.join(OUT, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    a = t.detach().float().cpu().contiguous().numpy()
    a.tofile(path)
    meta[rel] = list(a.shape)


def load_arr(rel):
    with open(os.path.join(OUT, "meta.json")) as f:
        shape = json.load(f)[rel]
    return torch.from_numpy(np.fromfile(os.path.join(OUT, rel), dtype=np.float32).reshape(shape))


def write_meta():
    path = os.path.join(OUT, "meta.json")
    old = {}
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
    old.update(meta)
    with open(path, "w") as f:
        json.dump(old, f, indent=1, sort_keys=True)


def first(x):
    return x[0] if isinstance(x, (tuple, list)) else x


def start_image():
    from PIL import Image
    img = Image.open(IMAGE).convert("RGB")
    return torch.from_numpy(np.asarray(img).astype(np.float32) / 255.0)[None]


def stage_text():
    clip = nodes.CLIPLoader().load_clip(CLIP, "wan", "default")[0]
    tm = clip.cond_stage_model.umt5xxl.transformer
    print("text encoder dtype", next(tm.parameters()).dtype)
    for name, text in (("prompt", PROMPT), ("negative", NEGATIVE), ("empty", "")):
        toks = clip.tokenize(text)["umt5xxl"]
        ids = [int(t[0]) for t in toks[0]]
        rec = {}
        hooks = []
        enc = tm.encoder
        hooks.append(tm.shared.register_forward_hook(lambda m, i, o: rec.__setitem__("embed", o.clone())))
        for n in (0, 1, 12, 23):
            hooks.append(enc.block[n].register_forward_hook(
                lambda m, i, o, n=n: rec.__setitem__("layer%d" % n, first(o).clone())))
        cond = clip.encode_from_tokens_scheduled(clip.tokenize(text))
        for h in hooks:
            h.remove()
        os.makedirs(os.path.join(OUT, "tokens"), exist_ok=True)
        with open(os.path.join(OUT, "tokens", name + ".json"), "w") as f:
            json.dump({"text": text, "ids": ids}, f, ensure_ascii=False)
        for k, v in rec.items():
            save("text/%s/%s" % (name, k), v[0])
        save("text/%s/cond" % name, cond[0][0][0])
        print("text", name, len(ids), "cond", tuple(cond[0][0].shape))


def wave_clip(frames, h, w):
    """A synthetic clip: moving colour gradients, values in [0, 1]."""
    t = torch.arange(frames, dtype=torch.float32)[:, None, None]
    y = torch.linspace(0, 1, h)[None, :, None]
    x = torch.linspace(0, 1, w)[None, None, :]
    r = (0.5 + 0.5 * torch.sin(6.0 * x + 0.4 * t + 0.0 * y))
    g = 0.5 + 0.5 * torch.cos(5.0 * y - 0.3 * t + 2.0 * x)
    b = 0.5 + 0.5 * torch.sin(3.0 * (x + y) + 0.5 * t)
    return torch.stack([r, g, b], dim=-1)


def stage_vae():
    vae = nodes.VAELoader().load_vae(VAE)[0]
    print("vae dtype", vae.vae_dtype)
    # The tiny clip's conditioning video, as WanImageToVideo builds it.
    img = comfy.utils.common_upscale(start_image().movedim(-1, 1), WIDTH, HEIGHT, "bilinear", "center").movedim(1, -1)
    video = torch.ones((LENGTH, HEIGHT, WIDTH, 3)) * 0.5
    video[:1] = img
    save("vae/cond_video", video)
    lat = vae.encode(video)
    save("vae/cond_latent", lat[0])
    # A clip with motion, encoded then decoded: the time axis is the point.
    clip = wave_clip(17, 48, 64)
    save("vae/wave_video", clip)
    lat = vae.encode(clip)
    save("vae/wave_latent", lat[0])
    rec = {}
    dec = vae.first_stage_model.decoder
    hooks = [dec.conv1.register_forward_hook(lambda m, i, o: rec.setdefault("conv1", []).append(o.clone())),
             dec.middle.register_forward_hook(lambda m, i, o: rec.setdefault("middle", []).append(o.clone()))]
    frames = vae.decode(lat)
    for h in hooks:
        h.remove()
    for k, v in rec.items():
        save("vae/wave_dec_%s" % k, torch.cat(v, 2)[0])
    save("vae/wave_frames", frames.reshape(-1, *frames.shape[-3:]))
    print("vae", tuple(lat.shape), tuple(frames.shape))


def conditioning():
    """The tiny clip's positive conditioning, from the recorded text and VAE stages."""
    cond = load_arr("text/prompt/cond")[None]
    vae = nodes.VAELoader().load_vae(VAE)[0]
    pos = [[cond, {}]]
    neg = [[load_arr("text/negative/cond")[None], {}]]
    pos, neg, latent = WanImageToVideo.execute(pos, neg, vae, WIDTH, HEIGHT, LENGTH, 1, start_image=start_image()).args
    return pos, neg, latent


def expert(name, lora, *more):
    """The expert with LoRAs in bypass: lora at 1, then more as (file, strength).

    ComfyUI's bypass loader keeps only the last LoRA put on a product when
    two are put on one after the other (measured: lightx2v then SVI gives
    SVI's answer alone), so several are first made one, their A's stacked
    and their B's side by side times strength · alpha / rank, an alpha
    equal to the rank of the whole: the same change, which is what golem's
    Combine does."""
    unet = nodes.UNETLoader().load_unet(name, "default")[0]
    unet = ModelSamplingSD3().patch(unet, SHIFT)[0]
    loras = ([(lora, 1.0)] if lora else []) + list(more)
    if not loras:
        return unet
    parts = {}
    for f, strength in loras:
        l = comfy.utils.load_torch_file(os.path.join(COMFY, "models/loras", f), safe_load=True)
        found = {}
        for k, v in l.items():
            k = k.removeprefix("diffusion_model.").replace(".default.weight", ".weight")
            for suf, slot in ((".lora_down.weight", "a"), (".lora_A.weight", "a"), (".lora_up.weight", "b"),
                              (".lora_B.weight", "b"), (".alpha", "alpha")):
                if k.endswith(suf):
                    found.setdefault(k[:-len(suf)], {})[slot] = v
                    break
            else:
                raise SystemExit("dump.py: %s in %s is not read" % (k, f))
        for base, d in found.items():
            r = d["a"].shape[0]
            scale = float(d["alpha"]) / r if "alpha" in d else 1.0
            parts.setdefault(base, []).append((d["a"].float(), d["b"].float() * strength * scale))
    # SVI's are named from the blocks: ComfyUI's map for Wan wants
    # "diffusion_model." in front, or it loads none of them.
    one = {}
    for base, ps in parts.items():
        a = torch.cat([p[0] for p in ps], 0)
        one["diffusion_model.%s.lora_down.weight" % base] = a
        one["diffusion_model.%s.lora_up.weight" % base] = torch.cat([p[1] for p in ps], 1)
        one["diffusion_model.%s.alpha" % base] = torch.tensor(float(a.shape[0]))
    return comfy.sd.load_bypass_lora_for_models(unet, None, one, 1.0, 0)[0]


def record_calls(unet, tag):
    dm = unet.model.diffusion_model
    calls = []

    def pre(m, args, kwargs):
        names = ["x", "timestep", "context"]
        got = dict(zip(names, args))
        got.update({k: v for k, v in kwargs.items() if k in names})
        x, t, ctx = got["x"], got["timestep"], got["context"]
        calls.append({"x": x.clone(), "t": t.clone(), "ctx": ctx.clone()})

    def post(m, args, kwargs, out):
        calls[-1]["out"] = out.clone()

    return calls, [dm.register_forward_pre_hook(pre, with_kwargs=True),
                   dm.register_forward_hook(post, with_kwargs=True)]


def stage_i2v(which):
    pos, neg, latent = conditioning()
    if which == "high":
        save("i2v/concat_latent", pos[0][1]["concat_latent_image"][0])
        save("i2v/concat_mask", pos[0][1]["concat_mask"][0])
        ms = expert(HIGH, LORA_HIGH)
        sig = comfy.samplers.calculate_sigmas(ms.get_model_object("model_sampling"), "simple", STEPS)
        save("i2v/sigmas", sig)
        noise = comfy.sample.prepare_noise(latent["samples"], SEED, None)
        save("i2v/noise", noise[0])
        start, last, lat_in, disable = 0, SWITCH, latent["samples"], False
    else:
        ms = expert(LOW, LORA_LOW)
        lat_in = load_arr("i2v/latent_high")[None]
        noise = torch.zeros_like(lat_in)
        start, last, disable = SWITCH, STEPS, True
    print("unet dtype", ms.model.get_dtype(), "manual cast", ms.model.manual_cast_dtype)
    calls, hooks = record_calls(ms, which)
    steps = []

    def cb(step, x0, x, total):
        steps.append(x.clone())

    out = comfy.sample.sample(ms, noise, STEPS, 1.0, "euler", "simple", pos, neg, lat_in,
                              denoise=1.0, disable_noise=disable, start_step=start, last_step=last,
                              force_full_denoise=(which == "low"), noise_mask=None, callback=cb,
                              disable_pbar=True, seed=SEED)
    for h in hooks:
        h.remove()
    for i, c in enumerate(calls):
        for k, v in c.items():
            save("i2v/%s/call%d/%s" % (which, i, k), v[0] if v.ndim > 1 else v)
    save("i2v/latent_%s" % which, out[0])
    if which == "low":
        vae = nodes.VAELoader().load_vae(VAE)[0]
        frames = vae.decode(out)
        save("i2v/frames", frames.reshape(-1, *frames.shape[-3:]))
    print("i2v", which, len(calls), "calls", tuple(out.shape))


def svi_conditioning():
    """KJNodes' WanImageToVideoSVIPro.execute (nodes/nodes.py), length 9, one
    motion latent: the anchor the start image alone through the VAE, the
    motion i2v's last latent frame, the padding process_out of zeros, the
    mask 0 (known, once ComfyUI inverts it) on latent frame 0 only."""
    import comfy.latent_formats
    vae = nodes.VAELoader().load_vae(VAE)[0]
    img = comfy.utils.common_upscale(start_image().movedim(-1, 1), WIDTH, HEIGHT, "bilinear", "center").movedim(1, -1)
    anchor_latent = vae.encode(img[:1])
    prev = load_arr("i2v/latent_low")[None]
    motion_latent_count = 1
    B, C, T, H, W = anchor_latent.shape
    total_latents = (LENGTH - 1) // 4 + 1
    empty_latent = torch.zeros([B, 16, total_latents, H, W])
    motion_latent = prev[:, :, -motion_latent_count:].clone()
    padding_size = total_latents - anchor_latent.shape[2] - motion_latent.shape[2]
    image_cond_latent = torch.cat([anchor_latent, motion_latent], dim=2)
    padding = torch.zeros(1, C, padding_size, H, W, dtype=anchor_latent.dtype)
    padding = comfy.latent_formats.Wan21().process_out(padding)
    image_cond_latent = torch.cat([image_cond_latent, padding], dim=2)
    mask = torch.ones((1, 1, total_latents, H, W), dtype=anchor_latent.dtype)
    mask[:, :, :1] = 0.0
    import node_helpers
    pos = [[load_arr("text/prompt/cond")[None], {}]]
    neg = [[load_arr("text/negative/cond")[None], {}]]
    pos = node_helpers.conditioning_set_values(pos, {"concat_latent_image": image_cond_latent, "concat_mask": mask})
    neg = node_helpers.conditioning_set_values(neg, {"concat_latent_image": image_cond_latent, "concat_mask": mask})
    return pos, neg, {"samples": empty_latent}, anchor_latent


def stage_svi(which):
    pos, neg, latent, anchor = svi_conditioning()
    if which == "high":
        save("svi/anchor", anchor[0])
        ms = expert(HIGH, None, (LORA_HIGH, 0.5), (SVI_HIGH, 1.0))
        noise = comfy.sample.prepare_noise(latent["samples"], SVI_SEED, None)
        start, last, lat_in, disable = 0, SWITCH, latent["samples"], False
    else:
        ms = expert(LOW, None, (LORA_LOW, 1.0), (SVI_LOW, 1.0))
        lat_in = load_arr("svi/latent_high")[None]
        noise = torch.zeros_like(lat_in)
        start, last, disable = SWITCH, STEPS, True
    calls, hooks = record_calls(ms, which)
    out = comfy.sample.sample(ms, noise, STEPS, 1.0, "euler", "simple", pos, neg, lat_in,
                              denoise=1.0, disable_noise=disable, start_step=start, last_step=last,
                              force_full_denoise=(which == "low"), noise_mask=None,
                              disable_pbar=True, seed=SVI_SEED)
    for h in hooks:
        h.remove()
    for i, c in enumerate(calls):
        for k, v in c.items():
            save("svi/%s/call%d/%s" % (which, i, k), v[0] if v.ndim > 1 else v)
    save("svi/latent_%s" % which, out[0])
    if which == "low":
        vae = nodes.VAELoader().load_vae(VAE)[0]
        frames = vae.decode(out)
        save("svi/frames", frames.reshape(-1, *frames.shape[-3:]))
    print("svi", which, len(calls), "calls", tuple(out.shape))


def stage_dit(which):
    ms = expert(HIGH if which == "high" else LOW, None)
    comfy.model_management.load_models_gpu([ms])
    dm = ms.model.diffusion_model
    x = load_arr("i2v/%s/call0/x" % which)[None]
    t = load_arr("i2v/%s/call0/t" % which)
    ctx = load_arr("i2v/%s/call0/ctx" % which)[None]
    rec = {}

    def hook(name):
        return lambda m, i, o: rec.__setitem__(name, first(o).clone())

    b0 = dm.blocks[0]
    hooks = [dm.patch_embedding.register_forward_hook(hook("patch")),
             dm.text_embedding.register_forward_hook(hook("text")),
             dm.time_embedding.register_forward_hook(hook("time")),
             dm.time_projection.register_forward_hook(hook("tproj")),
             b0.self_attn.register_forward_hook(hook("b0_self")),
             b0.cross_attn.register_forward_hook(hook("b0_cross")),
             b0.ffn.register_forward_hook(hook("b0_ffn")),
             dm.head.register_forward_hook(hook("head"))]
    for n in (0, 1, 20, 39):
        hooks.append(dm.blocks[n].register_forward_hook(hook("block%d" % n)))
    with torch.no_grad():
        out = ms.model.apply_model(x[:, :16], t / 1000.0, c_concat=x[:, 16:], c_crossattn=ctx) if False else dm(x, t, ctx)
    for h in hooks:
        h.remove()
    for k, v in rec.items():
        save("dit/%s/%s" % (which, k), v[0])
    save("dit/%s/out" % which, out[0])
    print("dit", which, tuple(out.shape))


if __name__ == "__main__":
    with torch.no_grad():
        if STAGE == "text":
            stage_text()
        elif STAGE == "vae":
            stage_vae()
        elif STAGE in ("i2v_high", "i2v_low"):
            stage_i2v(STAGE[4:])
        elif STAGE in ("svi_high", "svi_low"):
            stage_svi(STAGE[4:])
        elif STAGE in ("dit_high", "dit_low"):
            stage_dit(STAGE[4:])
        else:
            sys.exit("dump.py: unknown stage " + STAGE)
    write_meta()
