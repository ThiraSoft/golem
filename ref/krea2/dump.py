"""Records what ComfyUI does with Krea 2, for krea2/'s tests.

Runs ComfyUI's own nodes on its own three files, the way the mobile front's
build_prompt wires them (LoRA off), and writes what goes in and out of every
stage as raw little-endian float32, with meta.json giving each file's shape.

    /mnt/data/dev/ComfyUI/.venv/bin/python ref/krea2/dump.py \
        /mnt/data/dev/ComfyUI testdata/krea2 [stage ...]

Stages: tokens, sample, accept (default: all three), lora, seeds and img2img. sample also
records one DiT call and one VAE decode with their waypoints. lora draws the
acceptance picture again with the front's LoRA, as LoraLoaderModelOnly applies
it and as the bypass loader does, and one DiT call at 256 × 256 through the
bypass loader, whose arithmetic is the one without rounding to fp8.
img2img starts from a picture of an earlier stage (sample's and accept's
image.png): LoadImage, VAEEncode, KSampler at a denoise of 0.7, VAEDecode,
with the encoder's waypoints at 256 x 256.
"""

import json
import os
import sys

import numpy as np

COMFY, OUT = sys.argv[1], os.path.abspath(sys.argv[2])
STAGES = sys.argv[3:] or ["tokens", "sample", "accept"]
sys.path.insert(0, COMFY)
os.chdir(COMFY)
# The flags start.sh runs ComfyUI with: they choose the dtypes and the attention.
sys.argv = [sys.argv[0], "--use-split-cross-attention", "--fp16-text-enc", "--fp16-vae",
            "--disable-mmap", "--reserve-vram", "1.5", "--deterministic"]

import torch  # noqa: E402

import comfy.options  # noqa: E402
comfy.options.enable_args_parsing()
import folder_paths  # noqa: E402,F401
import nodes  # noqa: E402
import comfy.k_diffusion.sampling as kds  # noqa: E402
import comfy.sample  # noqa: E402
import comfy.samplers  # noqa: E402

UNET = "krea2_turbo_fp8.safetensors"
CLIP = "qwen3vl_4b_fp8_scaled.safetensors"
VAE = "qwen_image_vae.safetensors"
# The LoRA of the lora and seeds stages, a file in ComfyUI's models/loras.
LORA = os.environ.get("GOLEM_KREA2_LORA", "")
NEGATIVE = "(ugly, anime, text, watermark, label, worst,sketch,censor, cg, cgi, rendered, 3d :1.0)"
PROMPTS = {
    "short": "a cat",
    "portrait": "portrait of a young woman with silver hair, gothic dress, facing the camera, plain grey background, soft light",
    "weighted": "a (red:1.3) cat on a ((wooden)) table, \\(film grain\\)",
}

meta = {}


def save(rel, t):
    path = os.path.join(OUT, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    a = t.detach().float().cpu().contiguous().numpy()
    a.tofile(path)
    meta[rel] = list(a.shape)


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


def load():
    unet = nodes.UNETLoader().load_unet(UNET, "default")[0]
    clip = nodes.CLIPLoader().load_clip(CLIP, "krea2", "default")[0]
    vae = nodes.VAELoader().load_vae(VAE)[0]
    return unet, clip, vae


def text_model(clip):
    return clip.cond_stage_model.qwen3vl_4b.transformer.model


def stage_tokens(clip):
    tm = text_model(clip)
    for name, text in PROMPTS.items():
        toks = clip.tokenize(text)["qwen3vl_4b"]
        ids = [int(t[0]) for t in toks[0]]
        weights = [float(t[1]) for t in toks[0]]
        rec = {}
        hooks = [tm.embed_tokens.register_forward_hook(lambda m, i, o: rec.__setitem__("embed", o.clone()))]
        for n in (0, 1, 17, 34):
            hooks.append(tm.layers[n].register_forward_hook(
                lambda m, i, o, n=n: rec.__setitem__("layer%d" % n, first(o).clone())))
        cond = clip.encode_from_tokens_scheduled(clip.tokenize(text))
        for h in hooks:
            h.remove()
        os.makedirs(os.path.join(OUT, "tokens"), exist_ok=True)
        with open(os.path.join(OUT, "tokens", name + ".json"), "w") as f:
            json.dump({"text": text, "ids": ids, "weights": weights}, f)
        for k, v in rec.items():
            save("encoder/%s/%s" % (name, k), v[0])
        save("encoder/%s/cond" % name, cond[0][0][0])
        print("tokens", name, len(ids), "cond", tuple(cond[0][0].shape))


def dit_hooks(unet, rec):
    dm = unet.model.diffusion_model
    hooks = []

    def pre(m, args, kwargs):
        if "in" not in rec:
            names = ["x", "timesteps", "context"]
            got = dict(zip(names, args))
            got.update({k: v for k, v in kwargs.items() if k in names})
            rec["in"] = tuple(got[n].clone() for n in names)
    hooks.append(dm.register_forward_pre_hook(pre, with_kwargs=True))

    def grab(name, fn=first):
        def h(m, i, o):
            if name not in rec:
                rec[name] = fn(o).clone()
        return h
    hooks.append(dm.first.register_forward_hook(grab("first")))
    hooks.append(dm.tproj.register_forward_hook(grab("tvec")))
    hooks.append(dm.tmlp.register_forward_hook(grab("tmlp")))
    hooks.append(dm.txtfusion.register_forward_hook(grab("txtfusion")))
    hooks.append(dm.txtmlp.register_forward_hook(grab("txtmlp")))
    hooks.append(dm.blocks[0].register_forward_hook(grab("block0")))
    hooks.append(dm.blocks[1].register_forward_hook(grab("block1")))
    hooks.append(dm.blocks[27].register_forward_hook(grab("block27")))
    hooks.append(dm.last.register_forward_hook(grab("last")))
    hooks.append(dm.register_forward_hook(grab("out")))
    return hooks


def vae_hooks(vae, rec):
    fm = vae.first_stage_model
    dec = fm.decoder
    hooks = []

    def grab(name):
        def h(m, i, o):
            if name not in rec:
                rec[name] = first(o).clone()
        return h

    def pre(m, args):
        if "z" not in rec:
            rec["z"] = args[0].clone()
    hooks.append(fm.conv2.register_forward_pre_hook(pre))
    hooks.append(fm.conv2.register_forward_hook(grab("conv2")))
    hooks.append(dec.conv1.register_forward_hook(grab("conv1")))
    for i, m in enumerate(dec.middle):
        hooks.append(m.register_forward_hook(grab("middle%d" % i)))
    for i, m in enumerate(dec.upsamples):
        hooks.append(m.register_forward_hook(grab("up%02d" % i)))
    hooks.append(dec.head.register_forward_hook(grab("head")))
    return hooks


def encoder_hooks(vae, rec):
    fm = vae.first_stage_model
    enc = fm.encoder
    hooks = []

    def grab(name):
        def h(m, i, o):
            if name not in rec:
                rec[name] = first(o).clone()
        return h

    def pre(m, args, kwargs):
        if "x" not in rec:
            rec["x"] = args[0].clone()
    hooks.append(enc.register_forward_pre_hook(pre, with_kwargs=True))
    hooks.append(enc.conv1.register_forward_hook(grab("conv1")))
    for i, m in enumerate(enc.downsamples):
        hooks.append(m.register_forward_hook(grab("down%02d" % i)))
    for i, m in enumerate(enc.middle):
        hooks.append(m.register_forward_hook(grab("middle%d" % i)))
    hooks.append(enc.head.register_forward_hook(grab("head")))
    hooks.append(fm.conv1.register_forward_hook(grab("out")))
    return hooks


def load_image(path):
    """What LoadImage makes of a picture: RGB in [0, 1], 1 x H x W x 3."""
    from PIL import Image, ImageOps
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return torch.from_numpy(np.array(img).astype(np.float32) / 255.0)[None,]


def run(unet, clip, vae, prompt, width, height, steps, cfg, seed, tag, waypoints, dit="dit", extra=None, start=None, denoise=1.0):
    rec = {"steps": [], "noise": []}
    pos = nodes.CLIPTextEncode().encode(clip, prompt)[0]
    neg = nodes.CLIPTextEncode().encode(clip, NEGATIVE)[0]
    erec = {}
    if start is None:
        latent = nodes.EmptyLatentImage().generate(width, height, 1)[0]
    else:
        pixels = load_image(start)
        hooks = encoder_hooks(vae, erec) if waypoints else []
        try:
            latent = nodes.VAEEncode().encode(vae, pixels)[0]
        finally:
            for h in hooks:
                h.remove()
        save(tag + "/pixels", pixels[0])
        save(tag + "/encoded", latent["samples"])
        for k, v in erec.items():
            save(tag + "/enc/" + k, v)
    save(tag + "/cond", pos[0][0][0])

    real_prepare = comfy.sample.prepare_noise

    def prepare(latent_image, seed, noise_inds=None):
        n = real_prepare(latent_image, seed, noise_inds)
        rec["init"] = n.clone()
        return n
    comfy.sample.prepare_noise = prepare

    real_default = kds.default_noise_sampler

    def default(x, seed=None):
        f = real_default(x, seed=seed)

        def g(s, sn):
            n = f(s, sn)
            rec["noise"].append(n.clone())
            return n
        return g
    kds.default_noise_sampler = default

    real_er_sde = kds.sample_er_sde

    def er_sde(model, x, sigmas, *a, **k):
        rec["sigmas"] = sigmas.clone()
        return real_er_sde(model, x, sigmas, *a, **k)
    kds.sample_er_sde = er_sde

    def cb(step, x0, x, total):
        rec["steps"].append((x.clone(), x0.clone()))

    hooks = []
    drec, vrec = {}, {}
    if waypoints and start is None:
        hooks += dit_hooks(unet, drec)
        hooks += vae_hooks(vae, vrec)
    try:
        import latent_preview
        real_cb = latent_preview.prepare_callback

        def prep_cb(model, steps, x0_output_dict=None):
            return lambda step, x0, x, total: cb(step, x0, x, total)
        latent_preview.prepare_callback = prep_cb
        samples = nodes.common_ksampler(unet, seed, steps, cfg, "er_sde", "simple", pos, neg, latent,
                                       denoise=denoise)[0]
        latent_preview.prepare_callback = real_cb
        image = nodes.VAEDecode().decode(vae, samples)[0]
    finally:
        comfy.sample.prepare_noise = real_prepare
        kds.default_noise_sampler = real_default
        kds.sample_er_sde = real_er_sde
        for h in hooks:
            h.remove()


    # The sigmas the sampler was handed: with a denoise below 1, the tail of
    # a longer schedule.
    save(tag + "/sigmas", rec["sigmas"])
    save(tag + "/init", rec["init"])
    for i, (x, x0) in enumerate(rec["steps"]):
        save(tag + "/x%d" % i, x)
        save(tag + "/denoised%d" % i, x0)
    for i, n in enumerate(rec["noise"]):
        save(tag + "/noise%d" % i, n)
    save(tag + "/latent", samples["samples"])
    save(tag + "/image", image[0])
    from PIL import Image
    arr = np.clip(255. * image[0].cpu().numpy(), 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(os.path.join(OUT, tag, "image.png"))
    if waypoints and start is None:
        x, t, c = drec.pop("in")
        save(dit + "/x", x)
        save(dit + "/t", t)
        save(dit + "/context", c)
        for k, v in drec.items():
            save(dit + "/" + k, v)
        if dit == "dit":
            for k, v in vrec.items():
                save("vae/" + k, v)
    req = {"prompt": prompt, "negative": NEGATIVE, "width": width, "height": height,
           "steps": steps, "cfg": cfg, "seed": seed}
    if start is not None:
        import shutil
        shutil.copyfile(start, os.path.join(OUT, tag, "input.png"))
        req.update({"image": "input.png", "denoise": denoise})
    req.update(extra or {})
    with open(os.path.join(OUT, tag, "request.json"), "w") as f:
        json.dump(req, f)
    print(tag, "done", tuple(samples["samples"].shape), "steps", len(rec["steps"]), "noise", len(rec["noise"]))


def lowvram_keys(model):
    """The weights ComfyUI patches as it casts them rather than once in fp8:
    those of the modules it left in system memory."""
    keys = []
    for n, m in model.model.named_modules():
        for f in getattr(m, "weight_function", []) or []:
            if getattr(f, "is_lowvram_patch", False):
                keys.append(f.key)
    return sorted(keys)


def need_lora():
    if not LORA:
        sys.exit("GOLEM_KREA2_LORA names the LoRA, a file in ComfyUI's models/loras")


def stage_lora(unet, clip, vae):
    need_lora()
    import comfy.sd
    import comfy.utils
    lora = comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("loras", LORA), safe_load=True)
    for strength, tag in ((1.0, "lora/fused1"), (0.5, "lora/fused05")):
        m = nodes.LoraLoaderModelOnly().load_lora_model_only(unet, LORA, strength)[0]
        run(m, clip, vae, PROMPTS["portrait"], 768, 1024, 8, 1.0, 42, tag, False,
            extra={"lora": LORA, "lora_strength": strength})
        with open(os.path.join(OUT, tag, "lowvram.json"), "w") as f:
            json.dump(lowvram_keys(m), f, indent=0)
        del m
    m = comfy.sd.load_bypass_lora_for_models(unet, None, lora, 1.0, 0)[0]
    run(m, clip, vae, PROMPTS["portrait"], 768, 1024, 8, 1.0, 42, "lora/bypass1", False,
        extra={"lora": LORA, "lora_strength": 1.0})
    run(m, clip, vae, PROMPTS["short"], 256, 256, 8, 1.0, 7, "lora/sample", True, dit="lora/dit",
        extra={"lora": LORA, "lora_strength": 1.0})


def stage_seeds(unet, clip, vae):
    """The portrait at two more seeds, without the LoRA and with it both
    ways: how far ComfyUI's own two loaders part is what a picture with a
    LoRA can be held to."""
    need_lora()
    import comfy.sd
    import comfy.utils
    lora = comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("loras", LORA), safe_load=True)
    fused = nodes.LoraLoaderModelOnly().load_lora_model_only(unet, LORA, 1.0)[0]
    bypass = comfy.sd.load_bypass_lora_for_models(unet, None, lora, 1.0, 0)[0]
    extra = {"lora": LORA, "lora_strength": 1.0}
    for seed in (43, 44):
        for tag, m, x in (("none", unet, None), ("fused1", fused, extra), ("bypass1", bypass, extra)):
            run(m, clip, vae, PROMPTS["portrait"], 768, 1024, 8, 1.0, seed, "seeds/%d/%s" % (seed, tag), False, extra=x)


IMG2IMG_PROMPTS = {
    "short": "a cat wearing a small red knitted hat",
    "portrait": "portrait of a young woman with copper red hair, green velvet dress, facing the camera, plain grey background, soft light",
}


def stage_img2img(unet, clip, vae):
    """From the pictures sample and accept drew: the 256 x 256 cat with the
    encoder's waypoints, and the portrait at the front's size."""
    for src, tag, prompt, w, h, seed, wp in (
            ("sample", "img2img", IMG2IMG_PROMPTS["short"], 256, 256, 7, True),
            ("accept", "img2img_accept", IMG2IMG_PROMPTS["portrait"], 768, 1024, 42, False)):
        image = os.path.join(OUT, src, "image.png")
        if not os.path.exists(image):
            sys.exit("img2img starts from %s: run the %s stage first" % (image, src))
        run(unet, clip, vae, prompt, w, h, 8, 1.0, seed, tag, wp, start=image, denoise=0.7)


def main():
    unet, clip, vae = load()
    with torch.inference_mode():
        if "tokens" in STAGES:
            stage_tokens(clip)
        if "sample" in STAGES:
            run(unet, clip, vae, PROMPTS["short"], 256, 256, 8, 1.0, 7, "sample", True)
        if "accept" in STAGES:
            run(unet, clip, vae, PROMPTS["portrait"], 768, 1024, 8, 1.0, 42, "accept", False)
        if "lora" in STAGES:
            stage_lora(unet, clip, vae)
        if "seeds" in STAGES:
            stage_seeds(unet, clip, vae)
        if "img2img" in STAGES:
            stage_img2img(unet, clip, vae)
    write_meta()


main()
