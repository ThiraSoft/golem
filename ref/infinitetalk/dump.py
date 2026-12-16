"""Records what Kijai's ComfyUI-WanVideoWrapper does with InfiniteTalk, for the
tests of wav2vec2/ and of wan/'s talking video.

Drives the wrapper's own nodes in-process (custom_nodes/ComfyUI-WanVideoWrapper,
commit a7439db with the local transformers 5 fix in multitalk/wav2vec2.py), on
the CPU in float32, the way /mnt/data/krea2-mobile/nova-avatar/
infinitetalk_workflow.py wires them, on these files under models/:

- diffusion_models/WanVideo/Wan2_1-I2V-14B-480P_fp8_e4m3fn.safetensors
- diffusion_models/WanVideo/InfiniteTalk/Wan2_1-InfiniteTalk-Single_fp8_e4m3fn_scaled_KJ.safetensors
- loras/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors
- wav2vec2/wav2vec2-chinese-base_fp16.safetensors
- text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors
- vae/wan_2.1_vae.safetensors

and writes what goes in and out of every stage as raw little-endian float32,
with meta.json giving each file's shape, as ref/wan/dump.py does.

    systemd-run --user --scope -q -p MemoryMax=26G -p MemorySwapMax=8G \\
      /mnt/data/dev/ComfyUI/.venv/bin/python ref/infinitetalk/dump.py \\
        /mnt/data/dev/ComfyUI testdata/infinitetalk STAGE

One stage a process. Stages, in the order they depend on each other:

- audio: the voice as LoadAudio gives it, after the loudness normalization,
  and wav2vec2's features at 25 frames a second (MultiTalkWav2VecEmbeds),
  with waypoints inside wav2vec2
- text: the prompt and the negative through ComfyUI's umt5
- proj: the audio window of the first video window and what the audio
  projection makes of it
- dit: the first DiT call of the loop, its inputs, its output and waypoints
  inside, then the run is stopped
- loop: the whole InfiniteTalk loop over the voice: every DiT call, every
  draw from the seed's generator, each window's conditioning, latent, and
  the frames
"""

import json
import os
import sys

# The card may be busy with something else: torch must not see it at all.
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COMFY = os.path.abspath(sys.argv[1])
OUT = os.path.abspath(sys.argv[2])
STAGE = sys.argv[3]
sys.path.insert(0, COMFY)
os.chdir(COMFY)
sys.argv = [sys.argv[0], "--cpu", "--disable-mmap", "--deterministic", "--fp32-text-enc"]

import importlib.util  # noqa: E402
import types  # noqa: E402

import torch  # noqa: E402
import comfy.options  # noqa: E402
comfy.options.enable_args_parsing()
import nodes  # noqa: E402
import server  # noqa: E402

torch.set_num_threads(os.cpu_count())
assert not torch.cuda.is_available(), "dump.py: torch sees a GPU, it must run on the CPU only"

# The wrapper's latent previewer reads PromptServer.instance when imported;
# no server runs here, so it gets one that drops every message.
server.PromptServer.instance = types.SimpleNamespace(
    send_sync=lambda *a, **k: None, send_progress_text=lambda *a, **k: None, last_node_id="0", client_id=None)
WRAPPER = os.path.join(COMFY, "custom_nodes", "ComfyUI-WanVideoWrapper")
_spec = importlib.util.spec_from_file_location("WanVideoWrapper", os.path.join(WRAPPER, "__init__.py"),
                                               submodule_search_locations=[WRAPPER])
wrapper = importlib.util.module_from_spec(_spec)
sys.modules["WanVideoWrapper"] = wrapper
_spec.loader.exec_module(wrapper)
N = wrapper.NODE_CLASS_MAPPINGS

BASE = "WanVideo/Wan2_1-I2V-14B-480P_fp8_e4m3fn.safetensors"
TALK = "WanVideo/InfiniteTalk/Wan2_1-InfiniteTalk-Single_fp8_e4m3fn_scaled_KJ.safetensors"
LORA = "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors"
LORA_STRENGTH = 1.0
WAV2VEC = "wav2vec2-chinese-base_fp16.safetensors"
CLIP = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
VAE = "wan_2.1_vae.safetensors"
PROMPT = ("a clay golem talks to the camera, natural subtle head movements, "
          "its mouth moving with the words")
# The negative prompt of infinitetalk_workflow.py. With cfg 1 the sampler
# never calls the DiT on it, but the bridge carries it all the same.
NEGATIVE = ("bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, "
            "overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, "
            "poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still "
            "picture, messy background, three legs, many people in the background, walking backwards")
# The tiny clip the CPU can keep up with: 96 x 64, windows of 9 frames going
# on from the last 5 of the one before, 2 euler steps at shift 11, cfg 1,
# seed 7, 25 frames a second. The rest is the example's.
WIDTH, HEIGHT, WINDOW, MOTION, STEPS, SHIFT, SEED, FPS = 96, 64, 9, 5, 2, 11.0, 7, 25.0
SCHEDULER = "euler"
MAX_FRAMES = 1200
IMAGE = os.path.join(ROOT, "assets/krea2-golem.jpg")
VOICE = os.path.join(ROOT, "assets/nova-voice-3s.wav")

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


def load_voice():
    """The voice as ComfyUI's LoadAudio node gives it."""
    from comfy_extras.nodes_audio import load
    waveform, rate = load(VOICE)
    return {"waveform": waveform.unsqueeze(0), "sample_rate": rate}


def stage_audio():
    audio = load_voice()
    assert audio["sample_rate"] == 16000 and audio["waveform"].shape[1] == 1, "the voice must be 16 kHz mono"
    save("audio/raw", audio["waveform"][0, 0])
    w2v = N["Wav2VecModelLoader"]().loadmodel(WAV2VEC, "fp32", "main_device")[0]
    model = w2v["model"]
    print("wav2vec2 dtype", next(model.parameters()).dtype)
    rec = {}
    hooks = [model.feature_extractor.register_forward_hook(lambda m, i, o: rec.__setitem__("conv", o.clone())),
             model.feature_projection.register_forward_hook(lambda m, i, o: rec.__setitem__("feat_proj", first(o).clone())),
             model.encoder.layer_norm.register_forward_hook(lambda m, i, o: rec.__setitem__("enc_in", o.clone()))]
    embeds, out_audio, frames = N["MultiTalkWav2VecEmbeds"]().process(
        w2v, normalize_loudness=True, fps=FPS, num_frames=MAX_FRAMES, audio_1=audio, audio_scale=1.0,
        audio_cfg_scale=1.0, multi_audio_type="para")
    for h in hooks:
        h.remove()
    save("audio/pcm", out_audio["waveform"][0, 0])
    # [1, 512, samples/320]: the convolutions' output, before it is
    # interpolated to the video's frames.
    save("audio/conv", rec["conv"][0])
    save("audio/feat_proj", rec["feat_proj"][0])
    save("audio/enc_in", rec["enc_in"][0])
    hidden = embeds["audio_features"][0]
    save("audio/hidden", hidden)
    print("audio", tuple(audio["waveform"].shape), "hidden", tuple(hidden.shape), "frames", frames)


def stage_text():
    clip = nodes.CLIPLoader().load_clip(CLIP, "wan", "default")[0]
    for name, text in (("prompt", PROMPT), ("negative", NEGATIVE)):
        toks = clip.tokenize(text)["umt5xxl"]
        ids = [int(t[0]) for t in toks[0]]
        cond = nodes.CLIPTextEncode().encode(clip, text)[0]
        os.makedirs(os.path.join(OUT, "tokens"), exist_ok=True)
        with open(os.path.join(OUT, "tokens", name + ".json"), "w") as f:
            json.dump({"text": text, "ids": ids}, f, ensure_ascii=False)
        save("text/%s" % name, cond[0][0][0])
        print("text", name, len(ids), tuple(cond[0][0].shape))


def audio_window(hidden, start):
    """The window multitalk_loop.py cuts for the frames start .. start+WINDOW:
    for each frame the features at -2 .. 2 around it, clamped to the voice."""
    indices = torch.arange(5) - 2
    center = torch.arange(start, start + WINDOW).unsqueeze(1) + indices.unsqueeze(0)
    center = torch.clamp(center, min=0, max=hidden.shape[0] - 1)
    return hidden[center].unsqueeze(0)


def stage_proj():
    from comfy.utils import load_torch_file
    from einops import rearrange
    from WanVideoWrapper.utils import set_module_tensor_to_device
    proj = N["MultiTalkModelLoader"]().loadmodel(TALK)[0]["proj_model"]
    sd = load_torch_file(os.path.join(COMFY, "models/diffusion_models", TALK), safe_load=True)
    for name, _ in list(proj.named_parameters()):
        set_module_tensor_to_device(proj, name, device="cpu", dtype=torch.float32, value=sd["audio_proj." + name])
    del sd
    window = audio_window(load_arr("audio/hidden"), 0)
    save("proj/window0", window[0])
    # WanModel.forward's MultiTalk block (wanvideo/modules/model.py, l. 2923-2950)
    # without the model around it: the first frame alone, then every latent
    # frame's four video frames, the first's left half, the middle two's
    # centres and the last's right half.
    with torch.no_grad():
        audio_cond = window.to(torch.float32)
        first_frame_audio_emb_s = audio_cond[:, :1, ...]
        latter_frame_audio_emb = audio_cond[:, 1:, ...]
        latter_frame_audio_emb = rearrange(latter_frame_audio_emb, "b (n_t n) w s c -> b n_t n w s c", n=4)
        middle_index = proj.seq_len // 2
        latter_first_frame_audio_emb = latter_frame_audio_emb[:, :, :1, :middle_index + 1, ...]
        latter_first_frame_audio_emb = rearrange(latter_first_frame_audio_emb, "b n_t n w s c -> b n_t (n w) s c")
        latter_last_frame_audio_emb = latter_frame_audio_emb[:, :, -1:, middle_index:, ...]
        latter_last_frame_audio_emb = rearrange(latter_last_frame_audio_emb, "b n_t n w s c -> b n_t (n w) s c")
        latter_middle_frame_audio_emb = latter_frame_audio_emb[:, :, 1:-1, middle_index:middle_index + 1, ...]
        latter_middle_frame_audio_emb = rearrange(latter_middle_frame_audio_emb, "b n_t n w s c -> b n_t (n w) s c")
        latter_frame_audio_emb_s = torch.concat(
            [latter_first_frame_audio_emb, latter_middle_frame_audio_emb, latter_last_frame_audio_emb], dim=2)
        out = rearrange(proj(first_frame_audio_emb_s, latter_frame_audio_emb_s), "b t n c -> (b t) n c")
        save("proj/out", out)
        # The wrapper's load_weights keeps in float32 only the parameters
        # named in its params_to_keep, where "audio_proj" is missing: with
        # quantization fp8_e4m3fn the projection's four weight matrices are
        # rounded to fp8 (without a scale) and its biases and norm are not.
        # This is what the DiT gets (dit/audio).
        for name, p in proj.named_parameters():
            if name.endswith(".weight") and not name.startswith("norm"):
                p.copy_(p.to(torch.float8_e4m3fn).to(torch.float32))
        out8 = rearrange(proj(first_frame_audio_emb_s, latter_frame_audio_emb_s), "b t n c -> (b t) n c")
        save("proj/out_fp8", out8)
    print("proj", tuple(window.shape), "->", tuple(out.shape), "fp8 weights change it by",
          float((out8 - out).abs().max()))


def start_image():
    """LoadImage then ImageScale (lanczos, centre crop), as the workflow does."""
    from PIL import Image, ImageOps
    img = ImageOps.exif_transpose(Image.open(IMAGE)).convert("RGB")
    img = torch.from_numpy(np.asarray(img).astype(np.float32) / 255.0)[None]
    return nodes.ImageScale().upscale(img, "lanczos", WIDTH, HEIGHT, "center")[0]


def pipeline():
    """The workflow's nodes up to the sampler's inputs, the voice and the text
    read back from the audio and text stages."""
    vae = N["WanVideoVAELoader"]().loadmodel(VAE, "fp32")[0]
    lora = N["WanVideoLoraSelect"]().getlorapath(LORA, LORA_STRENGTH, unique_id="2", low_mem_load=False,
                                                 merge_loras=False)[0]
    talk = N["MultiTalkModelLoader"]().loadmodel(TALK)[0]
    model = N["WanVideoModelLoader"]().loadmodel(BASE, "fp32", "offload_device", "fp8_e4m3fn",
                                                 attention_mode="sdpa", lora=lora, multitalk_model=talk)[0]
    text = N["WanVideoTextEmbedBridge"]().process([[load_arr("text/prompt")[None], {}]],
                                                  [[load_arr("text/negative")[None], {}]])[0]
    embeds = {"audio_features": [load_arr("audio/hidden")], "audio_scale": 1.0, "audio_cfg_scale": 1.0,
              "ref_target_masks": None}
    image = start_image()
    image_embeds = N["WanVideoImageToVideoMultiTalk"]().process(
        vae, WIDTH, HEIGHT, WINDOW, MOTION, force_offload=False, colormatch="disabled", start_image=image,
        tiled_vae=False, mode="infinitetalk", output_path="")[0]
    return model, image_embeds, text, embeds


def sample(model, image_embeds, text, embeds):
    return N["WanVideoSampler"]().process(model, image_embeds, SHIFT, STEPS, 1.0, SEED, SCHEDULER, 0,
                                          text_embeds=text, force_offload=True, multitalk_embeds=embeds)


def unwrap(v):
    """The DiT takes its latents and conditions as lists of one tensor."""
    return v[0] if isinstance(v, (list, tuple)) else v


class Stop(Exception):
    pass


def stage_dit():
    model, image_embeds, text, embeds = pipeline()
    save("dit/cond_image", image_embeds["multitalk_start_image"][0])
    dm = model.model.diffusion_model
    rec = {}

    def hook(name):
        return lambda m, i, o: rec.__setitem__(name, first(o).clone())

    def pre(m, args, kwargs):
        for k in ("x", "t", "context", "y", "multitalk_audio"):
            v = unwrap(kwargs.get(k))
            if v is not None:
                rec["in_" + k] = v.clone()
        print("dit call: seq_len", kwargs.get("seq_len"), "clip_fea", kwargs.get("clip_fea"),
              "ref_target_masks", kwargs.get("ref_target_masks"))

    def post(m, args, kwargs, out):
        rec["out"] = unwrap(out[0]).clone()
        raise Stop()

    b0 = dm.blocks[0]
    hooks = [dm.register_forward_pre_hook(pre, with_kwargs=True),
             dm.register_forward_hook(post, with_kwargs=True),
             dm.multitalk_audio_proj.register_forward_hook(hook("audio")),
             dm.patch_embedding.register_forward_hook(hook("patch")),
             dm.time_projection.register_forward_hook(hook("tproj")),
             dm.text_embedding.register_forward_hook(hook("text")),
             b0.self_attn.register_forward_hook(hook("b0_self")),
             b0.cross_attn.register_forward_hook(hook("b0_cross")),
             b0.norm_x.register_forward_hook(hook("b0_norm_x")),
             b0.audio_cross_attn.register_forward_hook(hook("b0_audio")),
             b0.ffn.register_forward_hook(hook("b0_ffn")),
             dm.head.register_forward_hook(hook("head"))]
    for n in (0, 1, 20, 39):
        hooks.append(dm.blocks[n].register_forward_hook(hook("block%d" % n)))
    try:
        sample(model, image_embeds, text, embeds)
        raise SystemExit("dump.py: the sampler ended without calling the DiT")
    except Stop:
        pass
    for h in hooks:
        h.remove()
    # [1, T_lat, 32, 768] out of the projection: the tokens each latent frame
    # attends to.
    rec["audio"] = rec["audio"][0]
    names = {"in_x": "x", "in_t": "t", "in_context": "context", "in_y": "y", "in_multitalk_audio": "audio_window"}
    for k, v in rec.items():
        if k in ("in_x", "in_y", "in_context", "in_multitalk_audio", "out", "audio", "in_t"):
            save("dit/" + names.get(k, k), v[0] if k in ("in_multitalk_audio", "in_context") else v)
        else:
            save("dit/" + k, v[0] if v.ndim > 2 else v)
    for ref in ("proj/out", "proj/out_fp8"):
        try:
            print("dit audio vs %s: max diff" % ref, float((rec["audio"] - load_arr(ref)).abs().max()))
        except (KeyError, FileNotFoundError):
            pass
    print("dit", tuple(rec["in_x"].shape), "->", tuple(rec["out"].shape))


def stage_loop():
    model, image_embeds, text, embeds = pipeline()
    save("loop/cond_image", image_embeds["multitalk_start_image"][0])
    dm = model.model.diffusion_model
    vae = image_embeds["vae"]

    # Every draw from the seed's generator, in order: the sampler's own
    # before the loop starts, then each window's.
    draws = []
    randn = torch.randn

    def recording_randn(*args, **kwargs):
        out = randn(*args, **kwargs)
        if kwargs.get("generator") is not None:
            draws.append(out.clone())
        return out

    torch.randn = recording_randn

    calls = []
    tokens = []

    def pre(m, args, kwargs):
        calls.append({k: unwrap(kwargs[k]).clone() for k in ("x", "t", "y")})

    def post(m, args, kwargs, out):
        calls[-1]["out"] = unwrap(out[0]).clone()

    encodes, decodes = [], []
    encode, decode = vae.encode, vae.decode

    def recording_encode(x, *a, **k):
        out = encode(x, *a, **k)
        encodes.append((x.clone(), out.clone()))
        return out

    def recording_decode(x, *a, **k):
        decodes.append(x.clone())
        return decode(x, *a, **k)

    vae.encode, vae.decode = recording_encode, recording_decode
    hooks = [dm.register_forward_pre_hook(pre, with_kwargs=True),
             dm.register_forward_hook(post, with_kwargs=True),
             dm.multitalk_audio_proj.register_forward_hook(lambda m, i, o: tokens.append(o[0].clone()))]
    out = sample(model, image_embeds, text, embeds)[0]
    for h in hooks:
        h.remove()
    torch.randn = randn
    vae.encode, vae.decode = encode, decode

    windows = len(decodes)
    print("loop: %d windows, %d DiT calls, %d draws, %d encodes" % (windows, len(calls), len(draws), len(encodes)))
    assert len(calls) == windows * STEPS and len(encodes) == 2 * windows and len(draws) == windows + 1
    save("loop/noise_init", draws[0])
    for w in range(windows):
        save("loop/noise_w%d" % w, draws[w + 1])
        # The conditioning video (the start image or the motion frames, then
        # zeros) and its latent, which the mask makes y; then the motion
        # frames alone, whose latent replaces the first latent frames.
        save("loop/w%d/cond_video" % w, encodes[2 * w][0][0])
        save("loop/w%d/motion" % w, encodes[2 * w + 1][1][0])
        save("loop/w%d/audio" % w, tokens[w * STEPS])
        save("loop/latent_w%d" % w, decodes[w][0])
        for s in range(STEPS):
            c = calls[w * STEPS + s]
            if s == 0:
                save("loop/w%d/y" % w, c["y"])
            for k in ("x", "t", "out"):
                save("loop/w%d/call%d/%s" % (w, s, k), c[k])
    # What WanVideoPassImagesFromSamples makes of the sampler's video:
    # [frames, h, w, 3] in [0, 1].
    frames = out["video"].clamp(-1.0, 1.0).add(1.0).div(2.0)
    save("loop/frames", frames)
    print("loop frames", tuple(frames.shape))


if __name__ == "__main__":
    with torch.no_grad():
        if STAGE == "audio":
            stage_audio()
        elif STAGE == "text":
            stage_text()
        elif STAGE == "proj":
            stage_proj()
        elif STAGE == "dit":
            stage_dit()
        elif STAGE == "loop":
            stage_loop()
        else:
            sys.exit("dump.py: unknown stage " + STAGE)
    write_meta()
