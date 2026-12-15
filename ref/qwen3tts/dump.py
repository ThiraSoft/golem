"""Produces the PyTorch reference fixtures for Qwen3-TTS 12 Hz 1.7B Base, voice cloning.

Usage (from the venv that holds qwen_tts, on the processor — no card needed):
    python ref/qwen3tts/dump.py REF.wav "REF TEXT" "TARGET TEXT" testdata/qwen3tts

Runs in float32 on the processor: a bfloat16 fixture cannot be compared to a
Go implementation that computes in float32 at any tolerance worth writing.
Writes one raw little-endian file per waypoint — float32, int32 for ids and
codes — and fixtures.json with the shapes. Nothing it writes is versioned.

The draws are greedy (do_sample=False for the talker and the code predictor),
with the talker's repetition penalty, suppressed tokens and min_new_tokens left
on: those are processors, not sampling, and the Go loop has to match them.
"""

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

torch.set_grad_enabled(False)
from qwen_tts import Qwen3TTSModel  # noqa: E402

MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
STEPS = 12
DECODE_FRAMES = 40


def main() -> None:
    ref_wav, ref_text, text, out_dir = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4])
    out_dir.mkdir(parents=True, exist_ok=True)
    shapes: dict[str, list[int]] = {}

    def dump(name, t):
        t = torch.as_tensor(t).detach().cpu().contiguous()
        a = t.to(torch.int32) if t.dtype in (torch.int32, torch.int64, torch.bool) else t.float()
        (out_dir / f"{name}.bin").write_bytes(a.numpy().tobytes())
        shapes[name] = list(a.shape)

    tts = Qwen3TTSModel.from_pretrained(MODEL, device_map="cpu", dtype=torch.float32, attn_implementation="eager")
    m = tts.model
    tc = m.config.talker_config

    # Text ids, as the wrapper builds them.
    input_ids = tts._tokenize_texts([tts._build_assistant_text(text)])[0]
    ref_ids = tts._tokenize_texts([tts._build_ref_text(ref_text)])[0]
    dump("input_ids", input_ids[0])
    dump("ref_ids", ref_ids[0])

    # The clone prompt: codes of the reference and the speaker's x-vector,
    # with the mel the speaker encoder reads.
    wav, sr = sf.read(ref_wav, dtype="float32")
    assert sr == 24000 and wav.ndim == 1
    dump("ref_wav", torch.from_numpy(wav))
    items = tts.create_voice_clone_prompt(ref_audio=ref_wav, ref_text=ref_text)
    item = items[0]
    dump("ref_code", item.ref_code)  # [T, 16]
    dump("spk_embedding", item.ref_spk_embedding)
    from qwen_tts.core.models.modeling_qwen3_tts import mel_spectrogram
    mels = mel_spectrogram(torch.from_numpy(wav).unsqueeze(0), n_fft=1024, num_mels=128, sampling_rate=24000,
                           hop_size=256, win_size=1024, fmin=0, fmax=12000).transpose(1, 2)
    dump("spk_mel", mels[0])  # [frames, 128]

    # Catch what generate() hands the talker, then run the loop by hand.
    caught = {}

    class Stop(Exception):
        pass

    def catch(**kw):
        caught.update(kw)
        raise Stop

    real = m.talker.generate
    m.talker.generate = catch
    try:
        prompt = tts._prompt_items_to_voice_clone_prompt(items)
        m.generate(input_ids=[input_ids], ref_ids=[ref_ids], voice_clone_prompt=prompt,
                   languages=["French"], non_streaming_mode=False)
    except Stop:
        pass
    m.talker.generate = real
    embeds = caught["inputs_embeds"]
    trailing = caught["trailing_text_hidden"]
    pad = caught["tts_pad_embed"]
    dump("prompt_embeds", embeds[0])
    dump("trailing", trailing[0])
    dump("tts_pad", pad[0, 0])

    talker = m.talker
    L = embeds.shape[1]
    mask = torch.ones(1, L, dtype=torch.long)
    talker.rope_deltas = None
    out = talker(inputs_embeds=embeds, attention_mask=mask, use_cache=True,
                 output_hidden_states=True, cache_position=torch.arange(L))
    dump("prefill_hidden_last", out.past_hidden[0, 0])
    # The stream after block 0 and after the last block, at the last position,
    # to say where a divergence begins.
    hs = out.hidden_states[0]
    dump("prefill_block0_last", hs[1][0, -1])
    dump("prefill_logits", out.logits[0, -1])

    past = out.past_key_values
    past_hidden = out.past_hidden
    logits = out.logits[0, -1]
    step = out.generation_step
    vocab = tc.vocab_size
    suppress = [i for i in range(vocab - 1024, vocab) if i != tc.codec_eos_token_id]
    generated = []
    all_codes, all_logits = [], []
    for s in range(STEPS):
        l = logits.clone()
        # HF order: repetition penalty, then suppress, then min_new_tokens.
        for tok in set(generated):
            l[tok] = l[tok] / 1.05 if l[tok] > 0 else l[tok] * 1.05
        l[suppress] = -float("inf")
        if s < 2:
            l[tc.codec_eos_token_id] = -float("inf")
        all_logits.append(logits.clone())
        tok = int(l.argmax())
        generated.append(tok)
        if tok == tc.codec_eos_token_id:
            break
        if s == 0:
            # The code predictor's fifteen heads on the first frame, greedy.
            cp = talker.code_predictor
            last = talker.get_input_embeddings()(torch.tensor([[tok]]))
            inp = torch.cat((past_hidden, last), dim=1)
            dump("cp_input0", inp[0])
            from transformers import DynamicCache
            cache = DynamicCache()
            o = cp.model(inputs_embeds=cp.small_to_mtp_projection(inp), past_key_values=cache, use_cache=True)
            cl = [cp.lm_head[0](o.last_hidden_state[:, -1])[0]]
            for i in range(14):
                c = int(cl[-1].argmax())
                e = cp.model.get_input_embeddings()[i](torch.tensor([[c]]))
                o = cp.model(inputs_embeds=cp.small_to_mtp_projection(e), past_key_values=cache, use_cache=True)
                cl.append(cp.lm_head[i + 1](o.last_hidden_state[:, -1])[0])
            dump("cp_logits0", torch.stack(cl))
        pos = L + s
        mask = torch.ones(1, pos + 1, dtype=torch.long)
        out = talker(input_ids=torch.tensor([[tok]]), attention_mask=mask, past_key_values=past, use_cache=True,
                     output_hidden_states=True, cache_position=torch.tensor([pos]), past_hidden=past_hidden,
                     trailing_text_hidden=trailing, tts_pad_embed=pad, generation_step=step,
                     subtalker_dosample=False, subtalker_top_k=50, subtalker_top_p=1.0, subtalker_temperature=0.9)
        all_codes.append(out.hidden_states[1][0])
        past, past_hidden, step = out.past_key_values, out.past_hidden, out.generation_step
        logits = out.logits[0, -1]
    dump("gen_codes", torch.stack(all_codes))  # [steps, 16]
    dump("gen_logits", torch.stack(all_logits))  # [steps(+1), 3072], before processing

    # The codec decoder on the reference's own first frames, waypoint by waypoint.
    dec = m.speech_tokenizer.model.decoder
    codes = item.ref_code[:DECODE_FRAMES].T.unsqueeze(0)  # [1, 16, T]
    dump("dec_codes", codes[0].T)
    h = dec.quantizer.decode(codes)
    dump("dec_quantized", h[0].T)  # [T, 512]
    h = dec.pre_conv(h).transpose(1, 2)
    dump("dec_preconv", h[0])  # [T, 1024]
    h = dec.pre_transformer(inputs_embeds=h).last_hidden_state
    dump("dec_transformer", h[0])  # [T, 1024]
    h = h.permute(0, 2, 1)
    for i, blocks in enumerate(dec.upsample):
        for b in blocks:
            h = b(h)
        dump(f"dec_upsample{i}", h[0].T)
    for i, b in enumerate(dec.decoder):
        h = b(h)
        if i < len(dec.decoder) - 1:
            dump(f"dec_block{i}", h[0].T)
    dump("dec_wav", h.clamp(-1, 1)[0, 0])

    (out_dir / "fixtures.json").write_text(json.dumps({"shapes": shapes, "text": text, "ref_text": ref_text,
                                                       "generated": generated}, ensure_ascii=False, indent=1))
    print("wrote", len(shapes), "fixtures to", out_dir, "tokens", generated)


if __name__ == "__main__":
    main()
