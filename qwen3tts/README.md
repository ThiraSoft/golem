# qwen3tts

Qwen3-TTS 12 Hz 1.7B Base in Go: voice cloning from a recording and its
transcript, French or any of the model's ten languages, 24 kHz speech played
as it is drawn. Checked against the PyTorch reference (`qwen_tts`), waypoint by
waypoint: `ref/qwen3tts/dump.py` writes the fixtures, in float32 on the
processor.

```go
m, err := qwen3tts.Open(qwen3tts.Options{Vulkan: true}) // the Hugging Face cache
v, err := m.NewVoice(samples, "what the recording says")    // or LoadVoice
_, capped, err := m.Speak(ctx, "Bonjour.", v, qwen3tts.DefaultSettings(), func(pcm []float32) error {
	return play(pcm) // 1920 samples a frame, as soon as the frame is drawn
})
```

`go run ./cmd/qwen3tts -ref ref.wav -ref-text "…" -save voice.json -out out.wav "Bonjour."`

## The parts

| part | what it is | where it runs |
|---|---|---|
| talker | a 28-block Qwen3 stack (`qwen.NewDense`) whose input is a sum of embeddings; draws the first of sixteen codes a frame | card, Q8_0 |
| code predictor | a 5-block Qwen3 stack, the fifteen other codes of the frame one after the other | card, Q8_0 |
| decoder, front | codebooks, a causal convolution, an 8-layer transformer over a 72-frame window, two upsamplers | processor, float32, streaming with its state |
| decoder, back | a convolution to 1536 channels and four SnakeBeta blocks to 24 kHz, the bulk of the arithmetic | card, fp16 on yue2's kernels |
| encoder | the reference's codes: Kyutai's Mimi under Hugging Face's names, read by `internal/kyutai/mimi` through a renaming | processor |
| speaker | an ECAPA-TDNN over a Slaney log-mel | processor |

Everything in the decoder is causal, so a frame decoded as it arrives is the
whole utterance decoded at once (checked: one frame at a time against forty at
once). The back end on the card is not given state: each call decodes its new
steps behind the last 24 steps of latent, which covers its receptive field of
nineteen, and keeps only the new samples. The clone prompt is the reference's
in-context one (`non_streaming_mode` off): tags, speaker vector, the
transcript laid over the reference's codes. The decoder reads the reference's
last 24 frames before the first drawn one, as the reference does.

The Mimi encoder's config says a window of 250, which Hugging Face does not
apply with this checkpoint; it is read without one.

## Against the reference

| waypoint | processor (bf16 weights, float32) | card (Q8_0) |
|---|---|---|
| prompt embeddings | 1e-7 of the scale | |
| logits after the prompt | 2e-4 | 1e-2 |
| twelve greedy frames, 192 codes | all equal | 34 equal (one code apart, then a different path) |
| teacher-forced logits, twelve steps | < 2e-3 | < 1.2e-2, predictor < 2.4e-2 |
| decoder waypoints, forty frames | < 1e-5, wav 7e-6 | wav 72 dB signal to error |
| reference codes, 177 frames | 2828 of 2832 (the last frame's four differ) | |
| speaker vector | 1.3e-7 | |

## Speed

RX 9070 XT, eight cores: the model opens in 3.4 s (the Q8_0 conversion of
3.4 GB of bfloat16), a voice clones in 1.7 s, then 28 ms a frame of 80 ms,
2.8× real time, the first samples 140 ms after the call. The talker and its
predictor take 20 ms of the frame, the decoder 11 ms, beside them.

## The cap

The model sometimes never stops. Settings.MaxFrames, or by default
`FrameCap`, the reference's twelve frames a second for four seconds plus a
fifth of a second a character, ends it, and Speak says so. Played audio is not
taken back; legumemusic's redraw is a batch decision this package leaves to
its caller.
