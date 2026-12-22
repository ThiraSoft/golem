# voxtral

Live speech to text with Voxtral Mini 4B Realtime 2602, thirteen languages,
from a GGUF file, on the processor or on a Vulkan card.

## Usage

```go
model, err := voxtral.Open(voxtral.Options{Weights: "Voxtral-Mini-4B-Realtime-2602-Q4_K_M.gguf"})
if err != nil {
    log.Fatal(err)
}
defer model.Close()
if err := model.UseVulkan(); err != nil { // leave this out to stay on the processor
    log.Fatal(err)
}

// A file: WAV, MP3 or FLAC.
text, err := model.Transcribe(ctx, file)

// Sound as it arrives, mono at 16 kHz.
live, err := model.Stream(ctx)
go func() {
    for samples := range microphone {
        live.Write(samples) // returns at once
    }
    live.End()
}()
for seg := range live.Text() {
    fmt.Print(seg.Text)
}
err = live.Err()
```

`audio/resample.Stream` brings another rate to 16 kHz piece by piece, with no
click at the joins. One transcription runs at a time: `Stream` waits for the
one before.

```bash
golem-cli -stt Voxtral-Mini-4B-Realtime-2602-Q4_K_M.gguf -vulkan -listen
golem-server -stt Voxtral-Mini-4B-Realtime-2602-Q4_K_M.gguf -vulkan
```

The file is `handy-computer/Voxtral-Mini-4B-Realtime-2602-gguf`'s, the model
Mistral's, Apache 2.0.

## How it works

A causal encoder reads a 128-band spectrogram through two convolutions and 32
blocks, a projector makes one vector of each 80 ms, and a decoder of 26 blocks
takes one step per vector: its input is that vector plus the embedding of the
token it wrote before. Most steps write a pad, "nothing to say yet". Words
come out a fixed delay after they were heard, `Options.Delay` steps of 80 ms,
six by default, and are never taken back. Both transformers look back over a
sliding window, so a transcription has no length limit of its own.

Both run on package `qwen`, whose blocks learned the window, the biases and the
absence of head norms. Two things make them faster than one pass a step:

- The decoder guesses. After a pad the next token is most often a pad, so a
  pass carries several steps with pads guessed between them, up to eight on the
  processor and four on the card, and keeps what the guesses got right. The
  text is the one that single steps give: a wrong guess is run again.
- The encoder waits for nothing it already has: a file, or sound that piled
  up, goes sixteen steps a pass on the card and eight on the processor.

## Checks

`reference_test.go` compares every stage with the activations transcribe.cpp
records for the same clip: the spectrogram within 2e-8, the convolutions 2e-7,
the encoder 1.6e-2, the decoder 1.2e-2. The encoder's distance is rounding: in
the reference itself, changing only the precision of the activations moves it
further. On the card the encoder is within 7e-2 and the decoder 2.2e-2.

```bash
VOXTRAL_GGUF=… go test ./voxtral                    # the text, on the processor
VOXTRAL_GGUF=… VOXTRAL_VULKAN=1 go test ./voxtral   # on the card
VOXTRAL_DUMP=…                                      # the reference's activations, clip.wav among them
```

## Speed

French read speech (FLEURS), Q4_K_M, an i7-9700K with eight threads and an
RX 9070 XT, on the same machine and file as transcribe.cpp:

| | golem | transcribe.cpp |
|---|---|---|
| card, files | 11.9 times real time | 10.2 |
| card, live: last word after the voice stops | 0.10 s | 0.2 s |
| processor, files | 1.17 times real time | 0.70 |
| processor, live: last word after the voice stops | 0.8 s | 7.1 s |
| words wrong, 859 words, on the card | 8.3 % | 7.9 % |

Kyutai's `stt-1b-en_fr` gets 21.7 % of the same words wrong. On the processor
the text was compared on ten of the thirty clips, where it is the reference's
word for word. The model takes 3.8 GB of the card. On the processor it needs
all eight cores to keep up with a voice: with three of them taken by other work
it ran at 0.56 times real time, and the text catches up when the voice stops.
