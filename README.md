<div align="center">
  <img src="assets/brand/banner.svg" alt="golem: local AI in one static Go binary" width="760">

_LLMs, vision, speech, images, video and music, in pure Go. No Python, no cgo. CPU, or GPU with `-vulkan`._

[![test](https://github.com/ThiraSoft/golem/actions/workflows/test.yml/badge.svg)](https://github.com/ThiraSoft/golem/actions/workflows/test.yml)
[![release](https://img.shields.io/github/v/release/ThiraSoft/golem)](https://github.com/ThiraSoft/golem/releases)
[![Go Reference](https://pkg.go.dev/badge/github.com/ThiraSoft/golem.svg)](https://pkg.go.dev/github.com/ThiraSoft/golem)
[![MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

[Quickstart](#quickstart) · [Speed](#speed) · [What was hard](#what-was-hard) · [What golem does differently](#what-golem-does-differently) · [How it is checked](#how-it-is-known-to-be-right)

<img src="assets/studio.gif" alt="The golem studio, recorded at real speed with the model loads cut out: Gemma 4 26B answering at 118 tokens a second, Krea 2 drawing a fox in 7.2 s of sampling, Pocket TTS speaking at 7.5 times real time, Kyutai STT transcribing that speech at 2.2 times real time, and Morgane, the Avatar tab's character, answering through Gemma 4 12B in her own voice while Talking Head Anime 3 animates her face live" width="820">

</div>

---

A golem is inert matter given a voice. That is what these engines do to a file of weights.

**Golem** runs language, speech, picture, video and music models on your own machine: Gemma 4, Qwen3 to Qwen4, Bonsai 2, Kyutai's speech models, Voxtral, Qwen3-TTS, Krea 2, FLUX 3, Wan 2.2, YuE2 and Laya. Every engine is written from scratch in Go and compiles to a static binary, 12 MB for the command line and 24 MB for the server with its studio. There is nothing else to install, and it keeps pace with llama.cpp.

```bash
go install github.com/ThiraSoft/golem/cmd/golem-cli@latest

golem-cli -model gemma-4-E2B-it-QAT-Q4_0.gguf -p "Explain a mutex in one sentence."
```

No Go toolchain? Take a static binary from [the releases](https://github.com/ThiraSoft/golem/releases) for Linux or macOS, amd64 or arm64. There is no configuration file: the engine reads the architecture out of the GGUF and opens the implementation that matches.

## At a glance

On one RX 9070 XT, every figure a benchmark in this repository:

- **Gemma 4 26B A4B at 139 tokens a second**, against 119 for llama.cpp on the same file.
- **The same 26B in 5 GB of VRAM at 56 tokens a second**, experts left in system memory.
- **A Krea 2 picture in 8.9 seconds**, the one ComfyUI draws for the same seed.
- **A five-second Wan 2.2 video in 131 seconds**, from a picture and a sentence.
- **A 195-second YuE2 song in 59.7 seconds**, against 108.6 for yue2.cpp.

<p align="center">
  <img src="assets/krea2-golem.jpg" alt="A clay golem reading a book at a desk beside an old computer terminal, drawn by golem's Krea 2 engine" width="405">
  <img src="assets/wan-golem.webp" alt="The same clay golem turning a page and looking up, the camera pushing in, made from the picture beside it by golem's Wan 2.2 engine" width="405"><br>
  <sub>Left, drawn by golem's Krea 2 engine in 10.4 s, 1280 × 720. Right, the same picture set moving by its Wan 2.2 engine in 131 s, 832 × 480. Both on an RX 9070 XT.</sub>
</p>

## What it does

| | |
| --- | --- |
| **Text** | Gemma 4 (E2B, 12B, 26B A4B), Qwen3, Qwen3.8 27B, Qwen4 35B A3B, and Prism's ternary Bonsai 2 27B |
| **Vision** | Gemma 4, Qwen3.8 and Qwen4, from a projector file |
| **Audio in** | Gemma 4 hears WAV, MP3 and FLAC. Voxtral Realtime writes thirteen languages as they are spoken, on the card or the processor; Kyutai STT does English and French |
| **Audio out** | Kyutai Pocket TTS, 12 shipped models across 6 languages, and Qwen3-TTS 1.7B in ten languages. Both clone a voice from 20 seconds of audio |
| **Images** | Krea 2 (with LoRA) and FLUX 3 Image Klein from ComfyUI's files, multi-reference, the same picture as ComfyUI |
| **Video** | Wan 2.2 image to video, the 14B experts from ComfyUI's files: a picture and a sentence to five seconds, with lightx2v's four-step LoRAs |
| **Music** | YuE2, style tags and lyrics to a stereo song at 48 kHz, from yue2.cpp's request JSON and GGUF files |
| **Faces** | Talking Head Anime 3 animates a character from one picture, live, on the voice it speaks, with eighteen emotions; the studio's Avatar tab talks with Morgane through it |
| **Decisions** | Laya, the open Jev: a state and typed questions in, calibrated probabilities out, in one encoder pass |
| **Embeddings** | nomic-embed-text-v2-moe, behind OpenAI's and ollama's endpoints |
| **Serving** | OpenAI-compatible HTTP API, Jev's decision endpoint, tool calls, continuous batching, JSON schemas and GBNF grammars |
| **Weights** | GGUF with every K-quant llama.cpp writes, Prism's ternary PQ2_0 and PTQ1_0, and golem's own `.golem` format |

## What was hard

- **Kernels in assembly.** Matrix products in Go assembly for AVX2 and NEON, and over a hundred Vulkan compute shaders for the card.
- **A GPU without cgo.** Vulkan is bound at runtime through `purego`, so the binary stays static and cross-compiles with `go build`.
- **Being right.** Each layer is compared with the reference implementation's own activations, because a model that is slightly wrong still writes fluent text. [How it is checked](#how-it-is-known-to-be-right).
- **Making weights smaller.** `.golem` is a trellis-coded format with its own encoder. At three bits it is 20 % smaller than Q3_K_M and closer to the original. [The figures](#its-own-weight-format).
- **Models larger than the card.** A mixture's experts stay in system memory behind a cache, and a 27 GB checkpoint runs on a 16 GB card. [How](#a-mixtures-experts-need-not-be-on-the-card).

## Quickstart

The quickest way in is the studio, a page with a tab for every family:

```bash
golem-server                     # then open http://127.0.0.1:8080/
```

The server lists the models it knows, downloads the ones you pick, and loads
whichever a request names, one at a time on the card. The page shows the
figures of the request just made and keeps your last outputs in the browser;
any OpenAI client can pick a model from `/v1/models`. Without `-models` it serves
`~/.local/share/golem/models`, and a model already in the Hugging Face cache
is linked rather than downloaded again. See
[`cmd/golem-server/README.md`](cmd/golem-server/README.md#models-on-demand).

From the command line, every command is `go install github.com/ThiraSoft/golem/cmd/<name>@latest`, or `go build ./cmd/<name>` from a clone. `golem-cli`, `golem-server` and `laya` run on the GPU with `-vulkan`. The picture, video and music commands need a card, and `qwen3tts` uses one unless told `-cpu`.

```bash
golem-cli -model Qwen3-4B-Q4_0.gguf -p "Explain a mutex in one sentence." -stats
```

<img src="assets/demo.gif" alt="golem-cli running Gemma 4 26B on the GPU at 129 tokens a second, then Laya answering three questions about an email in 17 ms" width="820">

<details>
<summary><b>Serve an OpenAI-compatible API</b></summary>

```bash
golem-server -model Qwen3-4B-Q4_0.gguf -addr 127.0.0.1:8080 -parallel 4
```

`-parallel N` cuts the context into N slots and holds N conversations at once. Whatever is waiting when a pass is built rides in that pass, so four clients wanting a token are one read of the weights instead of four. The same server answers transcriptions (`-stt`), embeddings (`-embed`), image generation (`-krea2`) and Jev's decision endpoint (`-laya`). Details in [`cmd/golem-server/README.md`](cmd/golem-server/README.md).

</details>

<details>
<summary><b>Run Qwen4 35B A3B</b></summary>

```bash
golem-cli -model Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf -vulkan -context 4096 -stats
```

Keep both shards together and pass the first one. With `-vulkan` everything but the token embedding and the n-gram lookup runs on the card. The experts that do not fit stay in system memory, behind a cache in VRAM. Add `-mmproj mmproj-Qwen4-35B-A3B-Q8_0.gguf -image photo.png` to ask about a picture.

</details>

<details>
<summary><b>Look at a picture, listen to a recording</b></summary>

```bash
golem-cli -model gemma-4-E2B-it-QAT-Q4_0.gguf \
    -mmproj mmproj-gemma-4-E2B-it-QAT-BF16.gguf \
    -image photo.png -p "What is in this picture?"
```

The same flags with `-audio question.wav` make Gemma listen. See [`gemma/README.md`](gemma/README.md).

</details>

<details>
<summary><b>Speak, clone a voice, transcribe</b></summary>

```bash
pocket-tts -voice voice.safetensors -o hello.wav "Bonjour le monde."
pocket-tts -clone someone.wav -save-voice someone.safetensors   # 20s of audio is enough
qwen3tts -ref someone.wav -ref-text "What the recording says." -save someone.json -out hello.wav "Bonjour le monde."

golem-cli -stt ~/models/stt-1b-en_fr -listen    # microphone in, words out
golem-cli -stt Voxtral-Mini-4B-Realtime-2602-Q4_K_M.gguf -vulkan -listen
```

Voice cloning needs no training. Pocket TTS runs on the processor and needs only the recording; Qwen3-TTS reads a 24 kHz mono WAV and its transcript, and speaks at 2.8 times real time on the card. Two models transcribe live: Kyutai STT at twice real time on eight CPU cores and about three times on the card, and Voxtral Realtime, which makes about a third of its mistakes in French, at 11.9 times on the card and 1.17 on the processor. The studio's Voice tab shows both directions at once: it writes what you say as you say it, then reads it back, in your own voice if you like. See [`stt/README.md`](stt/README.md), [`voxtral/README.md`](voxtral/README.md), [`pockettts/README.md`](pockettts/README.md) and [`qwen3tts/README.md`](qwen3tts/README.md).

</details>

<details>
<summary><b>Draw a picture with Krea 2</b></summary>

```bash
GOLEM_KREA2_COMFY=~/ComfyUI krea2 -prompt "a red fox in the snow, photo" -seed 5 -out fox.png
krea2 -prompt "..." -lora style.safetensors -lora-strength 0.8
```

It reads ComfyUI's own three files where ComfyUI keeps them, and wants a Vulkan card with about 14 GB. See [`krea2/README.md`](krea2/README.md).

</details>

<details>
<summary><b>Ask Laya a decision</b></summary>

```bash
laya -model convaiinnovations/laya -vulkan request.json
```

```json
{
  "state": {"subject": "Refund not received", "body": "..."},
  "questions": {
    "department": {"type": "choice", "instructions": "Which team should handle this email?",
                   "criteria": {"billing": "payments, refunds", "support": "technical problems"}},
    "spam": {"type": "noul", "instructions": "This email is spam."}
  }
}
```

Every option comes back with a calibrated probability, in Jev's shape. `golem-server -laya` serves the same on `POST /v1/systemone`, Jev's own endpoint, so a Jev client needs only its base URL changed. The English, typed-decisions and multilingual checkpoints open as Hugging Face ships them. See [`laya/README.md`](laya/README.md).

</details>

<details>
<summary><b>Ask for JSON and get JSON</b></summary>

```bash
golem-cli -model Qwen3-4B-Q4_0.gguf -json-schema city.json -p "Give me the city of Lyon."
```

A model drawing inside a grammar cannot break the document, because every token that would is refused before the draw. `-json`, `-json-schema` and `-grammar` on the command line, `response_format` and `grammar` over the API. The engine is a port of llama.cpp's own, compared against it rule by rule. See [`grammar/README.md`](grammar/README.md).

</details>

<details>
<summary><b>Use it as a library</b></summary>

```go
m, err := engine.Open("Qwen3-4B-Q4_0.gguf", 4096)   // reads the architecture, opens the engine
defer m.Close()

ids := m.Vocab.Encode("Explain a mutex in one sentence.", true, true)
hidden := m.Forward.ForwardBatch(ids, 0)

logits := make([]float32, m.Vocabulary)
m.Forward.Logits(hidden[len(hidden)-1], logits)
```

`engine.Open` hands back one shape whichever family the file is: the forward pass, the vocabulary, the chat template the checkpoint carries, and what to sample with. The commands in `cmd/` are thin wrappers over it, and [pkg.go.dev](https://pkg.go.dev/github.com/ThiraSoft/golem) has the rest.

</details>

## What golem does differently

Three ideas from this repository that go past running a model as it was shipped.

### A mixture's experts need not be on the card

Gemma 4 26B A4B keeps 12.85 GB of experts and reads eight matrices out of a hundred and twenty-eight per block, so eleven of those twelve gigabytes sit untouched on any given token. `GOLEM_MOE_EXPERTS_HOST=1` leaves the experts in system memory the card can address, takes the model's footprint on the card from 13.6 GiB to 1.3, and a cache of the experts a token keeps asking for buys the speed back:

| experts kept in VRAM | that much VRAM | tokens/s |
| --- | ---: | ---: |
| 2 of 128 (the floor) | 0.2 GB | 7.8 |
| 32 of 128 | 3.2 GB | 30.2 |
| **51 of 128** | **5.1 GB** | **56.2** |
| all 128 (fully resident) | 12.9 GB | 131.6 |

Two fifths of the pool buys four fifths of the tokens, and the answers are identical in every row. [`gemma/README.md`](gemma/README.md) has the full curve and the block-by-block residency that runs a 27 GB checkpoint on a 16 GB card.

### Qwen3.8 drafts its own next token

The Qwen3.8 checkpoint ships a block whose job is to guess the token *after* the one just decided. Guess right and the next pass verifies two tokens for the price of one; guess wrong and it costs nothing beyond the pass it rode on. Every token is drawn from the model's own distribution, and a test asserts the answer is the same either way.

On an RX 9070 XT: 27.6 tokens a second one at a time, **40.1 drafting**, 70 % of drafts accepted. Bonsai 2 ships without the block, and the original's, which unsloth publishes in a file of its own, works on it unchanged with `-assistant`: 46.0 becomes **62.8**. See [`qwen35/README.md`](qwen35/README.md).

### Its own weight format

golem reads GGUF like everyone else. It also writes `.golem`, a trellis code after QTIP, which trades speed for size. On Qwen3-4B against the same bf16 reference, 4088 tokens of wikitext:

| | size | perplexity | KL divergence | top-1 agreement |
| --- | --- | --- | --- | --- |
| bf16 | 7.5 GiB | 19.29 | | |
| Q4_K_M | 2.33 GiB | 20.04 | 0.0715 | 90.1 % |
| **`.golem` H4G** | **1.96 GiB** | 20.07 | **0.0495** | **90.2 %** |
| Q3_K_M | 1.93 GiB | 24.03 | 0.2453 | 79.8 % |
| **`.golem` H3G** | **1.54 GiB** | **21.67** | **0.1715** | **84.6 %** |

H3G is 20 % smaller than Q3_K_M and ahead of it on every column. On Qwen3.8-27B it is 10.45 GiB, closer to bf16 than Q3_K_M, and faster than Q4_0 on the same card: 38.8 tokens a second against 34.1.

```bash
golemquant -model Qwen3-4B-BF16.gguf -out Qwen3-4B.golem -bits 3 -calib wiki.txt
```

[`compress/README.md`](compress/README.md) has the method and the measurements.

## Speed

On an RX 9070 XT against llama.cpp's Vulkan build (`8fe90e1fb`), the same Q4_0 file, both sides warmed. Tokens a second, higher is better:

| Gemma 4 26B A4B | golem | llama.cpp |
| --- | ---: | ---: |
| A 1024-token answer, end to end | **139.2** | 118.6 |
| A token through the model, no sampling | **140.6** | 128.3 |
| A prompt of 512 | **3906** | 3634 to 3886 |

On this AMD card golem is the faster of the two. On a short answer the two are level: the card takes a couple of seconds to raise its clock, and golem's kernels gain more from that clock than llama.cpp's do.

<details>
<summary><b>The other models, the references and the processor</b></summary>

The other models, same card against llama.cpp b9603 (`ba1df050f`), same Q4_0 files, both sides warmed:

| | golem gen | llama gen | golem pp512 | llama pp512 |
| --- | ---: | ---: | ---: | ---: |
| Gemma 4 12B | **72.3** | 64.6 | 2901 | **2978** |
| Qwen3 4B | **180.5** | 172.0 | 5977 | **7117** |
| Qwen3 0.6B | 368.2 | **407.9** | 23445 | **23677** |

Bonsai 2 27B does not load in stock llama.cpp, so it is held against Prism's own fork (`PrismML-Eng/llama.cpp`, `bdc23b5`), same card, 2026-09-23:

| | golem gen | fork gen | golem pp512 | fork pp512 |
| --- | ---: | ---: | ---: | ---: |
| Bonsai 2 27B PQ2_0 | **46.0** | 9.2 | **1253** | 924 |
| Bonsai 2 27B PTQ1_0 | **15.8** | 9.4 | **1128** | 423 |

Against the reference each model was written from, same card, 2026-09-28:

| | golem | reference |
| --- | ---: | ---: |
| Laya, one question | **7.8 ms** | 19.9 ms (PyTorch) |
| Laya, 32 questions | **51 ms** | 56 ms (PyTorch) |
| YuE2, a 195 s song, 7303 tokens forced, 2026-10-20 | **59.7 s** | 108.6 s (yue2.cpp) |

On an i7-9700K with eight threads and Q4_0 weights, Gemma E2B draws 22.6 tokens a second and reads 204, the 26B A4B does 13.1 and 51, Qwen3 4B does 14.6 and 110: a tie with llama.cpp on generation, and between ×1.06 and ×1.33 reading a prompt. On the same processor Bonsai 2 27B generates 4.2 tokens a second in PQ2_0 and 3.9 in PTQ1_0, where Prism's fork does 3.8 and 0.8 (2026-10-21).

</details>

**Read these tables as a whole: golem reaches llama.cpp's level, and that is the claim.** It is one card and one driver. A kernel that wins on RDNA 4 need not win elsewhere, and the column worth reading is the gap between the two engines rather than the rate. golem still loses in two places: generation on Qwen3 0.6B, where the weights are small enough that arithmetic rather than memory sets the pace ([`qwen/README.md`](qwen/README.md) says why), and reading a prompt on the three smaller models, by 16 % on Qwen3 4B and by 3 % or less on the other two. [ARCHITECTURE.md](ARCHITECTURE.md) has the kernel work, the per-op breakdown against llama.cpp, and the next bottleneck.

## Who this is for

If you ship Go and you need a model to run **on the machine your software already runs on**, this removes the part of that job that hurts. No Python runtime beside your binary, no four-gigabyte CUDA image, no cgo: `GOOS=linux GOARCH=amd64 go build` still produces something you can scp to a box you do not control.

That covers on-premise deployments, edge and embedded boxes, air-gapped machines, CI, and any product where "please install Python 3.11 first" is not a sentence to put in front of a customer. If you run models on your own workstation and a package manager is fine, [Ollama](https://ollama.com) is friendlier.

**Why not bind to llama.cpp?** Because a cgo binding is no longer a static binary. It brings back the C toolchain and a build that breaks differently on every distribution. The price of leaving it out was a full set of kernels: AVX2 and NEON in Go assembly, Vulkan compute bound through `purego` at runtime rather than linked. Six direct dependencies in all, and `CGO_ENABLED=0 go build ./...` passes.

## How it is known to be right

**No layer is deemed correct until its intermediate activations match the reference implementation.**

Scripts load the real weights, inject a deterministic input, and write every intermediate quantity into `testdata/`. The Go tests read those files back, so they need neither Python nor llama.cpp at test time. For `gemma/` the reference is llama.cpp itself, instrumented, because a bf16 reference would bury a mistake under its own quantization error. For `pockettts/`, `stt/`, `qwen3tts/`, `krea2/` and `laya/` it is PyTorch, layer by layer.

### Who made this

Golem is directed by one developer, who decides what gets built, sets the constraints (pure Go, no cgo, parity with the reference before anything ships), settles the trade-offs and reviews the work.

The code itself was written by an AI agent, [Claude](https://claude.com/claude-code), under that direction, with some of the Bonsai 2 work by Gemini. The git history says so on the commits.

That is why the checks above exist. An agent will happily produce a layer that runs, returns plausible tokens and is quietly wrong in the fourth decimal place, and reading the diff does not catch that. Recorded activations do. Judge golem as you would any dependency you did not write: run the tests, check the numbers, read the parts you are about to trust.

## Project structure

- `cmd/golem-cli`, `cmd/golem-server`, `cmd/pocket-tts`, `cmd/qwen3tts`, `cmd/krea2`, `cmd/flux3`, `cmd/wan`, `cmd/laya`, `cmd/yue2`, `cmd/golemquant` are the main commands.
- `engine/` reads the architecture out of a GGUF and opens the engine that implements it.
- `gemma/`, `qwen/`, `qwen35/` (Qwen3.8 and Bonsai 2) and `qwen4/` are the language models, `nomic/` the embedder, `laya/` the decisions.
- `pockettts/`, `qwen3tts/`, `stt/` and `voxtral/` are speech, `yue2/` is music.
- `krea2/`, `flux3/` and `wan/` are pictures and video, `tha3/` and `face/` the animated character, `wav2vec2/` the audio encoder behind talking videos.
- `nn/` and `vk/` are the shared kernels: quantized AVX2 and NEON, and Vulkan compute.
- `compress/` is the `.golem` format: calibration, the pair-trellis codec, and the conversion pipeline.
- `grammar/` is GBNF and the JSON Schema converter that feeds it.
- `internal/kyutai/` is the Mimi codec, shared by both directions of speech.
- `tensors/`, `token/`, `chat/`, `sample/`, `audio/`, `imageio/` are the rest of the shared layer.
- `ref/` is what recorded each test fixture, and how to record it again.

## Tests

```bash
go test ./...       # correctness on every model and the card, about 17 minutes
```

Weights are not in this repository, and every test that needs one skips cleanly when it cannot find it, which is why the same command is safe on a machine with no models and no card, and why CI runs it.

**Use `-p 1` if you have a GPU.** Several packages put whole models on the card, and two at once want more than 16 GB. Anything slower than thirty seconds waits behind `GOLEM_FULL_TEST=1`; [CONTRIBUTING.md](CONTRIBUTING.md) says which tests those are and why.

## Contributing

The thing we need most is **ARM benchmarks**. The arm64 kernels are correct and tuned by nobody: written and verified under emulation, never once timed on real hardware. If you have Apple Silicon or a Graviton instance, run [`./benchmark-arm.sh`](benchmark-arm.sh) and share what it prints.

After that, bug reports (especially a parity test failing on your setup) and NEON tuning. [CONTRIBUTING.md](CONTRIBUTING.md) has the rest.

## License and credits

Golem is [MIT Licensed](LICENSE).

The studio's Avatar tab ships a character and a voice of its own: Morgane,
generated with Krea 2, and nyx, both golem's author's, shared under CC BY 4.0
with THA3's converted weights as assets of the `face-assets` release. Talking
Head Anime 3's weights are by Pramook Khungurn, CC BY 4.0, converted to
safetensors; the eye upscaler is Real-ESRGAN's, BSD-3-Clause.

Standing on the shoulders of giants: [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp), [Kyutai Pocket TTS](https://github.com/kyutai-labs/pocket-tts), [Google Gemma](https://ai.google.dev/gemma), [Krea](https://www.krea.ai) and [ComfyUI](https://github.com/comfyanonymous/ComfyUI), [Convai Innovations' Laya](https://huggingface.co/convaiinnovations/laya), [QTIP](https://github.com/Cornell-RelaxML/qtip) for the bitshift trellis under `.golem`, and [FreeToken](https://arxiv.org/abs/2608.16157), which asked the expert-caching question first and answered it differently.
