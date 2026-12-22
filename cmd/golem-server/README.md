# golem-server

An OpenAI-compatible API over a GGUF, on the CPU or — with `-vulkan` — with the
model's blocks and logit head on a Vulkan device. Gemma 4, Qwen3 or Qwen3.8:
the file declares its own architecture and `engine/` opens whichever implements
it, so this command names none of them, and tools work on all three.

```bash
go build ./cmd/golem-server
./golem-server -model gemma-4-E2B-it-QAT-Q4_0.gguf -addr 127.0.0.1:8080
./golem-server -model Qwen3-4B-Q4_0.gguf -addr 127.0.0.1:8080
```

Started on one model, as above, the server holds it and the request's `model`
field routes nothing. Started on a directory with `-models`, it serves every
model there on demand and `model` picks one: see [Models on demand](#models-on-demand).
`/v1/models` reports what it serves.

The endpoints:

| | |
|---|---|
| `POST /v1/chat/completions` | a conversation, streamed or not, tool declarations included |
| `POST /v1/audio/transcriptions` | audio transcription (WAV, MP3, FLAC), streamed or not, using Kyutai STT or Voxtral Realtime (requires `-stt`) |
| `POST /v1/audio/transcriptions/stream` | live transcription: raw PCM in as it is spoken, text out as it is heard (requires `-stt`) |
| `POST /v1/audio/speech` | speech synthesis in OpenAI's shape, WAV or PCM, streamed or not, a shipped voice or one cloned from a clip (requires `-tts`) |
| `GET /v1/audio/voices` | the checkpoint's voices and whether it clones (requires `-tts`) |
| `POST /v1/embeddings` | OpenAI's embeddings, float or base64 (requires `-embed`) |
| `POST /api/embed`, `POST /api/embeddings` | ollama's two embedding endpoints, so a client pointed at ollama needs only the port changed (requires `-embed`) |
| `POST /v1/systemone` | typed questions about a state in Jev's shape, so a Jev or laya-serve client needs only its base URL changed: answered by Laya with `-laya`, by the chat model otherwise |
| `POST /synth` | song synthesis with YuE2, returning a job ID (requires `-yue2`) |
| `GET /job` | poll job status or fetch multipart audio, replay JSON and latents (requires `-yue2`) |
| `POST /job` | cancel a synthesis job (requires `-yue2`) |
| `GET /health` | server health check (requires `-yue2`) |
| `GET /props` | server capabilities, model context and request defaults (requires `-yue2`) |
| `GET /v1/models` | the loaded models, for clients that probe at startup |
| `GET /busy` | what holds the server, `{"busy", "why"}`: a song generating, or finished and not fetched; a synthesis ("speaking") or a live transcription ("transcribing") |
| `POST /busy/cancel` | give that work up: the songs generating, or when none is, the unfetched results; the synthesis and the live transcription |

## Models on demand

```bash
./golem-server                             # then open http://127.0.0.1:8080/
./golem-server -models /mnt/data/dev/ComfyUI   # reuse a ComfyUI install's files
```

Started with no model and no directory, the server serves
`$XDG_DATA_HOME/golem/models` (`~/.local/share/golem/models` by default),
made at first start, and says so. `-models DIR` or `GOLEM_MODELS` chooses
another; any family flag, or its variable, starts the server on that one
model as before.

With `-models DIR` (or `GOLEM_MODELS`), the server loads no model at start. A
request names the one it wants in `model`, one of the ids `/v1/models` lists,
and the server loads it in a child process, after putting away the one before:
the card holds one model at a time, and killing the child gives all of it back.
A request without a known `model` gets its route's family (a picture route, the
picture model loaded or the first one on disk).

A request for another model than the loaded one waits: what is in flight
finishes, the child is replaced, then every request waiting for the new model
goes. A stream of requests for the loaded model does not keep the others
waiting. A request waits at most `-switch-timeout` (10 minutes) and is then
answered 503.

A song outlives its request: `/synth` answers at once, the song generates
behind it, and its result waits for `GET /job?…&result`. Before replacing a
child, the server asks its `GET /busy` every second and waits while a song
generates, or while one finished less than ten minutes ago has not been
fetched. It never gives a song up on its own: the studio shows the wait and
offers to cancel the song (or drop the result), and "Free the card" goes past
it. A request that times out meanwhile is told what holds the card.

A request may name several models at once, to be loaded together in one
child: `"model": ["bonsai-2-27b", "kyutai-stt", "nomic-embed-v2"]`, or the same
as one string, `"bonsai-2-27b+kyutai-stt+nomic-embed-v2"`, which any OpenAI
client can send. While that group is in the card, a request naming the group
or any one of its models goes straight to it: an embedding for
`nomic-embed-v2` does not put the chat model away. A group takes one model of
each family (two chat models are refused with 400), and the families the
engine cannot hold in one process (video or music with a chat model) fail to
start with the child's own message. `/v1/models` marks every model of the
group `loaded`.

After `-idle` (30 minutes) without a request, while no song, synthesis or
live transcription runs and no other model is waiting, the child is put away
and the card is free for other programs; the next request loads its model
again. `-idle 0` keeps the model until another is wanted.

Changing model costs the new model's load: about a second and a
half for Qwen3 4B, under a second for Krea 2, whose DiT is read at its first
picture, measured on an RX 9070 XT from the page cache.

The models it knows are a catalogue in the binary (`studio/catalog.json`): each
file pinned to a Hugging Face commit with its size and SHA-256, laid out the
way ComfyUI lays them out, so that pointing `-models` at a ComfyUI directory
uses its files. Any other GGUF in `DIR/gguf/` whose architecture golem runs is
served too, as `found:<file name>`.

A catalogued file missing from `DIR` but already in the local Hugging Face
cache (`HF_HUB_CACHE`, `HF_HOME/hub` or `~/.cache/huggingface/hub`) is linked
rather than downloaded: a large file is recognised by its blob, which the
cache names by its SHA-256, a small one (64 MiB at most) by hashing it. The
cache is only read; the link is made inside `DIR`, and a broken one (the
cache emptied) reads as missing.

At `/` the studio, a page, lists the models by family, downloads the missing
ones (resumed after a cut, checked against the catalogue's hash), and tries
every family, each tab with the figures of the request just made: chat
(tokens a second), pictures (sampling time, Krea 2's speed by precision),
video and talking head (total and a sampling step), music (real-time
factor), speech (a shipped voice or a clip, played as it streams; real-time
factor), voice (what you say written as you say it, then read back by a voice
or by your own, copied from it; the two models are chosen in the tab and
loaded together), transcription, live from the microphone or from a file sent as fast
as the model takes it, which is how the tab measures its speed, embeddings
(milliseconds a text, the cosine of two texts) and decisions (Laya or a chat
model, milliseconds and every option's probability). Pictures and video
stack up to four LoRAs from `DIR/models/loras` (`GET /studio/api/loras`).
The last 50 outputs are kept in the browser (IndexedDB), with their
parameters: each can be downloaded, replayed (its tab filled, same seed) or,
for a picture or a voice, used as the input of Video or Talking head.
Nothing of it is kept on the server. A browser cannot stream a request
body over HTTP/1.1, so the page feeds the live route through
`/studio/api/listen`: it opens a session, posts the microphone every 200 ms,
and reads the words as server-sent events; a session no audio reaches for ten
seconds is ended. A live transcription or a synthesis shows in the wait for a
model change like a song does, with the same offer to end it. Downloads are allowed when the server listens on the
loopback only; `-downloads` allows them elsewhere. A model whose licence must
be accepted first (FLUX 3) needs the licence accepted on Hugging Face and
`HF_TOKEN` in the server's environment; golem sends the token to
huggingface.co only and keeps it nowhere.

`-context` and `-parallel` pass to the chat models; `-vulkan=false` keeps them
on the processor. The family flags (`-model`, `-krea2`…) cannot be given with
`-models`: started on one model, the server works as it always has.

### The studio's API

The page drives the server through `/studio/api/`, and so can any other
client. A change (POST, DELETE) whose `Origin` is another host is refused
with 403, and a POST body must be `application/json` (415 otherwise), the
microphone's pieces excepted: no other site's page can act on the studio.
Refusals are JSON, `{"error": {"message": …}}`, as on the model routes.

| route | what it does |
|---|---|
| `GET /studio/api/catalog` | every model, catalogued or found, with what is on disk: `{"entries": [...], "downloads_allowed": bool, "root": DIR}` |
| `POST /studio/api/load` `{"id": …}` | puts that model, or a group (`"a+b"`), in the card and answers the child's state once it is ready; 404 for an unknown id, 424 when its files are missing |
| `POST /studio/api/stop` | frees the card; answers the child's state |
| `POST /studio/api/busy/cancel` | gives up what keeps the child busy (the songs generating, or else the results nobody fetched); answers the busy state |
| `GET /studio/api/log` | the child's last 200 lines: `{"lines": [...]}` |
| `POST /studio/api/download` `{"id": …}` | starts or resumes a model's download: 202, 403 when downloads are off, 404 for an id not in the catalogue, 507 when the disk is short |
| `DELETE /studio/api/download/{id}` | cancels it: 204 |
| `POST /studio/api/verify/{id}` | hashes the model's files against the catalogue: `{"ok": bool, "checked": n, "error": …}` |
| `GET /studio/api/loras` | the LoRAs in `DIR/models/loras`: `{"loras": [{"name", "size"}]}` |
| `GET /studio/api/events` | server-sent events, below |
| `POST /studio/api/listen?model=…` | opens a live transcription: `{"id": …}`; 409 while another runs |
| `POST /studio/api/listen/{id}/audio` | a piece of microphone, as `application/octet-stream`, the live route's PCM, 1 MiB at most: 204, 410 once ended |
| `GET /studio/api/listen/{id}/events` | the live route's NDJSON lines as server-sent events, each numbered so that a reconnecting `EventSource` (`Last-Event-ID`) resumes after the last it saw; the stream ends with the transcription |
| `POST /studio/api/listen/{id}/end` | ends the audio; the final text follows on the events: 204 |
| `GET /studio/api/listen/{id}` | `{"id", "running": true}` while it runs, 404 after |
| `GET /studio/face/{name}` | the face demo's files once `tha3` is downloaded: `morgane.png`, `morgane_hd.png`, `nyx.wav` |

A catalogue entry is `id`, `family`, `name`, `notes`, `licence` (`name`,
`url`, `gated`), `card_gb` (what it takes of the card), `files` (`url`,
`dest` under `DIR`, `size`, `sha256`), the speech entries' `voices`,
`default_voice`, `clone`, `clip_seconds`, `needs_voice_text` and `languages`,
`page_cache` (the model reads its file all along, so loading it drops the
files of the models put away from the page cache), and its `status`: `present`, `missing` (the dests), `missing_bytes`, and of
those what the Hugging Face cache holds, `cached_files` and `cached_bytes`.
The listing checks sizes only; `verify` reads the hashes.

The child's state is `{"id", "members", "state", "since", "error",
"load_seconds"}`, `state` one of `stopped`, `starting`, `ready`, `stopping`,
`failed`, and `members` the models of the group in the card. The busy state
is `{"id", "next", "why"}`: the child, the model waiting for the card, and
the child's own words (`"1 song running"`), `why` empty when nothing waits.

Each event of `/studio/api/events` is one `data:` line of JSON,
`{"kind", "data"}`. A new listener first gets the state as it is (a `child`,
a `busy`, and a `download` for each download known), then:

| kind | data |
|---|---|
| `child` | the child's state, at every change |
| `busy` | the busy state, when a change of model starts or stops waiting |
| `download` | `{"id", "state", "file", "done", "total", "rate", "error", "licence_url"}`; `state` one of `queued`, `running`, `done`, `failed`, `cancelled`, `rate` in bytes a second, `licence_url` set when a gated file was refused |
| `catalog` | the id of a model whose download just finished: list the catalogue again |
| `idle` | `{"id", "after"}`: the card was freed after that long without a request |

A listener that does not keep up loses events; the next one, or a reload,
brings it level.

## Tools

Declare them the way the API declares them, and the calls come back the way it
returns them:

```bash
curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is the weather in Lyon?"}],
  "tools": [{"type": "function", "function": {
    "name": "get_weather", "description": "Current weather in a city.",
    "parameters": {"type": "object",
      "properties": {"city": {"type": "string", "description": "The city."}},
      "required": ["city"]}}}]}'
```

```json
{"choices":[{"index":0,"message":{"role":"assistant","content":"",
  "tool_calls":[{"id":"call_1","type":"function",
    "function":{"name":"get_weather","arguments":"{\"city\":\"Lyon\"}"}}]},
  "finish_reason":"tool_calls"}]}
```

Running the function is the client's part. Send the result back as a `tool`
message carrying the call's `tool_call_id`, as the protocol has it, and the
model speaks on inside the same turn — that is the template's own rule, not a
choice made here.

Streamed, a call never arrives in fragments. Prose leaves as it is drawn; from
the moment `<|tool_call>` appears the output is held back, and the whole call
leaves in a single `tool_calls` delta once it has closed. OpenAI's API allows
fragments and clients do reassemble them, but half a function's arguments is a
thing nothing can check.

## Reasoning

What the model thinks before it answers leaves in `reasoning_content`, where
llama-server puts it, and never in `content`: Gemma's thought channel
(`<|channel>thought` … `<channel|>`) and Qwen's `<think>` … `</think>` alike.
Streamed, it arrives as `reasoning_content` deltas while it is drawn. The
markers themselves never leave, nor do the newlines the template writes around
them. A thought left open when the answer ends is reasoning to the end, as the
template reads it back.

The server never asks for thinking, and Gemma's template closes an empty
thought channel at the end of the prompt. The 12B sometimes opens one anyway;
it is dropped here rather than sent to the client as prose.

## Several conversations, in one pass

`-parallel` is how many conversations the server holds at once, and they are
answered together rather than in turn. Each slot is a KV cache holding its own
conversation; the context is cut rather than multiplied, as llama.cpp's
`--parallel` cuts it, so `-context 4096 -parallel 2` is two conversations of
2048 positions and the memory is what it was.

What makes them cheap together is that they go through the model together. One
goroutine owns the weights, and whatever is waiting when it builds a pass goes
into that pass: four conversations each wanting one token are four tokens in
one read of a gigabyte of weights, rather than four reads. That is llama.cpp's
continuous batching, and on this engine it is worth this much — Gemma 4 E2B on
an eight-thread i7-9700K, clients asking for 64 tokens each at once:

| clients | tokens a second, all together |
|---|---|
| 1 | 20.7 |
| 2 | 34.7 |
| 4 | 54.2 |
| 8 | 73.8 |

Against llama.cpp's own server on the same machine and the same file
(`llama-server -dev none -ngl 0 -t 8 -c 4096 -np 4 -cb`), three rounds, a
different prompt every round so that neither server is answering out of a
cache it filled a moment ago:

| clients | golem | llama-server | golem ÷ llama-server |
|---|---|---:|---|
| 1 | 20.7 t/s | 20.3 | ×1.02 |
| 2 | 34.7 | 33.1 | ×1.05 |
| 4 | 54.2 | 60.5 | ×0.90 |
| 8 | 73.8 | 72.9 | ×1.01 |

Where the four-client deficit is, exactly: `GOLEM_DEBUG_BATCHES=1` over that
run says the batches are as wide as they can be — 63 of the 67 passes carried
all four conversations, 3.88 on average — and that a pass with its head takes
60ms. What is left is the 655ms spent reading the four prompts, which is not
scheduling but the rate this engine reads prompts at. Generation is at parity;
the prompt is the half that is behind, which `gemma/README.md` already says.

The engine's own figure for generation, without a server around it, is
`TestMixedBatchCost` in `gemma/`: 21.4 tokens a second for one conversation,
42.3 for two, 73.3 for four, 104.1 for eight.

Two things bound it. Generation is limited by reading the weights, so the first
conversations added are nearly free and the later ones are not — by eight, the
arithmetic is what is left. And the output head is the largest matrix in the
model: it is read once for every state being scored in a pass, which is why the
scoring travels with the pass rather than after it.

### On the card

`-vulkan -parallel N` batches the same way. The caches are cut the same way
too: one ring a conversation, laid end to end in the buffer a block already
had, with the slot travelling beside the position in `vk/attention.go`'s
position buffer — so the card holds N conversations for the memory one of N
times the context held. `TestMixedBatchCostVulkan` in `gemma/`, the 26B A4B on
an RX 9070 XT:

| conversations | pass | head | tokens a second |
|---|---|---|---|
| 1 | 11ms | 1ms | 82.1 |
| 2 | 14ms | 2ms | 125.9 |
| 4 | 14ms | 5ms | 211.4 |
| 8 | 22ms | 9ms | 255.0 |

Taken from four hundred and forty-eight positions of context, because a token
drawn at position 64 costs 7.6ms on this model and one drawn at 512 costs
14.1ms — the attention reads everything before it, and a table taken at the
shallow end would say a number no server ever sees.

That is 1.53, 2.57 and 3.11 of one conversation. What keeps it from being two,
four and eight is that generation is limited by reading the weights only while
there is nothing else to do: by eight columns the arithmetic and the head are
what is left.

A mixture had a threshold in the way of this. It answers a single column by
reading the eight matrices that column routed to, and a prompt by reading each
expert once for the columns that chose it — and it used to switch to the second
at two columns, so a token drawn for each of two conversations read a hundred
and twenty-eight experts to answer sixteen pairs. The two costs cross near
thirty-two on this checkpoint, which is where `vk/mixture.go`'s `byExpertFrom`
now sits; the by-column kernels take a column offset so they can answer a
handful of columns rather than one.

The scores kernel is what limits how a pass may be mixed. It answers
thirty-two columns to a workgroup off the keys of the union of their ranges,
and two conversations cannot share that scratch — a position means a different
entry of the cache in each. So a pass is cut into runs of one conversation
before the tiles are laid out. A prompt is one run and tiles as it always did;
a token drawn for each of four conversations is four runs of one column, which
is the shape generation has anyway.

How wide a pass may be is the other thing the card changes. A prompt is read in
chunks of thirty-two positions on the processor, because past sixty-four the
activations stop fitting in its caches; a card is idle at that width and reads
a prompt some five times faster at two hundred and fifty-six. Positions a
second by the width, the same 26B on the same card:

| width | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|
| positions a second | 950 | 2044 | 3797 | 4981 | 5486 |

`Runner.PassWidth` is which of the two this server uses, and `main.go` asks the
model where its blocks are and says so once. Five hundred and twelve is the
widest the stack carries and also the longest pass — 93ms, against 51ms at 256
— so a conversation waiting on its next token waits that much longer for one
that is reading a prompt. That wait is a fraction of a prompt, once; the rate
is every prompt.

End to end, through the API, with prompts of about five hundred and forty
tokens and nothing else on the card:

| | prompt | drawn |
|---|---|---|
| one client | 4055/s | 75.3/s |
| two clients, each | ~2130/s | ~57.8/s |
| two clients, together | ~4260/s | ~115.6/s |

The prompt figure was 804/s before the width followed the device, and two
clients drew 100/s together before the mixture's threshold moved.

Qwen3.8's pipeline holds its slots the same way, with one difference: a delta
net keeps a state matrix a head rather than a ring, so a slot's share of the
buffer is a whole copy of every recurrence. The slot travels beside the
position all the same, and a pass carries several conversations, a run of
columns each; only the recurrences and the scores are dispatched a run at a
time. Bonsai 2 27B, one token for each conversation drawing:

| conversations | pass | head |
|---|---|---|
| 1 | 22ms | 1.6ms |
| 2 | 24ms | 2.6ms |
| 4 | 33ms | 3.9ms |
| 5 | 44ms | 5.7ms |

Five clients drawing two hundred tokens each went from 36.5 tokens a second
together, when every conversation was a pass of its own, to 79.6. Past four
the ternary mat-vec stops being a reading of the weights and becomes
arithmetic, which is where the next gain is.

### Waiting for a pass

The runner waits a fraction of a pass — an eighth of what the last one took, at
most two milliseconds — for the other conversations in flight to arrive before
going without them. A lone client cannot feel that; a second client is worth
far more than it costs.

`GOLEM_DEBUG_BATCHES=1` says what went into each pass, which is how the table
above was checked rather than assumed.

Which slot answers is decided as llama.cpp's server decides it. The free slot
whose tokens share the longest prefix with this prompt wins, provided the
shared part is a tenth of the prompt or more; failing that, a slot holding no
conversation; failing that, the one nobody has come back to in longest. Three
requests measured on a Qwen3 0.6B — Alice's conversation, Bob's, then Alice's
next turn:

| | Alice's second turn costs |
|---|---|
| `-parallel 1` | 59 positions: Bob's conversation had taken the cache |
| `-parallel 2` | 21 positions: the added turn, and nothing else |

A request that waited for a slot — all of them held — says so in its log line,
next to the slot that answered it:

```
POST /v1/chat/completions 200 284 bytes in 139ms — slot 0 — 21 prompt in 37ms (566.4/s), 8 drawn in 102ms (78.65/s), length
```

A client that hangs up while queued takes its request with it, and never
reaches a slot.

## The cache across stateless requests

`/v1/chat/completions` carries the whole conversation every time; the cache does
not want to be rebuilt every time. So the server remembers which tokens sit in
the cache, compares them with the prompt it just rendered, and prefills only the
divergence. A conversation growing by one exchange costs one exchange.

Rewinding is where it gets particular. A sliding-window block keeps its keys in
a ring of C slots, the window and one pass more, position p in slot `p mod C`.
Writing up to position Q and then going back to P has overwritten the slots of
positions up to `Q-C`, and some of them can still be visible from P. The server
remembers which position each slot last received and resumes at the latest
position whose window is intact, feeding everything after it again. A rewind
that wrapped nothing feeds only the divergence, and appending, the common case,
rewinds nothing.

A recurrent model cannot rewind at all: a delta net's state has read every
position it holds, and there is no taking one back out. A prompt that parts
from what a slot holds used to be read again from nothing. So a slot keeps a
few copies of its state, `-checkpoints` of them, taken where a prompt parted
from the one before it and every thousand and twenty-four positions of a long
one, and a prompt that parts starts from the latest copy it shares. The
attention's keys below that position are still the conversation's own; the
copy is all it takes. A copy is a hundred and fifty-one megabytes on the 27B,
and the card grants fewer than asked when they would push the head off it.

What it is worth is what a village is: five characters, each asked a prompt
that starts with the same long sheet and then says what is happening now,
which is new every time. Fifteen answers on Bonsai 2 27B took 196 seconds and
44 with the copies, the median wait from 61 seconds to 8.6: after its first
turn a character's prompt is read from where its sheet ends, four hundred
positions where it was three thousand eight hundred.

`-cache-ttl` bounds how long a conversation's tokens stay in memory. Say plainly
what it does not do: the cache is allocated once at startup and this frees none
of it. What it does is stop the server from holding one client's conversation
indefinitely, and give the next request a clean state. `0`, the default, never
forgets.

## A client that hangs up

Cancelling a request stops the drawing. With one model behind one lock, an
answer nobody is waiting for is not merely wasted: it is the next request's
wait. The generation loop watches the request's context and returns as soon as
the connection is gone.

## Where the time goes

Every request leaves a line on standard error, split between the two halves of
the wait — they have nothing in common and nothing to gain from being added up:

```
POST /v1/chat/completions 200 268 bytes in 51.31s — 3919 prompt in 51.226s (76.5/s), 2 drawn in 70ms (28.70/s), stop
```

A first call carrying a large system prompt and a page of tool declarations is
almost entirely prefill, and prefill is the slower half of this engine. The
cache is what pays it back: the next turn of that conversation shares the whole
prefix and reads only what was added. A client that rewrites the head of its
conversation between turns — an hour stamped into the system message, tools
reordered — diverges at position zero and repays the whole prompt every time.
The `prompt` figure in the log says which of the two is happening.

Sixteen, sixty-four, and up to five hundred and twelve positions per batch were
measured against thirty-two on this engine, and thirty-two won every time: at
3919 positions, 76.2/s against 71.7 at sixty-four and 46.4 at five hundred and
twelve. Past that the activations stop fitting in the caches.

## An answer a schema can read

`response_format` in its two shapes, and llama-server's `grammar` field beside
them:

```bash
curl -s localhost:8080/v1/chat/completions -d '{
  "messages": [{"role": "user", "content": "Lyon, please."}],
  "response_format": {"type": "json_schema", "json_schema": {"name": "city", "schema": {
    "type": "object",
    "properties": {"city": {"type": "string"}, "population": {"type": "integer"}},
    "required": ["city", "population"],
    "additionalProperties": false}}}}'
```

`{"type": "json_object"}` asks for any JSON value at all; `"grammar": "root ::=
…"` asks for whatever the GBNF describes. A request carries one of them, never
two.

The token that would break the document is refused before the draw, and the turn
cannot end while the braces are open. A schema that does not compile, a grammar
that does not parse and a request carrying both are refused with a 400 before a
slot is taken: a request that will not be answered has no business waiting
behind one that will.

The vocabulary a grammar reads through is decoded on the first request that asks
for one and shared by every request after. A server nobody asks a schema of
never builds it.

The four penalty fields — `repeat_penalty`, `repeat_last_n`,
`frequency_penalty`, `presence_penalty` — are llama.cpp's, and the window is
seeded with the prompt before the first draw, as llama-server does.

A model that reasons answers without it unless the request asks,
llama-server's way: `"chat_template_kwargs": {"enable_thinking": true}`. The
reasoning then streams apart, as `reasoning_content`.

## Log-probabilities

`"logprobs": true` writes OpenAI's `choices[0].logprobs.content`: every token
of the answer, its log-probability under the model before any penalty or
grammar, and its bytes. `top_logprobs`, 0 to 20, adds that many of the
likeliest tokens at each step. It is read on an answer that is not streamed,
and refused on one that is.

## What it refuses

With a 400 and OpenAI's error envelope, rather than answering something else:
`n` above 1, `logprobs` on a streamed answer, `top_logprobs` without
`logprobs` or past 20, `tool_choice` beyond `auto` and `none`, a conversation
with no message, a tool result answering no call, and a prompt longer than
`-context`. In a schema: `pattern`, a numeric bound, and a `$ref` into another
document — each by name, because a constraint silently dropped is worse than a
request refused.

Not implemented at all: `/v1/completions`, embeddings.

Pictures and recordings are served when the model was opened with `-mmproj`,
and refused by name when it was not. A turn's content may be an array of parts:
an `image_url` carrying a `data:` URI or a path on the server's own filesystem,
and an `input_audio` carrying bare base64 or such a path. An `http` URL is
refused on purpose — a server that fetches what a prompt names is a server that
can be aimed.

## Speech to text

When started with `-stt <dir or file>` (or `GOLEM_STT`), `golem-server` serves `POST /v1/audio/transcriptions`. `-stt` names a directory for Kyutai STT, or a GGUF file for Voxtral Realtime ([`voxtral/README.md`](../../voxtral/README.md)); the routes are the same. Voxtral carries one transcription at a time, the next waits. `-stt-cpu` keeps the transcription on the processor when `-vulkan` is there for the rest.

```bash
# Standard transcription:
curl -s http://localhost:8080/v1/audio/transcriptions \
  -F "file=@clip.wav" \
  -F "model=stt"

# Streaming transcription:
curl -s http://localhost:8080/v1/audio/transcriptions \
  -F "file=@clip.wav" \
  -F "model=stt" \
  -F "stream=true"
```

### Live

`POST /v1/audio/transcriptions/stream` reads its body as it comes: raw
16-bit little-endian mono PCM at 24 kHz (`?rate=` other than 24000 is
refused), sent as the person speaks. The answer is NDJSON written as the
model hears: `{"text": …}` a segment, then `{"final": …}` once the body ends,
or `{"error": …}`. One at a time: a second waits two seconds for the first
to end (one just cancelled takes a moment to close), then gets a 409.

```bash
ffmpeg -loglevel error -i clip.wav -f s16le -ar 24000 -ac 1 - |
  curl -sN -X POST -T - -H 'Content-Type: application/octet-stream' \
    http://localhost:8080/v1/audio/transcriptions/stream
```

A browser cannot send a request body as a stream over HTTP/1.1; the studio
page goes through `/studio/api/listen` instead (see the studio).

## Text to speech

Started with `-tts <dir>` (or `GOLEM_TTS`), `golem-server` speaks. The
directory is told by its files: Pocket TTS (`languages/<language>/…`, as
Kyutai's repositories lay it out) or Qwen3-TTS 12 Hz 1.7B Base
(`config.json`, `model.safetensors`, `speech_tokenizer/`).

```bash
curl -s http://localhost:8080/v1/audio/speech \
  -d '{"input": "Bonjour tout le monde.", "voice": "estelle"}' -o out.wav
```

| field | |
|---|---|
| `input` | the text, required |
| `voice` | a voice of `/v1/audio/voices`; an unknown name gets the default, and `X-Voice-Used` says which. Or a clip: base64 WAV, or a `data:` URL, any rate, 5 to 30 s (24 s for Qwen3-TTS), used for this request and kept nowhere |
| `voice_text` | what the clip says; required by Qwen3-TTS, ignored by Pocket TTS |
| `response_format` | `wav` (default) or `pcm` (16-bit mono, rate in `X-Sample-Rate`); anything else is a 400 rather than WAV under another name |
| `speed` | 0.5 to 3, through ffmpeg's `atempo`; ffmpeg must be on `PATH` for any speed but 1 |
| `stream` | `true`: audio sent as it is made; a WAV then has the unknown-length header |
| `lang_code` | Qwen3-TTS: `french`, `english`… or `fr`, `en`…; Pocket TTS speaks its one language |

Pocket TTS runs on the processor, faster than real time. Cloning needs the
weights of `kyutai/pocket-tts` (gated); `kyutai/pocket-tts-without-voice-cloning`
speaks its shipped voices only. Qwen3-TTS has no shipped voice: every request
carries its clip and transcript, and it wants `-vulkan` to keep up.
Its frame cap, which ends an utterance the model never ends, shows as
`X-Capped: true`.

One utterance at a time; the next waits.

## Embeddings

With `-embed <file>` (or `GOLEM_EMBED`), a nomic-embed-text-v2-moe GGUF — the
one ollama pulls as `nomic-embed-text-v2-moe` — answers three endpoints. It may
sit beside a conversation model and an STT, or alone:

```bash
./golem-server -embed nomic-embed-text-v2-moe.f16.gguf -addr 127.0.0.1:11434

curl -s localhost:11434/v1/embeddings -d '{"input": ["search_query: golem", "search_document: a Go engine"]}'
curl -s localhost:11434/api/embed     -d '{"model": "nomic-embed-text-v2-moe", "input": "search_query: golem"}'
```

Each keeps the manners of the API it copies, because clients depend on them:

- `/v1/embeddings` answers unit vectors, as floats or — what OpenAI's own
  client asks for unless told otherwise — as base64 of little-endian float32.
  A text past the model's 512 positions is refused, as OpenAI and llama-server
  refuse it.
- `/api/embed` answers unit vectors and cuts a text that is too long, unless
  the request says `"truncate": false`.
- `/api/embeddings`, ollama's older endpoint, answers one vector, not
  normalized, as ollama does.

`dimensions`, on the first two, keeps a prefix of the vector and renormalizes
it: the checkpoint is trained so that a prefix is a vector.

A request's texts go through the model in one pass, and so do the texts of
requests that arrive while a pass is running: they wait for it, and are carried
together by the next. A pass that would carry only a few sentences waits up to
three milliseconds for more, because its cost is mostly fixed. With `-vulkan`
the embedder's blocks go on the card, beside whatever else is there.
`nomic/README.md` has the speed against llama.cpp and ollama, on the processor
and on the card, and the vectors against both.

## Pictures

With `-krea2 <dir>` (or `GOLEM_KREA2`), a ComfyUI directory holding Krea 2's
three files, it draws pictures at `/v1/images/generations`, alone or beside
the rest. `krea2/README.md` says what it draws and how close to ComfyUI.

```bash
./golem-server -krea2 /mnt/data/dev/ComfyUI -krea2-keep -addr 127.0.0.1:8083

curl -s localhost:8083/v1/images/generations \
  -d '{"prompt": "a red fox in the snow, photo", "size": "768x1024", "seed": 5}'
```

It is OpenAI's endpoint with what the ComfyUI mobile front sends beside it:
`negative_prompt`, `steps` (8), `cfg` (1, which never reads the negative
prompt) and `seed` (drawn when absent or -1). The answer is one picture as
`b64_json`, a PNG, the `seed` that drew it, and `timings`: where the time went,
in milliseconds (`encode_ms`, `load_ms` for the DiT when it was not on the
card, `sample_ms`, `decode_ms`, `total_ms`). `n` above 1 and
`response_format: url` are refused. One picture is drawn at a time.

`speed` (Krea 2, from text) trades the seed's picture for time: `ramp` draws
the first steps at a smaller size and is about a third faster at 768 × 1024;
`normal`, the default, is the picture ComfyUI draws.
`krea2/README.md` has the measures.

For Krea 2, `precision` selects the arithmetic of the DiT projections independently
of `speed`. Use `fp16` (default), `fp8_dynamic` (scales each activation tile), or
`fp8_native` (direct E4M3 conversion). Both FP8 modes require Vulkan FP8
cooperative matrices and accumulate in FP32. Projections with a LoRA correction
keep their fused FP16 kernel. A fixed seed can produce different details at each
precision. The API returns HTTP 400 for an unsupported precision. At
768 × 1024, `fp8_dynamic` samples 6 % faster than `fp16` and `fp8_native` 24 %
faster; `krea2/README.md` has the measures.

```json
{"prompt":"A sailboat at sunrise","size":"768x1024","steps":8,"speed":"ramp","precision":"fp8_native"}
```

`-krea2-keep` leaves the twelve-gigabyte DiT on the card between pictures;
without it each picture reads it again, which is most of its time when the
file is not in the page cache.

## Decisions

`POST /v1/systemone` is the endpoint TypeSafe Jev and Laya's own `laya-serve`
answer on, with the same request and the same answer: a state, typed
questions about it (`choice`, `score`, `noul`), and every option of every
question with its probability. Two models can answer it.

### With Laya

With `-laya <dir>` (or `GOLEM_LAYA`), a Laya checkpoint directory as Hugging
Face ships it, Laya answers, whatever else the server carries.
`laya/README.md` says what the model is and how close to PyTorch.

```bash
./golem-server -laya convaiinnovations/laya -vulkan -addr 127.0.0.1:8000

curl -s localhost:8000/v1/systemone -d '{
  "state": {"document": "I was charged twice. Please fix this ASAP."},
  "questions": {"billing": {"type": "noul", "instructions": "Is this ticket about billing?"}}
}'
```

Requests take turns on the model, and on an RX 9070 XT a request of three
questions and 225 positions is answered in 14 ms over HTTP once the first has
been.

### With the chat model

Without `-laya`, the model `-model` opened answers, pictures included when it
was given `-mmproj`. Nothing is drawn. Each question is written as a turn
after the state, through the model's own template with thinking off, and each
option is weighed: the sum of the log-probabilities of its tokens and of the
end of the turn after them, each read off the state before it. The end of the
turn is what keeps "heal" from being weighed as every answer that starts with
it, "heal the tank" among them. The options' weights are put through a
softmax, and the answer is Laya's shape: a choice's pick, its probabilities
and their confidence, a score's expected level, a noul's probability of Yes
against No. There is no act head, so `rl_agent` is left out.

The request takes two things Laya has no use for. `system` is a system turn
written before the state. `state` may be an array of chat completions' content
parts, `text` and `image_url` (a `data:` URI or a path on the server), read in
the order they come:

```bash
./golem-server -model gemma-4-12b-it-qat-q4_0.gguf -mmproj mmproj-gemma-4-12b-it-qat-q4_0.gguf \
  -vulkan -context 8192 -addr 127.0.0.1:8000

curl -s localhost:8000/v1/systemone -d '{
  "system": "You are the combat brain of a party.",
  "state": [{"type": "text", "text": "Rules: …"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,…"}},
            {"type": "text", "text": "Now: the boss is at 12%."}],
  "questions": {"order": {"type": "choice", "instructions": "Which order now?",
                          "criteria": {"HOLD": "keep positions", "ATTACK": "all on the boss"}}}
}'
```

The state is read once for all the questions about it, and once for all the
requests that start the same way: it is a conversation's prefix, and the slot
that holds it is chosen and kept as a conversation's is, `-parallel` and all.
Every question's words and every option are then written after the state,
each after the one before it in the cache, each turned as if it followed what
it continues (the state, or its question's words) and blind to the rest. All
of it goes through in as few passes as it fills: the room the state's last
pass leaves, then passes of its own. It takes the cache past the state by as
many positions as the questions and options hold, for the length of the
request. A model that cannot write branches like that (Qwen3) has the cache
rewound to where the state ends instead, and the options of a question
written at the same positions in turn, a pass each. Either way, put what
does not change in front of the state (persona, rules, history) and what
does, the capture and the moment, at its end.

Measured with `TestSystemOneCost` on an RX 9070 XT, Gemma 4 12B (QAT Q4_0)
with its projector, a request of about 2630 positions (a system turn, rules, a
history, a 1280×720 capture and a line) and two questions of six and five
options:

| | answered in | positions fed | before 2026-10-26 |
|---|---:|---:|---:|
| from nothing | 1.86 s | 2795 | 2.15 s |
| again, the same capture | 266 ms | 168 | 558 ms |
| again, a new capture behind the same text | 510 ms | 458 | 785 ms |

The last row is the one a client sending a capture every few seconds pays.
The capture and what follows it are read again (about 300 positions). Then
come both questions' words and options (about 160): they fill the rest of
that pass, and one pass of about forty after it. The capture is also looked
at again, about 85 ms of the 510. The right-hand column is the same test
before three changes:

- Each option past the first of a question had a pass of its own, nine of
  them. A pass of one column costs 13 ms at this depth, one of sixty-four
  74 ms, one of a hundred and twenty-eight 107 ms. A pass a column was most
  of the answer, and the passes are now filled instead.
- A pass of one column at 2700 positions cost 26 ms, not 13. The attention of
  a token walked the keys on one workgroup a head, sixteen workgroups on a
  card with sixty-four compute units. It now takes the split attention
  YuE2's tokens already used (`vk/yue2_ar.go`), thirty-two workgroups to a
  head, and a chat drawing a token deep in a conversation gets the same.
- The thirteen texts the questions are tokenized from are each the whole
  state and more. They took 42 ms one after the other, and now go side by
  side.

Gemma 4's 12B, asked with thinking off, sometimes still opens a thought and
closes it at once before answering. Weighed straight after the question, its
options then share less than a thousandth of the mass. So when the likeliest
token after a question is the first of an empty thought, the empty thought is
written and the options are weighed past it, for that question and the ones
after it; a model that answers at once never pays for the check.

The same request on E2B (QAT Q4_0) with its projector, on the same card
(`TestSystemOneCostE2B`):

| | answered in | positions fed |
|---|---:|---:|
| from nothing | 3.49 s | 2787 |
| again, the same capture | 177 ms | 160 |
| again, a new capture behind the same text | 3.00 s | 450 |

E2B's text side runs on the card, and its passes cost less than the 12B's: a
pass of 450 columns takes 137 ms. Its picture does not. The 12B's projector
is an embedder whose blocks are the language model's own, so a capture is
read on the card like the rest of the prompt. E2B's is a tower of sixteen
blocks in bfloat16, and that tower runs on the processor: 2.8 s for a
1280×720 capture. So on E2B the same capture is cheaper than on the 12B, and
a new one is not.

How close to llama.cpp, `ref/systemone/README.md` says: an option's log-probability is within 0.22 nats of llama.cpp's on E2B, on the processor or on the card, and 0.39 on the 12B on the card, its probability within 0.03, and the pick is the same.

A model whose cache is a recurrent state (Qwen3.8) cannot be rewound to weigh
one option after another, and is refused with a 422 that says so. So is a
picture sent to a server without `-mmproj`.

### Refusals

Written as laya-serve writes them, `{"detail": "…"}`, whichever model
answers: 400 for a body that is not the request, 413 past a mebibyte or
sixty-four questions, 422 for a question the model cannot be asked. Unknown
fields are ignored, `model` among them: the server carries one model.

## Songs

With `-yue2 <dir>` (or `GOLEM_YUE2`), a directory holding YuE2's GGUF files, it answers
song synthesis requests compatible with yue2.cpp's `yue-server`:

```bash
./golem-server -yue2 /mnt/data/LLMs_models/Serveurperso/YuE2-GGUF -addr 127.0.0.1:8188
```

Jobs run sequentially through a single FIFO worker. Submit with `POST /synth`,
poll status with `GET /job?id=N`, and fetch the multipart result with
`GET /job?id=N&result=1`. The result boundary is `yue2-batch-boundary` with three
parts: the replay JSON (`application/json`), the rendered WAV audio
(`audio/wav`), and the raw float32 latents (`application/octet-stream`). Only
`wav16`, `wav24`, and `wav32` output formats are supported (mp3 returns 400).
Cancel an in-flight job with `POST /job?id=N&cancel=1`.

YuE2 requires substantial VRAM at the default context of 24576 positions:
10.64 GB once open, 13.10 GB after a replay, and 15.91 GB from the first
request whose codes are drawn with guidance (`cot` off, or a `cfg_scale`
other than 1), which allocates the second cache slot and keeps it. Because of this memory footprint, `-yue2` cannot be combined
with `-model`, `-krea2`, or `-flux3` on the card.

## Faces

With `-face <dir>` (or `GOLEM_FACE`), the directory of Talking Head Anime 3's
converted networks, the server animates characters live: a picture, the
voice it speaks, an emotion a line, and frames out on the clock of that
voice. The mouth follows the voice's loudness; blinks, glances, breathing,
the head's postures, a face for each emotion and a camera that moves with
them are the server's, so a client that sends nothing still gets a living
face. It sits beside a conversation model, a transcriber, a voice and an
embedder; it takes no family that fills the card (pictures, video, songs).

`GET /v1/face/emotions` lists the eighteen emotions (`name`, `label`, the
`anchors` sentences a client may compare a sentence's embedding with), the
`instructions` that ask a model to tag its sentences (`[joy] Hello.`), and
THA3's picture `rule`.

`GET /v1/face/live` is a WebSocket, one face a connection; `?scale=1..4`
(2 by default) sizes the frames, `?background=rrggbb` lays the picture on a
colour. The client sends, as text, JSON with a `type`:

| message | |
|---|---|
| `{"type":"picture","high":false}` | the next binary message is a 512x512 PNG with a transparent background; with `"high": true` the one after it is the same picture larger, a square multiple of 512 |
| `{"type":"line","line":n,"emotion":"joy","rate":24000}` | the binary messages that follow are line n's 16-bit mono PCM, in the order they play, until `{"type":"end","line":n}`; `emotion` may be `""` to keep the face's mood, and line numbers rise |
| `{"type":"thinking","on":true}` | the face works an answer out until `false` or the next line |
| `{"type":"silence"}` | every line is dropped now: the next frame is a rest frame |

The server answers `{"type":"ready"}` once a picture is taken, and
`{"type":"error","message":…}` on a refusal, which keeps the connection and
the picture before. Each frame is one binary message: a 4-byte big-endian
length, a JSON header `{"line", "at_ms", "rest", "seq", "shut"}`, then the
JPEG. A line's frames come as fast as the card makes them, up to a second
ahead of the audio received; `at_ms` is their time on the line's audio, and
a client shows each one when its speakers play that time. Between lines,
rest frames come at 12 a second, `seq` ordering them with the line's.
`shut` says the eyes are closed, so that a client left without its server
can still blink.

Two faces at a time; a third connection is answered 429. They take the
card in turn, and on an RX 9070 XT a face makes 35 frames a second at
twice THA3's size, its JPEG included.

In the studio, an open face does not hold the card: a request for another
model loads it at once and closes the socket, and only what the client sends
counts against the idle timer.

## Flags

| | |
|---|---|
| `-model` | the GGUF, or `GOLEM_MODEL`; not required when `-stt`, `-embed`, `-krea2`, `-laya` or `-yue2` is given |
| `-yue2` | directory holding YuE2 GGUF files (YuE2-3B-Q8_0.gguf, YuE2-Vae-F32.gguf), or `GOLEM_YUE2` |
| `-yue2-context` | positions to keep in YuE2's KV cache; 24576 by default |
| `-stt` | directory holding the Kyutai STT model, or a Voxtral Realtime GGUF, or `GOLEM_STT`; a server may carry it alone, and then answers `/v1/models` and `/v1/audio/transcriptions` and nothing else |
| `-tts` | directory holding a Pocket TTS or Qwen3-TTS checkpoint, or `GOLEM_TTS`; a server may carry it alone |
| `-tts-language` | Pocket TTS: which of the checkpoint's languages (`french_24l` among several); Qwen3-TTS: the language of a request that names none, `french` by default; or `GOLEM_TTS_LANGUAGE` |
| `-tts-voice` | Pocket TTS: the voice of a request that names none; the first of the checkpoint's by default |
| `-embed` | a nomic-embed-text-v2-moe GGUF, or `GOLEM_EMBED`, for the embedding endpoints; a server may carry it alone |
| `-face` | the directory of THA3's converted networks, or `GOLEM_FACE`, for `/v1/face/`; with `-vulkan` the faces pose on the card |
| `-laya` | a Laya checkpoint directory, or `GOLEM_LAYA`, to answer `/v1/systemone` instead of the chat model; a server may carry it alone |
| `-mmproj` | the projector GGUF, which is what lets a model see and hear, or `GOLEM_MMPROJ` |
| `-vulkan` | put the blocks and the logit head on a Vulkan device, the embedder's blocks with `-embed`, and Laya with `-laya`; it fails rather than falling back |
| `-addr` | what to listen on; `127.0.0.1:8080` by default |
| `-context` | positions to keep; 4096 by default, cut between the slots |
| `-parallel` | conversations at once; 1 by default |
| `-n` | most tokens for one answer, when the request names no `max_tokens` |
| `-cache-ttl` | forget a conversation's tokens after this long idle; `0` never |
| `-checkpoints` | copies of a recurrent model's state each conversation keeps; 3 by default, and the card may grant fewer |
| `-assistant` | a drafter in a file of its own, or `GOLEM_ASSISTANT`: a gemma4-assistant GGUF for Gemma 4, the `mtp-*.gguf` prediction block of a plain Qwen4 quant, or a Qwen3.8 27B's for a qwen35 model published without one, such as Bonsai |
| `-draft-n` | tokens drafted a step, each past the first only when the one before is sure (`GOLEM_DRAFT_P_MIN`); 0, the default, takes the model's own |
| `-builtin-template` | write conversations with golem's own template rather than the file's |
| `-krea2` | a ComfyUI directory holding Krea 2's three files, or `GOLEM_KREA2`, for `/v1/images/generations` |
| `-krea2-keep` | keep Krea 2's DiT on the card between pictures |
| `-flux3` | a ComfyUI directory holding FLUX 3's three files, or `GOLEM_FLUX3`, for `/v1/images/generations` |
| `-flux3-keep` | keep FLUX 3's DiT on the card between pictures |
| `-wan` | a ComfyUI directory holding Wan 2.2's image to video files, or `GOLEM_WAN`, for `/v1/videos/generations` |
| `-talk` | a ComfyUI directory holding InfiniteTalk's files, or `GOLEM_TALK`, for `/v1/videos/talk` ([its API](../../docs/infinitetalk-api.md)); it shares `-wan`'s pipeline when both are given |
| `-stt-cpu` | transcribe on the processor even with `-vulkan` |
| `-stt-parallel` | transcriptions carried at once, stepped together; 1 by default |
| `-models` | serve every model of a directory on demand, with the studio at `/`, or `GOLEM_MODELS` ([Models on demand](#models-on-demand)) |
| `-downloads` | with `-models`, allow downloads from the page when not listening on the loopback |
| `-switch-timeout` | with `-models`, how long a request waits for its model; 10 minutes by default |
| `-idle` | with `-models`, free the card after this long without a request while no work runs; 30 minutes by default, `0` never |
| `-version` | print the version and exit |

Sampling follows the file's own values unless the request names `temperature`,
`top_p`, `top_k` or `seed`.
