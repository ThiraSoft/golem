# InfiniteTalk

Build and install the optional user service on the atelier host.

```sh
go build -o build/golem-talk ./cmd/golem-server
systemctl --user enable --now "$PWD/deploy/golem-talk.service"
```

The service listens on loopback. Call it from the Legumemusic backend.
GET `http://127.0.0.1:8095/v1/videos/talk` returns defaults and supported
attention modes. POST JSON to the same URL.

```json
{
  "image": "<base64 PNG or JPEG>",
  "audio": "<base64 WAV>",
  "prompt": "An adult woman speaking to the camera",
  "seed": 1,
  "size": "480x848",
  "steps": 4,
  "attention": "auto",
  "window": 81,
  "motion": 9,
  "shift": 11,
  "stream": true
}
```

Only image and audio are required. Width and height must be multiples of
16. Windows and overlap (motion) are in frames at 25 fps, both 1 modulo
4, with motion smaller than window. The maximum window depends on size.
Auto requests eight-bit self attention from 16384 tokens. Explicit fp8
requests it at every length. Both fall back to fp16 on unsupported
hardware or with GOLEM_WAN_FP16_ATTN=1. Use fp16 to force half precision.

With stream enabled, consume SSE video_generation.progress events with
stage, step and steps. Check for an error event even after HTTP 200.
The video_generation.completed event contains b64_mp4 with audio.
Without streaming, the JSON response directly contains b64_mp4.
Serialize GPU use with other applications. The server serializes its own
video requests only.
