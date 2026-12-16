# Task 2 report: wav2vec2 in Go

Status: DONE (one performance concern).

## Implementation
- `wav2vec2/loudness.go`: BS.1770 K-weighting (RBJ shelf + high pass as pyloudnorm designs them), 400 ms blocks, 75 % overlap, absolute and relative gates, gain to the target. Unmeasurable signals (shorter than 400 ms, silent) come back unchanged, like the wrapper's `abs(loudness) > 100` case.
- `wav2vec2/model.go`: `Open` (safetensors via `tensors.Open`, fp16 widened locally because `tensors.Tensor.F32` has no F16, weights copied then file closed), `Features`. Conv stack with group norm (feat_extract_norm "group", no do_normalize), linear interpolation align_corners=True of the conv features to `frames`, feature projection, weight-normed grouped positional conv (g * v / |v| per kernel position), encoder layer norm, 12 post-norm layers. Matmuls and attention parallelized with goroutines.
- `wav2vec2/model_test.go`: loudness, features, waypoints (conv, feat_proj, enc_in), silence, benchmark. Tests skip without fixtures or weights.

## TDD
RED: `go test ./wav2vec2/` before the implementation: `undefined: Model`, `undefined: Open`, `undefined: NormalizeLoudness`, `undefined: interpolate` (build failed).
GREEN: `go test -v ./wav2vec2/`, all pass.

## Measured errors (relative RMS unless noted)
- loudness vs audio/pcm: absolute RMS 2.65e-09 (relative 3.4e-08), limit 1e-4
- conv: 2.5e-06; feat_proj: 2.1e-06; enc_in: 2.3e-06
- hidden layers 1..12: 1.5e-06 to 2.6e-06 (limit 1e-3)

## Timing (8 threads, CPU)
- 3 s of voice: 0.88 s; 60 s (fixture tiled 20x, 1500 frames): 19.4 s.

## Concern
A minute takes about 19 s, not "seconds". Pure Go scalar dot products; a blocked or SIMD-ish kernel could cut it, not needed for correctness.
