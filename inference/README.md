# RelayVSR on Apple Silicon (MPS)

Upstream inference code from https://github.com/kopperx/RelayVSR (commit in `UPSTREAM_COMMIT`), patched to run on PyTorch MPS.

Changes from upstream:

- `models/wan/spatial_attention.py`: the Triton kernel moved to `_spatial_attention_triton.py` and is imported only on CUDA. Other devices use a tiled SDPA implementation of the same mask.
- `models/wan/transformer.py`: streaming spatial attention uses that spec path off CUDA (FlexAttention has no MPS backend).
- `checkpoints.py`: off CUDA, the Wan config's `spatial_attention_backend` becomes `flex` (the checkpoint ships `triton`).
- `models/flash/_local_attention.py`: new `tiled` backend, the default for `auto` off CUDA.
- `inference.py`: prints load time, per-frame time and peak device memory, and runs through `runtime/job.py` (below).
- `runtime/streaming.py`: each Wan keyframe's noise is seeded from `(seed, frame index)` instead of one sequential generator, and a stream can start at any keyframe after replaying the keyframes before it. Outputs therefore differ from upstream for the same seed.
- `media.py`: segment concatenation with audio copy; output files get normal permissions instead of `0600`.

Dependencies: torch 2.14.1 instead of upstream's 2.10. On an M5 Pro it was 3.5x to 5.4x faster than 2.10 on the same code; the output stays within the run-to-run variation of the CUDA build.

## Measurements (M5 Pro, 64 GB, bf16, window 16)

| Input | Frames | torch 2.10 | torch 2.14.1 | Peak device memory (2.14.1) | RTX 4070 Ti, int8 ComfyUI build |
|---|---|---|---|---|---|
| 624x360 -> 2496x1440 | 20 | 113 s | 33 s | 17.2 GiB | - |
| 960x540 -> 3840x2160 | 80 | 1291 s | 240 s | 27.3 GiB | ~48 s |

Peak memory stops growing once the Wan cache holds four keyframes.

torch 2.15.0 measured the same as 2.14.1 (540p: 242 s; 360p: 30-33 s for both over alternating runs) with matching output, so the pin stays at 2.14.

## Run

```bash
cd inference
uv sync
curl -L -o weights/wan.safetensors https://huggingface.co/kopper/RelayVSR/resolve/main/wan.safetensors
curl -L -o weights/flash.safetensors https://huggingface.co/kopper/RelayVSR/resolve/main/flash.safetensors
uv run python inference.py --input clip.mp4 --output out/clip_x4.mp4 --device mps
```

## Long videos

The model already streams: it buffers one window (16 frames), keeps the last four Wan keyframes in its KV cache and writes frames as they are decoded, so memory does not grow with length.

For resumability, output goes to `<output>.parts/` as segments of `--segment-frames` frames (default 480). Each segment is published only when complete, so an interrupted run loses at most the segment in progress. Rerunning the same command continues from the first missing segment; changing any setting that affects output (input, range, seed, window, dtype, segment length) is refused. When the stream ends, the segments are joined, the source audio for the processed range is copied (or re-encoded to AAC if MP4 cannot carry it), and the parts folder is removed.

A resumed stream starts one window before the missing segment and first replays `--warmup-keyframes` Wan keyframes (default 4, the KV cache size). In a 180p test, resuming at frame 30 or later reproduced the uninterrupted output exactly when the warmup covered the whole history; with only 1 or 0 warmup keyframes the seam frames differed by 41.5 dB and 39 dB PSNR, recovering to 43-45 dB within the window. On the full 1000-frame demo at 180p, resuming at frame 480 with the default warmup gave 44.8 dB mean PSNR against the uninterrupted run over the remaining 520 frames (minimum 42.9 dB). The gap persists because each Wan keyframe depends on the cache before it, but it stays below the 41 dB difference between two CUDA runs with different seeds.

Audio is cut at packet boundaries and the output frame rate is the source's average rate, so variable-frame-rate sources can drift.

## Tests

```bash
uv run python -m tests.test_spatial_attention
uv run python -m tests.test_local_attention
```

Both compare the tiled implementations with dense-mask references on CPU and MPS.
