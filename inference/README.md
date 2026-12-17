# RelayVSR on Apple Silicon (MPS)

Upstream inference code from https://github.com/kopperx/RelayVSR (commit in `UPSTREAM_COMMIT`), patched to run on PyTorch MPS.

Changes from upstream:

- `models/wan/spatial_attention.py`: the Triton kernel moved to `_spatial_attention_triton.py` and is imported only on CUDA. Other devices use a tiled SDPA implementation of the same mask.
- `models/wan/transformer.py`: streaming spatial attention uses that spec path off CUDA (FlexAttention has no MPS backend).
- `checkpoints.py`: off CUDA, the Wan config's `spatial_attention_backend` becomes `flex` (the checkpoint ships `triton`).
- `models/flash/_local_attention.py`: new `tiled` backend, the default for `auto` off CUDA.
- `inference.py`: prints load time, per-frame time and peak device memory.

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

## Tests

```bash
uv run python -m tests.test_spatial_attention
uv run python -m tests.test_local_attention
```

Both compare the tiled implementations with dense-mask references on CPU and MPS.
