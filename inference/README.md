# RelayVSR on Apple Silicon (MPS)

Upstream inference code from https://github.com/kopperx/RelayVSR (commit in `UPSTREAM_COMMIT`), patched to run on PyTorch MPS.

Changes from upstream:

- `models/wan/spatial_attention.py`: the Triton kernel moved to `_spatial_attention_triton.py` and is imported only on CUDA. Other devices use a tiled SDPA implementation of the same mask.
- `models/wan/transformer.py`: streaming spatial attention uses that spec path off CUDA (FlexAttention has no MPS backend).
- `checkpoints.py`: off CUDA, the Wan config's `spatial_attention_backend` becomes `flex` (the checkpoint ships `triton`).
- `models/flash/_local_attention.py`: new `tiled` backend, the default for `auto` off CUDA.
- `inference.py`: prints load time, per-frame time and peak device memory.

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
