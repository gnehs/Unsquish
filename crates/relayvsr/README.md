# relayvsr (Rust, MLX)

A port of the RelayVSR inference code in `inference/` to Rust on [mlx-rs](https://github.com/oxiglade/mlx-rs). The PyTorch implementation stays the reference: each module is checked against tensors recorded from a real PyTorch run.

## Status

| Part | State |
|---|---|
| Checkpoint loading and Wan config | Done |
| Wan RoPE tables and streaming positions | Done, matches PyTorch to 6e-8 |
| Wan KV cache, windowed attention, transformer block | Done, relative L2 error 1.1e-3 (block 0) and 2.6e-3 (block 15) against PyTorch bf16 |
| Wan conditioning, LQ projection, patch embedding, output head, Euler step | Done; over three consecutive 624x360 keyframes the predicted flow is within 1.1e-2 relative L2 (cosine 0.99994) of PyTorch bf16 |
| Flash decoder | Not started |
| Streaming driver, video I/O | Not started |

Windowed attention runs the fused Metal kernel from `kernels/metal`, which uses the M5's neural accelerators through MetalPerformancePrimitives. It does not compile on M1 to M4.

## Speed

One Wan keyframe at 540p (token grid 68x120) with a full four-frame cache, on an M5 Pro, median of the keyframes after the cache fills:

| Implementation | Seconds per keyframe |
|---|---|
| PyTorch 2.14.1 MPS, tiled SDPA | 10.3 |
| Rust, tiled SDPA (the algorithm `inference/` uses) | 10.1 |
| Rust, fused kernel | 6.8 to 7.1 (two runs) |

The rest of the model runs at the same speed in both frameworks; the gain is the attention kernel. Other programs were using the GPU during these runs, so expect a few percent of noise.

```bash
cargo run -p relayvsr --release --example wan_bench -- 540 960 8
```

## Build

mlx-rs compiles MLX from source, which needs Xcode's Metal Toolchain:

```bash
xcodebuild -downloadComponent MetalToolchain
```

```bash
cargo build -p relayvsr --release
```

## Parity tests

The tests need the weights in `inference/weights/` and fixtures recorded from PyTorch:

```bash
cd inference
uv run python tools/dump_wan_block.py --input clips/demo_360p.mp4 --out fixtures/wan_block --keyframe 2 --blocks 0 15
```

```bash
cd inference
uv run python tools/dump_wan_stream.py --input clips/demo_360p.mp4 --out fixtures/wan_stream --keyframes 3
```

```bash
cargo test -p relayvsr --release -- --ignored --nocapture
```

The stream test replays the recorded LQ frames and noise through the whole model, so errors from all 30 blocks accumulate; each block alone is within 3e-3. Its output also prints the time per keyframe.

The block fixture is the third Wan keyframe of a 624x360 clip (token grid 45x78, two keyframes already in the KV cache), so both window axes are clipped.
