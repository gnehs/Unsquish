# relayvsr (Rust, MLX)

A port of the RelayVSR inference code in `inference/` to Rust on [mlx-rs](https://github.com/oxiglade/mlx-rs). The PyTorch implementation stays the reference: each module is checked against tensors recorded from a real PyTorch run.

## Status

| Part | State |
|---|---|
| Checkpoint loading and Wan config | Done |
| Wan RoPE tables and streaming positions | Done, matches PyTorch to 6e-8 |
| Wan KV cache, windowed attention, transformer block | Done, relative L2 error 1.1e-3 (block 0) and 2.6e-3 (block 15) against PyTorch bf16 |
| Wan conditioning, LQ projection, patch embedding, output head, Euler step | Done; over three consecutive 624x360 keyframes the predicted flow is within 1.1e-2 relative L2 (cosine 0.99994) of PyTorch bf16 |
| Flash decoder | Done; over the first three frames of a 624x360 window the output is within 52 to 54 dB PSNR of PyTorch bf16 |
| Native 2x model ([lightx2v/RelayVSR_X2](https://huggingface.co/lightx2v/RelayVSR_X2)) | Done in the library, not used by the command; over the same 624x360 clip the Wan flow is within 9e-3 relative L2 (cosine 0.99996) and the Flash frames within 44 to 52 dB PSNR of PyTorch bf16, and the upscaled clip is 41.1 dB from the PyTorch MPS output |
| Streaming driver, video I/O, command line | Done; a 960x540 clip upscaled by Rust is 41.4 dB from the PyTorch MPS output and 40.6 dB from CUDA, the same as PyTorch MPS against CUDA (40.6 dB) |
| Int8 on the neural accelerators | Done, the default; the 4x video is 41.46 dB from the PyTorch MPS output against 41.58 dB in bf16 |
| M1 to M4 (no neural accelerators) | Done; on an M5 with `RELAYVSR_PORTABLE=1` the parity tests pass and the 4x demo video is 41.38 dB from the PyTorch MPS output. Not yet run on an M1 to M4 |

Windowed attention in both models runs the fused Metal kernels from `kernels/metal`, which use the M5's neural accelerators through MetalPerformancePrimitives. GPUs without them (M1 to M4, Apple GPU generations below 17, as MLX tells them apart) get the same kernels built with `LA_PORTABLE`: their two matmuls run as 8x8 simdgroup matrices on the shader cores, and the models load in bf16, since the int8 matmuls need the accelerators too. `RELAYVSR_PORTABLE=1` selects that build on an M5, for the parity tests and for measuring it. On the M5 Pro the 540p demo clip then takes 153 s at 4x and 35 s at 2x instead of 54 s and 13 s, and peaks 4.1 GiB higher (23.0 and 13.6 GiB) with Wan's weights in bf16; an M1 to M4 will be slower still, as MLX's own matmuls lose the accelerators there as well.

By default (`Precision::Int8` in `src/int8.rs`) Wan's per-token projections run as int8 matmuls: weights quantized per output channel at load, activations per token in a fused kernel, multiplied into int32 at twice the bf16 rate. Flash computes its attention scores from int8 Q and K, SageAttention style, with P and V in bf16. MLX's own quantized matmuls dequantize to bf16 before multiplying, so they would not be faster. `WanModel::load_with` and `FlashModel::load_with` take `Precision::Bf16` for the exact port; the parity figures above are for bf16, and the tests check both precisions.

## Speed

On an M5 Pro. Rows marked "now" were measured at `c2d1890` with other programs on the GPU, so they may run up to about a quarter slower than on a quiet machine. The commit messages carry interleaved runs on a quiet GPU.

One Wan keyframe at 540p (token grid 68x120) with a full four-frame cache, median of the keyframes after the cache fills:

| Implementation | Seconds per keyframe |
|---|---|
| PyTorch 2.14.1 MPS, tiled SDPA | 10.3 |
| Rust, tiled SDPA (the algorithm `inference/` uses) | 10.1 |
| Rust, fused attention kernel | 6.8 to 7.1 |
| Rust, fused attention, RoPE and GELU kernels | 4.7 to 5.1 |
| Rust now: also fused norms and residuals, int8 projections | 3.1 to 3.5 (two runs) |

On a quiet GPU one block takes 114 ms in bf16 and 86 ms with int8 projections. In bf16, matrix multiplications are about 72% of a block, the window kernel about 24 ms. `examples/wan_profile.rs` prints this breakdown for both precisions.

One Flash frame at 540p (token grid 136x240), median of the frames of one window after the first:

| Implementation | Seconds per frame |
|---|---|
| PyTorch 2.14.1 MPS, tiled SDPA | 1.52 |
| Rust, fused attention kernel | 0.39 to 0.40 |
| Rust now: also fused RoPE, SwiGLU and bicubic kernels, int8 attention scores | 0.26 to 0.29 (two runs) |

The local attention kernel is about two thirds of a Flash frame. Priming one keyframe for Flash takes about 0.2 s.

The whole pipeline on the 80-frame 960x540 clip `inference/clips/demo_540p_5s.mp4`:

| Implementation | Total | Peak GPU memory |
|---|---|---|
| PyTorch 2.14.1 MPS | 240 s | 27.3 GiB |
| Rust, first full port | 76.9 s | 22.9 GiB |
| Rust now, 4x model | 50 s (two runs) | 18.9 GiB |
| Rust now, native 2x model (library only) | 11 to 14 s (two runs) | 9.5 GiB |

A short clip pays for more keyframes per frame: 80 frames need 7 Wan keyframes. A long video needs one per 15 frames, so expect about 0.5 s per 540p frame on the 4x model (an estimate from the per-keyframe and per-frame times above, not measured).

```bash
cargo run -p relayvsr --release --example wan_bench -- 540 960 8
```

```bash
cargo run -p relayvsr --release --example flash_bench -- 540 960 16
```

`examples/pipeline_bench.rs` times the whole `Upscaler` on synthetic frames without ffmpeg, for either model, and `examples/flash_profile.rs` breaks a Flash frame into its parts.

## Upscaling a video

```bash
cargo run -p relayvsr --release --bin relayvsr -- input.mp4 output.mp4
```

`ffmpeg` and `ffprobe` must be on `PATH`: they decode the input and encode the output with the source's audio for the frames upscaled. Frames stream through one window at a time, so memory does not grow with the video's length.

The output looks and plays as the source does:

- **Upright.** A video stored on its side with a rotation tag, as phones store portrait ones, is turned before upscaling, so a 1920x1080 file shown as 1080x1920 comes out 2160x3840 at 2x.
- **Color.** The output carries the source's matrix, primaries and transfer function. A missing tag is filled in with what macOS assumes: BT.601 for a frame under 720 pixels wide and 576 high, BT.709 otherwise.
- **HDR.** HLG and PQ videos stay HDR, always as 10-bit HEVC from Apple's encoder whatever `--encoder` says, since QuickTime plays no 10-bit H.264. The models see the HDR signal as 8-bit RGB. Dolby Vision's and HDR10's own metadata is dropped, and preview JPEGs are not tone mapped, so they look flat.
- **Timing.** When frames come unevenly, as phones and screen recorders write them, or the picture starts after the sound, each frame keeps its own time; sound from before the first frame is left out. Otherwise frames follow the source's average rate, as they also do for VP8 and when the model's RGB frames, 4x the input at either scale for RelayVSR, take 256 MiB or more.

| Option | Meaning |
|---|---|
| `--scale 2\|4` | Output size. RelayVSR runs its 4x model at either, and 2 halves the output with Lanczos, so it takes as long and as much memory as 4. Default 4. |
| `--model relayvsr\|balanced\|fast` | What upscales: RelayVSR (default), or one of macOS's own scalers, see [Apple's models](#apples-models). |
| `--encoder x264\|h264-videotoolbox\|hevc-videotoolbox` | libx264 at CRF 18 (default), or Apple's hardware encoders at constant quality 75. On the 540p demo's 4K output HEVC at quality 75 is 49 dB from the frames against 51 dB for x264, at two thirds of the size. |
| `--decoder software\|videotoolbox` | Decode the input on the CPU (default) or with Apple's hardware decoder. |
| `--upscale-every-frame` | Run the models on every frame of a still shot, rather than repeating one upscaled frame. |
| `--upscale-black-bars` | Run the models on black bars around the picture, rather than filling them in around the upscaled picture. |
| `--shrink-to N` | Shrink an input, video or image, whose shorter side is over N pixels so that side is N, with Lanczos before upscaling it, keeping its aspect ratio with an even longer side: N is the p of 720p in either orientation, so with `--shrink-to 720 --scale 2` a 1920x1080 video comes out 2560x1440 and a 1080x1920 one 1440x2560. Black bars are found, and the memory an image needs is estimated, at the shrunk size. |
| `--tiles COLSxROWS` | Upscale an image in this many tiles, such as `2x2`, rather than in as few as fit this Mac's memory. `1x1` runs it whole. |
| `--seed N` | Wan noise seed. Default 42. |
| `--start-frame N`, `--max-frames N` | Upscale part of the input. |
| `--weights DIR` | Folder with the 4x model's `wan.safetensors` and `flash.safetensors`. Default `inference/weights`. |
| `--progress json` | One JSON event per line on stdout: `start`, `progress` (with `eta` in seconds), `tile` (an image's tiles done, `done` of `total`), `preview`, `done`, `warning` (an image that needs most of the Mac's memory), or `error` before a non-zero exit. |
| `--preview-dir DIR`, `--preview-interval S` | Every S seconds (default 2), write a before/after JPEG pair of the latest frame to DIR under new names, keeping the last two pairs. |

`--scale 2` halves the 4x model's output rather than run the native 2x model, which the library still loads. The 2x model reads the frame itself where the 4x model reads a 4x bilinear upsample, so it runs on a quarter of the tokens. On the 80-frame 540p demo it takes 10 to 11 s against 47 s for the 4x model (two alternating runs each, alone on the GPU, with int8 Wan), and peaks at 9.6 GiB against 18.9 GiB. But it is further from the source than the 4x model with a Lanczos downscale: with the demo downscaled to 480x270 and upscaled back, it is 32.6 dB PSNR (SSIM 0.950) from the original against 34.5 dB (0.967), the latter measured with bf16 Wan.

The Wan noise comes from MLX's generator, so the output is not bit-identical to the PyTorch pipeline's, which draws it from PyTorch's; the two differ about as much as two PyTorch runs with different seeds.

A still shot, such as a title card held for a few seconds, is upscaled once. When every frame of a window shows one picture, the frames after it that still show it repeat the window's last upscaled frame, and the models resume where the picture changes. Two frames show the same picture when no channel of any pixel differs by more than 64 and no channel's mean by more than 0.5: a still image re-encoded by x264 at CRF 23 to 30 stays within 50 and 0.06, while a 2x14 cursor appearing or the first frame of a fade to black does not. On the 540p demo after a four-second still intro (144 frames, 48 of them repeated), the 4x model takes 58 and 68 s against 80 and 93 s for every frame (two alternating runs each, with other programs on the GPU). The repeated frame is as close to the source as the frames it replaces: on a 240x135 downscale of a still held for 64 frames, it is 28.1 dB from the original against 27.9 to 28.0 dB. Inside a still shot the full run also jumps at each keyframe, by 40 to 43 dB PSNR between neighbouring frames against 59 to 60 dB within a window, which repeating removes. After the still shot the moving frames differ from the full run's by 26 to 41 dB, because their keyframes land on other frames; moving the keyframes by one frame without repeating anything moves them as far, 27 to 43 dB. `examples/still_probe.rs` measures all three.

Black bars around the picture, as a widescreen film letterboxed in 16:9 or a 4:3 clip pillarboxed in it carries, are left out of the models' work. Before the models load, 24 frames sampled across the video mark every row and column holding a channel above 24; the picture is the rectangle around them, 8 pixels wider on each side, past the encoder's ringing at the edge, and starting on a multiple of 16 so the models sample it on the same grid as the whole frame. The models upscale that rectangle, and the bars around it get their own mean colour. A frame whose bars hold more than black, such as a subtitle the samples missed, gets them upscaled bilinearly instead, with a `warning` event (`"code": "bars_lit"`) for the first. With `--progress json` the `start` event gives the rectangle as `picture`, or `null` when the bars, if any, would save less than 5% of the frame. On the 540p demo letterboxed to 2.39:1 (a 960x432 picture) the 4x model takes 42.8 and 45.0 s against 55.2 and 55.8 s for the whole frame, and pillarboxed to 4:3 (736x540) 41.5 s against 55.7 s; peak GPU memory falls from 18.9 to about 16 GiB. The picture comes out 37.4 and 37.6 dB from the whole frame's upscale, as far as a different seed puts it (37.8 and 37.9 dB), since Wan draws noise of the picture's size. `--upscale-black-bars` runs the models on the whole frame.

Unlike `inference/`, a run cannot yet resume from segments after an interruption.

## Apple's models

`--model fast` and `--model balanced` replace RelayVSR with the super resolution that comes with macOS, VideoToolbox's (`src/apple.rs`), and need no weights. Reading, writing, audio, black bars, previews and `--shrink-to` work the same; `--seed`, `--tiles`, `--weights` and `--upscale-every-frame` do nothing. A frame larger than the scaler takes is cut in overlapping tiles.

- `fast` is the low-latency scaler, which upscales each frame on its own.
- `balanced` is the high-quality scaler, which also reads the frame before and its output; each tile keeps its own. It only scales 4x, so 2x is that averaged down by half and takes as long. macOS downloads its model the first time, with a `model_download` event (`percent`) for each percent under `--progress json`.

The 80-frame 540p demo on an M5 Pro, with VideoToolbox decoding and HEVC encoding, three runs each:

| | Fast | Balanced | RelayVSR |
|---|---|---|---|
| 2x | 0.6 to 0.7 s | 8.9 to 10.8 s | 47.7 and 55.4 s (two runs) |
| 4x | 2.3 to 2.4 s | 10.0 to 11.5 s | 64.1 s (one run, x264, other programs on the GPU) |

Encoding with x264 instead, fast takes 0.9 to 1.0 s at 2x and 3.7 to 3.8 s at 4x. Scaled to 1080p, the clip takes fast 2.1 s at 2x and 9.3 s at 4x (one run each).

Both leave texture softer than RelayVSR; balanced draws cleaner edges than fast. PSNR from the original, with a 960x528 crop of the demo downscaled and upscaled back:

| | Lanczos | Fast | Balanced | RelayVSR |
|---|---|---|---|---|
| 2x | 41.9 dB | 34.6 dB | 36.4 dB | 34.6 dB |
| 4x | 31.5 dB | 31.1 dB | 30.9 dB | 31.5 dB |

At 4x, fast runs one 4x pass rather than two 2x passes: two were 27.6 dB from the original at 240x132 input, with false outlines.

## Upscaling an image

```bash
cargo run -p relayvsr --release --bin relayvsr -- photo.jpg photo.x4.png
```

An input ending in `.png`, `.jpg`, `.jpeg`, `.heic`, `.heif`, `.webp`, `.avif`, `.bmp`, `.tif` or `.tiff` is read as an image, turned upright by its EXIF orientation. It runs as a one-frame stream: Wan draws its keyframe and Flash decodes the frame with that keyframe at both ends of the window. The output's extension picks the format. A PNG keeps the source's transparency, its alpha channel upscaled with Lanczos. A PNG or a JPEG also keeps the source's color profile, such as the Display P3 of an iPhone's photos; a gray or CMYK image comes out as RGB without one, and CMYK colors shift. ffmpeg writes the file up to 150 megapixels for a JPEG and 250 for the rest; macOS's `sips` writes larger ones, to PNG, JPEG, TIFF or HEIC, from a TIFF in the temporary folder that takes 3 bytes a pixel. A 48-megapixel photo at 4x comes out 32256x24192, and its PNG takes about 13 s to save. An image that no file could hold, past about 1400 megapixels or 65535 pixels on a JPEG's side, is refused before it is upscaled. At 2x, a 4x frame past 250 megapixels is halved by averaging each 2x2 block instead of with Lanczos. `--scale`, `--seed`, `--weights` and `--progress` work as for a video.

Memory grows with the image's size rather than staying flat as a video's does, when the image runs whole:

| Input | Time and memory |
|---|---|
| 960x540 | 3.9 s, 13 GiB |
| 1920x1080 | 17 s, 31 GiB |
| 2560x1440 | 32 s, 50 GiB |
| 3840x2160 | 111 s, 68 GiB, with 34 GB moved to swap |

Memory is the process's peak footprint, with Wan's projections in int8.

So an image too large for the Mac's memory is upscaled in tiles, one after another. Before loading the models, the command estimates MLX's GPU peak for a size, which keeps tracking it after the process's footprint flattens (at about 48 GiB MLX starts to release its buffer cache): 7.2 + 7.2 GiB per megapixel. It picks the grid with the fewest tiles, up to 8x8, whose largest tile needs no more than 80% of the Mac's memory. Cut lines fall on multiples of 16 pixels, so every tile samples the image on the grid the whole image would. Each tile reaches 64 pixels past its cut, of which the 48 farthest out are context its neighbour has better and are dropped; the 16 pixels each side of the cut fade linearly from one tile into the other. Every tile cuts its Wan noise out of one draw for the whole image, so neighbours start from the same noise where they meet.

On a 64 GB M5 Pro the 3840x2160 image at 4x runs in 2x1 tiles: 99 s, with MLX's GPU peak at 39.8 GiB against 67.0 GiB whole, and the process's footprint at 51 GiB without swap. A 960x540 frame of the demo cut in 2x2 tiles comes out 37.8 dB PSNR from its whole upscale (34.7 dB within 128 output pixels of a cut), closer than another seed puts it (31.3 dB). Detail does not dip at a cut: the mean absolute Laplacian, a measure of fine detail, goes from the left tiles' level (0.83 of the whole upscale's) to the right tiles' (1.00) without falling below either; another seed moves it between 0.98 and 1.31. Shared noise is what keeps the tiles together: with each tile drawing its own, the same tiles came out 31.8 dB from the whole upscale, no closer than another seed.

With no grid fitting under 80%, the command takes the one with the smallest tiles. When that tile still needs more than 80% of the Mac's memory, `--progress json` sends a `warning` event with `"code": "memory_tight"`, `needed_gb` and `installed_gb`, and the run goes on. Over 120%, beyond what has been run, it refuses the image with an `error` event carrying `"code": "image_too_large"`, `needed_gb`, `installed_gb` and `fits_megapixels`, an estimate from the largest tile that fits times 64 tiles.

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
cd inference
uv run python tools/dump_flash_stream.py --input clips/demo_360p.mp4 --out fixtures/flash_stream --steps 3
```

The 2x model's tests read `fixtures/wan_stream_x2` and `fixtures/flash_stream_x2`, recorded the same way with its weights:

```bash
cd inference
uv run python tools/dump_wan_stream.py --input clips/demo_360p.mp4 --out fixtures/wan_stream_x2 --keyframes 3 \
    --wan-checkpoint weights/wan_x2.safetensors --flash-checkpoint weights/flash_x2.safetensors
```

```bash
cd inference
uv run python tools/dump_flash_stream.py --input clips/demo_360p.mp4 --out fixtures/flash_stream_x2 --steps 3 \
    --wan-checkpoint weights/wan_x2.safetensors --flash-checkpoint weights/flash_x2.safetensors
```

```bash
cargo test -p relayvsr --release -- --ignored --nocapture
```

The stream test replays the recorded LQ frames and noise through the whole model, so errors from all 30 blocks accumulate; each block alone is within 3e-3. Its output also prints the time per keyframe.

The block fixture is the third Wan keyframe of a 624x360 clip (token grid 45x78, two keyframes already in the KV cache), so both window axes are clipped.
