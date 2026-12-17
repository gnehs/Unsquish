# Unsquish

Unsquish upscales videos and images ×2 or ×4 on an Apple silicon Mac with
[RelayVSR](https://github.com/kopperx/RelayVSR), on the GPU's neural accelerators where it has them
(M5 and later). It is a Mac app with a batch queue and live before/after preview, and a `relayvsr`
command it runs, ported from PyTorch to Rust and [MLX](https://github.com/ml-explore/mlx).

On an M5 Pro, the 80-frame 960×540 demo clip takes about 50 s at ×4 (to 3840×2160) and 11 to 14 s
at ×2. The PyTorch MPS version took 240 s at ×4. M1 to M4 have no neural accelerators, so they run
a slower path: on the same M5 Pro it takes 153 s at ×4 and 35 s at ×2, and needs 4 GB more
memory. It has not been measured on an M1 to M4 itself.

## Install

```bash
brew install --cask gnehs/tap/unsquish
```

Or download the disk image from [Releases](https://github.com/gnehs/Unsquish/releases), drag
Unsquish into Applications, and install ffmpeg with `brew install ffmpeg`. The app is not
notarized, so a downloaded copy needs this once:

```bash
xattr -dr com.apple.quarantine /Applications/Unsquish.app
```

It needs an Apple silicon Mac, macOS 26.2 or later, and about 10 GB of disk for each model. ×4
video at 540p peaks at 19 GB of GPU memory on an M5 and 23 GB elsewhere, so a 16 GB Mac is better
suited to ×2. The app asks before downloading a model from Hugging Face, the first time a task
needs it.

## Repository

| Folder | What it holds |
|---|---|
| [`app/`](app/README.md) | The Mac app, in TSX with [nsh](https://nsh.dev/): queue, preview, settings and model downloads. |
| [`crates/relayvsr/`](crates/relayvsr/README.md) | The Rust and MLX port and the `relayvsr` command: models, video and image I/O, speed and memory measurements. |
| [`kernels/`](kernels) | The fused windowed-attention Metal kernels both models use, with their Python reference and tests. |
| [`inference/`](inference/README.md) | Upstream RelayVSR in PyTorch, patched for MPS. It is the reference the port is tested against, and it records the test fixtures. |
| `scripts/` | `package-macos.sh` builds the app and its disk image; `batch-test.sh` runs a batch through the app; `gpu.sh` keeps GPU jobs from overlapping. |

## Build from source

With Rust, Xcode's Metal toolchain (`xcodebuild -downloadComponent MetalToolchain`), ffmpeg and
nsh (`brew install longbridge/tap/nsh`):

```bash
cargo install --path crates/relayvsr --bin relayvsr --target-dir target
```

```bash
cd app && nsh run
```

`scripts/package-macos.sh` builds the app with `relayvsr` inside it, and a disk image, in
`target/package`.

## Releases

Pushing a version tag such as `0.1.0` runs `.github/workflows/release.yml`. It packages the app on
a macOS 26 runner, publishes the disk image as a GitHub release, and updates the Homebrew cask in
[gnehs/homebrew-tap](https://github.com/gnehs/homebrew-tap). A tag with a hyphen, such as
`0.2.0-beta.1`, publishes a pre-release and leaves the cask alone.
