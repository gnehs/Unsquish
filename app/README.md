# Unsquish app

A Mac app for upscaling videos and images with RelayVSR, built with [nsh](https://nsh.dev/). It
queues them and runs them one at a time through the `relayvsr` command in `crates/relayvsr`.

- **Batch queue.** Drop videos or images on the window or choose them with "加入". New tasks take
  the scale set in the toolbar; a queued task can still switch between x2 and x4. Each result is
  written beside its input as `<name>.x2.mp4` or `<name>.x4.mp4`. An image becomes
  `<name>.x4.jpg` if it was a JPEG and `<name>.x4.png` otherwise (keeping transparency), with the
  source's extension added to the name when two inputs would write the same file. Rows show a
  still from the input, and right-clicking a row shows it in Finder, retries, cancels or removes
  it.
- **Countdown.** Each task shows its frames, speed in frames per second and time left, from the
  command's own estimate once it runs. The sidebar shows when the whole queue will finish,
  estimating queued tasks from the speed measured so far per input megapixel. The Dock icon shows
  the running task's progress.
- **Preview.** While a task runs, the latest frame shows before and after, zoomable with the
  trackpad (pinch, double-click, or the − and + buttons) in three views: 分割畫面 (side by side,
  zoomed together), 左右拉 (drag the divider across one image) and 洋蔥皮 (fade between them).
  "暫停更新" holds a frame to look at. A finished task plays its video, or shows its last frame.
  A finished image opens in the same views against its source, at full size.
- **Settings** (⌘,). General sets the language (system, 繁體中文 or English) and the appearance
  (auto, light or dark). Output sets the default scale, encoder and decoder for new tasks.
  Models shows each model's state, files and folder, downloads it, verifies its SHA-256 again,
  and moves it to the Trash. Choices are kept with nsh's `Storage` and applied before the window
  opens.
- **Models.** Two models, each about 10.2 GB from Hugging Face, pinned to one revision, in
  `~/Library/Application Support/app.unsquish/weights`:
  - RelayVSR x4 ([kopper/RelayVSR](https://huggingface.co/kopper/RelayVSR)) runs x4 tasks.
  - RelayVSR x2 ([lightx2v/RelayVSR_X2](https://huggingface.co/lightx2v/RelayVSR_X2)) runs x2
    tasks. They never fall back to the x4 model.

  While the model for the default scale, or for a queued task, is missing, the sidebar offers to
  download it; Settings can download either.

  Nothing downloads until the user presses the button. A download checks free space first, can
  pause and resume, and checks each file's SHA-256 before using it. Tasks wait until their model
  is there.
- **VideoToolbox.** Encoding defaults to Apple's hardware HEVC encoder and decoding to its
  hardware decoder, with x264 and software decoding as alternatives in Settings.

The interface text lives in `locales/app.yml`, one entry per key with its English and Traditional
Chinese text. The colors are the `theme` in `nsh.json`, light and dark, with a few tokens of the
app's own (`canvas`, `segment`, `track`, `grouped`); the icons are the SVGs in `icons/`, tinted
with opaque theme colors.

## Running it

It needs an M5 Mac (the fused attention kernels use its neural accelerators), `ffmpeg` and
`ffprobe` on `PATH`, and nsh (`brew install longbridge/tap/nsh`). The app downloads the model
itself; `relayvsr` run by hand still reads `inference/weights` unless given `--weights`.

The app runs `relayvsr` from `PATH`, as `nsh.json`'s capabilities grant commands by name or
absolute path only. Install it from the repository root, and again after changing the crate:

```bash
cargo install --path crates/relayvsr --bin relayvsr --target-dir target
```

Then start the app with hot reload:

```bash
cd app && nsh run
```

## Testing

`scripts/batch-test.sh` runs a batch of two clips, at x4 and x2, through the app on the macOS
host, then checks that both videos have the expected size, frame count and audio. It needs the
model downloaded by the app first: the test host has no data directory, so the script names the
weights folder in `UNSQUISH_WEIGHTS`.

```bash
scripts/batch-test.sh
```

## Limits

- The app is not packaged yet. A packaged app started from Finder gets a minimal `PATH`, so it
  would need `relayvsr` and `ffmpeg` bundled or found another way.
- A task that stops part way starts over; `relayvsr` does not resume yet.
- An image reports no progress until it is done, so its bar follows the time estimate. Large
  images need a lot of memory. Past 80% of the Mac's memory the task warns that it will be slower
  and move other apps into swap, and runs; on a 64 GB Mac, `relayvsr` refuses x4 images over
  about 9.6 megapixels and x2 over about 35 before it starts.
- Previews are JPEGs written every two seconds, so the before and after views are lossy copies
  of the frames, up to 3840 pixels wide.
