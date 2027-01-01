# Unsquish app

A Mac app for upscaling videos and images with RelayVSR, built with [nsh](https://nsh.dev/). It
queues them and runs them one at a time through the `relayvsr` command in `crates/relayvsr`.

- **Batch queue.** Drop videos or images on the window or choose them with the + button in the
  toolbar. Adding them asks whether to upscale x2 or x4, with the last choice as the default; a
  task keeps that scale once it is queued. Each result is
  written beside its input as `<name>.x2.mp4` or `<name>.x4.mp4`. An image becomes
  `<name>.x4.jpg` if it was a JPEG and `<name>.x4.png` otherwise, with the source's extension added
  to the name when two inputs would write the same file. It keeps the source's color profile, and
  a PNG its transparency. Rows show a
  still from the input, and right-clicking a row shows it in Finder, retries, cancels or removes
  it.
- **Countdown.** Each task shows its frames, speed in frames per second and time left, from the
  command's own estimate once it runs. The sidebar shows when the whole queue will finish,
  estimating queued tasks from the speed measured so far per input megapixel. The Dock icon shows
  the running task's progress.
- **Preview.** While a task runs, the latest frame shows before and after, zoomed by pinching, the
  mouse wheel or a double-click (again to return to the whole frame) and moved by dragging, in two
  views chosen in the toolbar: 分割畫面 (side by side, zoomed together) and 左右拉 (drag the
  divider across one image). A finished task plays its video, or shows its last frame. A finished
  image opens in the same views against its source, at full size. Until there is a preview, the
  input's still is shown in its place.
- **Dock.** A capsule under the frame says how far the shown task is and what can be done next:
  cancel it, show its result in Finder or open it, or try again.
- **Fast and balanced modes**, chosen when adding files, upscale with macOS's own super resolution
  instead of RelayVSR: faster, with softer detail. Fast needs no download; macOS downloads the
  balanced one's model the first time a task runs on it, and the task shows how far it is. Their
  results are named `<name>.x4.fast.mp4` and `<name>.x4.balanced.mp4`, so they never replace
  RelayVSR's.
- **Adding files** asks the mode, the scale, and for each file a size to shrink it to before
  upscaling it: any shorter side from 180 pixels up to the file's own, on a slider or typed, with
  the sizes that come out under it. A 1080p video shrunk to 720 comes out 2560×1440 at x2. The
  slider's right end shrinks nothing. Several files are listed, and the one changed last can apply
  its size to the rest. All start from the last choice, and the task's details show the size it is
  shrunk to.
- **Settings** (⌘,), a panel over the main window, as are its questions and the scale asked when
  adding files. General sets the language (system, 繁體中文 or English) and the appearance
  (auto, light or dark). Output sets the encoder and decoder for new tasks.
  Models shows each model's state, files and folder, downloads it, verifies its SHA-256 again,
  and moves it to the Trash. Choices are kept with nsh's `Storage` and applied before the window
  opens.
- **Models.** Two models, each about 10.2 GB from Hugging Face, pinned to one revision, in
  `~/Library/Application Support/app.unsquish/weights`:
  - RelayVSR x4 ([kopper/RelayVSR](https://huggingface.co/kopper/RelayVSR)) runs x4 tasks.
  - RelayVSR x2 ([lightx2v/RelayVSR_X2](https://huggingface.co/lightx2v/RelayVSR_X2)) runs x2
    tasks. They never fall back to the x4 model.

  While the model for the last chosen scale, or for a queued task, is missing, the sidebar offers to
  download it; Settings can download either.

  Nothing downloads until the user presses the button. A download checks free space first, can
  pause and resume, and checks each file's SHA-256 before using it. Tasks wait until their model
  is there.
- **VideoToolbox.** Encoding defaults to Apple's hardware HEVC encoder and decoding to its
  hardware decoder, with x264 and software decoding as alternatives in Settings.
- **As the source looks.** Portrait videos from a phone come out upright, HDR stays HDR (always as
  10-bit HEVC), and frames that come unevenly keep their times, so the sound stays in step.

The interface text lives in `locales/app.yml`, one entry per key with its English and Traditional
Chinese text. The colors are the `theme` in `nsh.json`, light and dark, with a few tokens of the
app's own (`canvas`, `fill`, `segment`, `track`, `grouped`, `glass` and the `glass-*` tints,
`tertiary`). The grays are neutral, as the system's are, and the brand purple is the only tint. The
icons are the SVGs in `icons/`, tinted with opaque theme colors.

[DESIGN.md](DESIGN.md) says how the screens are composed and what moves.

What floats is Liquid Glass on macOS 26 and later: the toolbar's controls, the dock, menus, help
tags, questions, the page's main button, and the labels and handle over a comparison. `glass.ts` lists
these surfaces, following
[nsh's design guide](https://github.com/longbridge/nsh/blob/main/website/docs/design-guides.md#liquid-glass-and-macos-style-interfaces):
a surface's color is its glass's tint, never a background, which would flatten the glass. Pages,
cards and Settings stay plain fills. Before macOS 26, and while another app is in front (macOS then
drops the tint), the same surfaces are a fill over a blur.

## Running it

It needs an Apple silicon Mac (an M5 or later runs the fused attention kernels on its neural
accelerators), ffmpeg
(`brew install ffmpeg`), and nsh (`brew install longbridge/tap/nsh`). The app downloads the model
itself; `relayvsr` run by hand still reads `inference/weights` unless given `--weights`.

`tools.ts` finds `ffmpeg`, `ffprobe` and `relayvsr`: first on `PATH`, then in Homebrew's folders,
and for `relayvsr` also inside `/Applications/Unsquish.app`. A packaged app started from Finder
gets a `PATH` without Homebrew, so the fallbacks are what it uses; `nsh.json` grants each path.
When one is missing, adding a file says what to install. Under `nsh run`, install `relayvsr`
from the repository root, and again after changing the crate:

```bash
cargo install --path crates/relayvsr --bin relayvsr --target-dir target
```

Then start the app with hot reload:

```bash
cd app && nsh run
```

## Testing

`nsh test glass.test.tsx` holds the glass's styles and `nsh test frame.test.tsx` where the frame
goes; both run headless and need nothing else.

`nsh test settings.test.tsx --target macos` holds what closes Settings and where its tabs stay. It
runs in a window, as it presses beside the panel.

`scripts/batch-test.sh` runs a batch of two clips, at x4 and x2, through the app on the macOS
host, then checks that both videos have the expected size, frame count and audio. It needs the
model downloaded by the app first: the test host has no data directory, so the script names the
weights folder in `UNSQUISH_WEIGHTS`.

```bash
scripts/batch-test.sh
```

It runs the fast and balanced modes first; `scripts/batch-test.sh fast` runs only those, without
RelayVSR's models.

## Packaging and releases

`scripts/package-macos.sh [version]` builds `relayvsr`, packages the app with `nsh package`,
copies `relayvsr` into `Unsquish.app/Contents/MacOS`, signs both ad hoc, and writes
`target/package/Unsquish_<version>.dmg`. The version defaults to `nsh.json`'s.

```bash
scripts/package-macos.sh 0.1.0
```

Pushing a tag such as `0.1.0` runs `.github/workflows/release.yml`: it packages the app on a
macOS 26 runner and publishes the disk image as a GitHub release, its notes taken from
`docs/releases/<version>.md`; a tag without that file fails before building, and
[AGENTS.md](../AGENTS.md) says how to write it. A tag with a `-`, such as
`0.2.0-beta.1`, publishes a pre-release. A stable release then runs the `update-casks.yml`
workflow of `gnehs/homebrew-tap`, which moves the `unsquish` cask to it
(`brew install --cask gnehs/tap/unsquish`); that needs a `HOMEBREW_TAP_TOKEN` secret allowed to
run the tap's workflows. The workflow can also be run by hand, which builds the
disk image as an artifact without a release. It also runs on pushes to `main` that change the
Rust code, only to keep the build cache: a tag's run can restore the cache `main` saved, never
another tag's. The app is not notarized, so a downloaded copy needs
its quarantine attribute removed once; the release notes say how.

## Limits

- `relayvsr` is found inside the app only when the app is in `/Applications`. Elsewhere, install
  `relayvsr` on `PATH` or move the app.
- ffmpeg is not bundled: the app asks for Homebrew's.
- A task that stops part way starts over; `relayvsr` does not resume yet.
- An image too large for the Mac's memory is upscaled in tiles, one after another, so it no longer
  pushes other apps into swap or gets refused for its size on a 64 GB Mac. Its bar moves a tile at
  a time, and through each tile at the rate of the ones before it; the status says how many tiles
  are done. An image upscaled whole reports nothing until it is done, so its bar follows the time
  estimate.
- A finished image whose file, or whose source's, is over 64 MiB is shown as its preview, up to
  3840 pixels wide, since nsh shows no larger file. The saved result has every pixel.
- Previews are JPEGs written every two seconds, so the before and after views are lossy copies
  of the frames, up to 3840 pixels wide.
