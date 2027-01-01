//! Upscale a video or an image with RelayVSR.
//!
//!     relayvsr <input> <output.mp4> [options]
//!     relayvsr <input.jpg> <output.png> [options]
//!
//! `--model fast` and `--model balanced` upscale with macOS's own super resolution instead,
//! faster and with less detail. macOS downloads the balanced one's model the first time.
//!
//! An image is a one-frame stream: its own Wan keyframe conditions both ends of the Flash
//! window that decodes it.
//!
//! With `--progress json`, stdout carries one JSON event per line for a front end:
//! `start`, `model_download`, `progress`, `preview`, `warning` and `done`, or `error` before a non-zero exit.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use mlx_rs::Dtype;
use relayvsr::apple::{AppleUpscaler, Scaler};
use relayvsr::checkpoint::Checkpoint;
use relayvsr::flash::model::FlashModel;
use relayvsr::int8::neural_accelerators;
use relayvsr::letterbox::{Composed, Crop};
use relayvsr::pipeline::{Upscaled, Upscaler};
use relayvsr::tile::{self, Grid};
use relayvsr::video::{image_input, is_image, probe, read_image, sample_frames, shrink_by, AudioSource, Decoder, Encoder, FrameReader, FrameWriter, ImageWriter, VideoInfo, MAX_FFMPEG_PIXELS};
use relayvsr::wan::model::WanModel;
use serde_json::json;

const USAGE: &str = "usage: relayvsr <input> <output.mp4> [--scale 2|4] [--model relayvsr|balanced|fast] [--encoder x264|h264-videotoolbox|hevc-videotoolbox] \
[--decoder software|videotoolbox] [--seed N] [--start-frame N] [--max-frames N] [--weights DIR] \
[--upscale-every-frame] [--upscale-black-bars] [--tiles COLSxROWS] [--shrink-to N] [--progress text|json] [--preview-dir DIR] [--preview-interval SECONDS]";

/// Longest side of preview images, in pixels: enough for a viewer to zoom into 4K output.
const PREVIEW_SIZE: usize = 3840;
/// Frames the time estimate averages over, about two keyframe windows.
const RATE_WINDOW: usize = 32;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ModelKind {
    RelayVsr,
    Apple(Scaler),
}

/// What upscales the frames, loaded.
enum Model {
    RelayVsr(Box<(WanModel, FlashModel)>),
    Apple(AppleUpscaler),
}

struct Args {
    input: PathBuf,
    output: PathBuf,
    weights: PathBuf,
    seed: u64,
    start_frame: usize,
    max_frames: Option<usize>,
    /// Output size over input size, and the model that makes it: each scale has its own.
    scale: usize,
    model: ModelKind,
    encoder: Encoder,
    decoder: Decoder,
    /// Run the models on every frame of a still shot rather than repeating one upscaled frame.
    every_frame: bool,
    /// Run the models on black bars around the picture rather than filling them in.
    black_bars: bool,
    /// Split an image into this many columns and rows of tiles, rather than as few as fit.
    tiles: Option<(usize, usize)>,
    /// Shrink a taller input to this many rows before upscaling it.
    shrink_to: Option<usize>,
    json: bool,
    preview_dir: Option<PathBuf>,
    preview_interval: f64,
}

fn parse_args() -> Result<Args, String> {
    let mut positional = vec![];
    let mut args = Args {
        input: PathBuf::new(),
        output: PathBuf::new(),
        weights: PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../inference/weights")),
        seed: 42,
        start_frame: 0,
        max_frames: None,
        scale: 4,
        model: ModelKind::RelayVsr,
        encoder: Encoder::X264,
        decoder: Decoder::Software,
        every_frame: false,
        black_bars: false,
        tiles: None,
        shrink_to: None,
        json: false,
        preview_dir: None,
        preview_interval: 2.0,
    };
    let mut iter = std::env::args().skip(1);
    while let Some(arg) = iter.next() {
        let mut value = |name: &str| iter.next().ok_or(format!("{name} needs a value"));
        let number = |v: String| v.parse::<u64>().map_err(|_| format!("{v} is not a number"));
        match arg.as_str() {
            "--seed" => args.seed = number(value("--seed")?)?,
            "--start-frame" => args.start_frame = number(value("--start-frame")?)? as usize,
            "--max-frames" => args.max_frames = Some(number(value("--max-frames")?)? as usize),
            "--weights" => args.weights = PathBuf::from(value("--weights")?),
            "--scale" => match number(value("--scale")?)? {
                scale @ (2 | 4) => args.scale = scale as usize,
                _ => return Err("--scale must be 2 or 4".into()),
            },
            "--model" => {
                args.model = match value("--model")?.as_str() {
                    "relayvsr" => ModelKind::RelayVsr,
                    "balanced" => ModelKind::Apple(Scaler::Quality),
                    "fast" => ModelKind::Apple(Scaler::Fast),
                    other => return Err(format!("unknown model {other}")),
                }
            }
            "--encoder" => args.encoder = value("--encoder")?.parse()?,
            "--decoder" => args.decoder = value("--decoder")?.parse()?,
            "--upscale-every-frame" => args.every_frame = true,
            "--upscale-black-bars" => args.black_bars = true,
            "--shrink-to" => match number(value("--shrink-to")?)? {
                0 => return Err("--shrink-to must be above 0".into()),
                side => args.shrink_to = Some(side as usize),
            },
            "--tiles" => {
                let v = value("--tiles")?;
                let parsed = v.split_once('x').and_then(|(c, r)| Some((c.parse().ok()?, r.parse().ok()?)));
                args.tiles = Some(parsed.ok_or(format!("--tiles takes COLSxROWS, such as 2x2, not {v}"))?);
            }
            "--progress" => {
                args.json = match value("--progress")?.as_str() {
                    "json" => true,
                    "text" => false,
                    other => return Err(format!("unknown progress format {other}")),
                }
            }
            "--preview-dir" => args.preview_dir = Some(PathBuf::from(value("--preview-dir")?)),
            "--preview-interval" => {
                let v = value("--preview-interval")?;
                args.preview_interval = v.parse().map_err(|_| format!("{v} is not a number"))?;
            }
            flag if flag.starts_with("--") => return Err(format!("unknown option {flag}\n{USAGE}")),
            _ => positional.push(PathBuf::from(arg)),
        }
    }
    let [input, output] = <[PathBuf; 2]>::try_from(positional).map_err(|_| USAGE.to_owned())?;
    (args.input, args.output) = (input, output);
    Ok(args)
}

/// Progress reporting as JSON lines on stdout, or as text on stderr.
struct Reporter {
    json: bool,
}

impl Reporter {
    fn event(&self, event: serde_json::Value, text: impl FnOnce() -> String) {
        if self.json {
            let mut out = std::io::stdout().lock();
            let _ = writeln!(out, "{event}");
            let _ = out.flush();
        } else {
            eprintln!("{}", text());
        }
    }
}

/// Write one RGB24 frame as a JPEG no larger than `PREVIEW_SIZE`, through ffmpeg.
fn write_jpeg(rgb: &[u8], size: (usize, usize), profile: Option<&[u8]>, path: &Path) -> std::io::Result<()> {
    if size.0 * size.1 > MAX_FFMPEG_PIXELS {
        let (rgb, size) = shrink_by(rgb, size, size.0.max(size.1).div_ceil(PREVIEW_SIZE));
        return write_jpeg(&rgb, size, profile, path);
    }
    let fit = format!("scale='min({PREVIEW_SIZE},iw)':'min({PREVIEW_SIZE},ih)':force_original_aspect_ratio=decrease:flags=bicubic");
    let mut command = Command::new("ffmpeg");
    command.args(["-v", "error", "-y"]);
    let header = image_input(&mut command, size, profile);
    let mut child = command.args(["-vf", &fit, "-q:v", "3", "-frames:v", "1"]).arg(path).stdin(Stdio::piped()).spawn()?;
    let mut stdin = child.stdin.take().unwrap();
    stdin.write_all(&header)?;
    stdin.write_all(rgb)?;
    drop(stdin);
    let status = child.wait()?;
    if !status.success() {
        return Err(std::io::Error::other(format!("ffmpeg exited with {status}")));
    }
    Ok(())
}

/// Before/after JPEGs of a frame, written off the main thread at most every `interval`.
/// Each pair gets new file names, so viewers never show a half-written or cached image.
struct Previews {
    dir: PathBuf,
    interval: f64,
    last: Option<Instant>,
    busy: Arc<AtomicBool>,
    written: Arc<Mutex<VecDeque<[PathBuf; 2]>>>,
    reporter: Arc<Reporter>,
    input_size: (usize, usize),
    /// An image's color profile.
    profile: Option<Vec<u8>>,
    /// The model's output size over the input size.
    scale: usize,
}

impl Previews {
    fn offer(&mut self, index: usize, input: &[u8], output: &[u8], final_frame: bool) {
        if final_frame {
            // The last frame always gets a preview, after any one still being written.
            while self.busy.swap(true, Ordering::AcqRel) {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        } else if self.last.is_some_and(|t| t.elapsed().as_secs_f64() < self.interval)
            || self.busy.swap(true, Ordering::AcqRel)
        {
            return;
        }
        self.last = Some(Instant::now());
        let (input, output) = (input.to_vec(), output.to_vec());
        let (busy, written, reporter) = (self.busy.clone(), self.written.clone(), self.reporter.clone());
        let (dir, (w, h), scale, profile) = (self.dir.clone(), self.input_size, self.scale, self.profile.clone());
        let work = move || {
            let input_path = dir.join(format!("{index:08}-in.jpg"));
            let output_path = dir.join(format!("{index:08}-out.jpg"));
            let saved = write_jpeg(&input, (w, h), profile.as_deref(), &input_path)
                .and_then(|()| write_jpeg(&output, (scale * w, scale * h), profile.as_deref(), &output_path));
            if saved.is_ok() {
                reporter.event(
                    json!({"event": "preview", "frame": index, "input": input_path, "output": output_path}),
                    || format!("preview of frame {index}: {}", output_path.display()),
                );
                // Keep this pair and the one before it, which a viewer may still be loading.
                let mut written = written.lock().unwrap();
                written.push_back([input_path, output_path]);
                while written.len() > 2 {
                    for path in written.pop_front().unwrap() {
                        let _ = std::fs::remove_file(path);
                    }
                }
            }
            busy.store(false, Ordering::Release);
        };
        if final_frame {
            work();
        } else {
            std::thread::spawn(work);
        }
    }
}

/// GPU memory MLX holds at its peak while upscaling one image, in GiB: lines through runs on an
/// M5 Pro with int8 Wan (2x model: 10.0, 13.0 and 22.2 GiB at 1920x1080, 2560x1440 and
/// 3840x2160; 4x: 22.1, 35.0, 41.6 and 67.0 GiB at 1920x1080, 2560x1440, 2832x1592 and
/// 3840x2160). The process's own peak stops following it past about 48 GiB, where MLX starts
/// to release its buffer cache. Without neural accelerators Wan keeps its bfloat16 weights,
/// 4.1 GiB more at either scale (the 540p demo clip on an M5 Pro, `RELAYVSR_PORTABLE=1`).
fn image_peak_gib(scale: usize, width: usize, height: usize) -> f64 {
    let megapixels = (width * height) as f64 / 1e6;
    let weights = if neural_accelerators() { 0.0 } else { 4.1 };
    weights
        + match scale {
            2 => 6.0 + 2.0 * megapixels,
            _ => 7.2 + 7.2 * megapixels,
        }
}

/// Past this share of the installed memory an image still finishes, but slower, with other
/// programs moved to swap: 3840x2160 at 4x peaked at 105% of 64 GB and took 1.6 times as long
/// as the line through smaller images.
const MEMORY_TIGHT: f64 = 0.8;
/// Past this share an image is refused, beyond what has been run.
const MEMORY_LIMIT: f64 = 1.2;

/// An image too large for this Mac's memory; `--progress json` reports it with code
/// `image_too_large` and these fields, so a front end can word it.
#[derive(Debug)]
struct ImageTooLarge {
    needed_gb: f64,
    installed_gb: f64,
    fits_megapixels: f64,
    scale: usize,
    size: (usize, usize),
}

impl std::fmt::Display for ImageTooLarge {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let Self { needed_gb, installed_gb, fits_megapixels, scale, size: (w, h) } = self;
        write!(
            f,
            "a {w}x{h} image needs about {needed_gb:.0} GB of memory on the {scale}x model, more than this Mac's \
{installed_gb:.0} GB allows; images up to about {fits_megapixels:.1} megapixels fit"
        )
    }
}

impl std::error::Error for ImageTooLarge {}

/// The memory an image needs when it is more than this Mac holds comfortably.
struct MemoryTight {
    needed_gb: f64,
    installed_gb: f64,
}

fn installed_gib() -> Option<f64> {
    Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse::<f64>().ok())
        .map(|bytes| bytes / (1u64 << 30) as f64)
}

/// The tiles to upscale a `width` by `height` image in: `forced` if given, else the fewest
/// whose largest needs no more than `MEMORY_TIGHT` of this Mac's memory, else the smallest
/// tiles there are. Refuse the image when its largest tile would still need more than
/// `MEMORY_LIMIT`, saying how large an image fits, and flag one past `MEMORY_TIGHT`.
fn plan_tiles(
    scale: usize,
    width: usize,
    height: usize,
    forced: Option<(usize, usize)>,
) -> Result<(Grid, Option<MemoryTight>), Box<dyn std::error::Error>> {
    let installed = installed_gib();
    let grid = match (forced, installed) {
        (Some((cols, rows)), _) => Grid::new(width, height, cols, rows)
            .ok_or(format!("a {width}x{height} image cannot be cut in {cols}x{rows} tiles: they would be too narrow"))?,
        (None, Some(installed)) => {
            Grid::smallest(width, height, |w, h| image_peak_gib(scale, w, h) <= MEMORY_TIGHT * installed)
                .unwrap_or_else(|| Grid::finest(width, height))
        }
        (None, None) => Grid::whole(width, height),
    };
    let Some(installed) = installed else { return Ok((grid, None)) };
    let (w, h) = grid.largest();
    let needed = image_peak_gib(scale, w, h);
    if needed <= MEMORY_TIGHT * installed {
        return Ok((grid, None));
    }
    if needed <= MEMORY_LIMIT * installed {
        return Ok((grid, Some(MemoryTight { needed_gb: needed, installed_gb: installed })));
    }
    // An estimate: the megapixels one tile fits, times the most tiles an image is cut in.
    let base = image_peak_gib(scale, 0, 0);
    let per_tile = (MEMORY_LIMIT * installed - base) / (image_peak_gib(scale, 1000, 1000) - base);
    let fits = (per_tile * (tile::MAX_SIDE * tile::MAX_SIDE) as f64).max(0.0);
    Err(ImageTooLarge { needed_gb: needed, installed_gb: installed, fits_megapixels: fits, scale, size: (width, height) }.into())
}

/// Frames sampled across a video to find its black bars.
const BAR_SAMPLES: usize = 24;

/// Where the upscaled frames go: an MP4, or one image.
enum Output {
    Video(FrameWriter),
    Image(ImageWriter),
}

impl Output {
    fn write(&mut self, frame: Vec<u8>) -> relayvsr::error::Result<()> {
        match self {
            Self::Video(writer) => writer.write(frame),
            Self::Image(writer) => writer.write(frame),
        }
    }

    fn finish(self) -> relayvsr::error::Result<()> {
        match self {
            Self::Video(writer) => writer.finish(),
            Self::Image(writer) => writer.finish(),
        }
    }
}

fn run(args: &Args, reporter: Arc<Reporter>) -> Result<(), Box<dyn std::error::Error>> {
    let shrink_to = args.shrink_to.unwrap_or(usize::MAX);
    let image = if is_image(&args.input) { Some(read_image(&args.input)?.shrink_to(shrink_to)?) } else { None };
    let info = match &image {
        Some(image) => VideoInfo::image(image.width, image.height),
        None => probe(&args.input)?.shrink_to(shrink_to),
    };
    let available = info.frames.map(|n| n.saturating_sub(args.start_frame));
    let total = match (available, args.max_frames) {
        (Some(n), Some(max)) => Some(n.min(max)),
        (n, max) => n.or(max),
    };
    let scale = args.scale;
    // The weights folder holds `wan.safetensors` and `flash.safetensors` (4x) and
    // `wan_x2.safetensors` and `flash_x2.safetensors` (2x). Each scale runs only its own model.
    let suffix = if scale == 2 { "_x2" } else { "" };
    let [wan_path, flash_path] = ["wan", "flash"].map(|name| args.weights.join(format!("{name}{suffix}.safetensors")));
    let missing = [&wan_path, &flash_path].into_iter().find(|path| !path.exists());
    if let (ModelKind::RelayVsr, Some(missing)) = (args.model, missing) {
        return Err(format!("the {scale}x model is not installed: {} is missing", missing.display()).into());
    }
    let grid = match &image {
        Some(_) if args.model == ModelKind::RelayVsr => {
            let (grid, tight) = plan_tiles(scale, info.width, info.height, args.tiles)?;
            if let Some(MemoryTight { needed_gb, installed_gb }) = tight {
                reporter.event(
                    json!({"event": "warning", "code": "memory_tight", "needed_gb": needed_gb.round(), "installed_gb": installed_gb.round()}),
                    || format!("this image needs about {needed_gb:.0} GB of this Mac's {installed_gb:.0} GB: it will run slower and push other programs into swap"),
                );
            }
            Some(grid)
        }
        _ => None,
    };
    let crop = match (&image, total) {
        (None, Some(frames)) if !args.black_bars => {
            Crop::detect(&sample_frames(&args.input, &info, args.start_frame, frames, BAR_SAMPLES)?, info.width, info.height)
        }
        _ => Crop::whole(info.width, info.height),
    };
    reporter.event(
        json!({
            "event": "start",
            "frames": total,
            "width": info.width,
            "height": info.height,
            "output_width": scale * info.width,
            "output_height": scale * info.height,
            "fps": info.fps,
            "output": args.output,
            "image": image.is_some(),
            "picture": (!crop.is_whole()).then(|| json!({"x": crop.x, "y": crop.y, "width": crop.width, "height": crop.height})),
            "tiles": grid.map(|g| json!({"cols": g.cols, "rows": g.rows})),
        }),
        || {
            let picture = if crop.is_whole() {
                String::new()
            } else {
                format!(", picture {}x{} at ({}, {}) inside black bars", crop.width, crop.height, crop.x, crop.y)
            };
            let tiles = match grid {
                Some(g) if g.count() > 1 => format!(", in {}x{} tiles", g.cols, g.rows),
                _ => String::new(),
            };
            format!("{}x{} at {} fps, {} frames{picture}{tiles}", info.width, info.height, info.frame_rate, total.map_or("?".into(), |n| n.to_string()))
        },
    );
    let model = match args.model {
        ModelKind::RelayVsr => {
            let wan = WanModel::load(&mut Checkpoint::open(wan_path)?)?;
            Model::RelayVsr(Box::new((wan, FlashModel::load(&mut Checkpoint::open(flash_path)?, Dtype::Bfloat16)?)))
        }
        ModelKind::Apple(scaler) => {
            let mut last = None;
            Model::Apple(AppleUpscaler::new(scaler, crop.width, crop.height, scale, |done| {
                let percent = (100.0 * done) as u32;
                if last.replace(percent) != Some(percent) {
                    reporter.event(json!({"event": "model_download", "percent": percent}), || format!("downloading Apple's model: {percent}%"));
                }
            })?)
        }
    };

    let size = (scale * info.width, scale * info.height);
    let profile = image.as_ref().and_then(|image| image.profile.clone());
    let (frames, mut writer): (Box<dyn Iterator<Item = _>>, Output) = match image {
        Some(image) => {
            let writer = ImageWriter::create(&args.output, &args.input, &image, scale)?;
            (Box::new(std::iter::once(Ok(image.rgb))), Output::Image(writer))
        }
        None => {
            let frames = FrameReader::open(&args.input, &info, args.decoder)?
                .skip(args.start_frame)
                .take(args.max_frames.unwrap_or(usize::MAX));
            let audio = info.audio_codec.as_deref().map(|codec| AudioSource {
                path: &args.input,
                codec,
                start_seconds: info.time_of(args.start_frame),
                duration_seconds: args.max_frames.map(|n| info.time_of(args.start_frame + n) - info.time_of(args.start_frame)),
            });
            (Box::new(frames), Output::Video(FrameWriter::create(&args.output, size, &info, args.start_frame, audio, args.encoder)?))
        }
    };
    let mut previews = match &args.preview_dir {
        Some(dir) => {
            std::fs::create_dir_all(dir)?;
            Some(Previews {
                dir: dir.clone(),
                interval: args.preview_interval,
                last: None,
                busy: Arc::new(AtomicBool::new(false)),
                written: Arc::default(),
                reporter: reporter.clone(),
                input_size: (info.width, info.height),
                profile,
                scale,
            })
        }
        None => None,
    };

    // The models see the picture inside the bars; each whole frame waits here until its
    // upscaled picture comes back, in the same order.
    let (whole_frames, uncut) = std::sync::mpsc::channel();
    let mut frames = frames.map(move |frame: relayvsr::error::Result<Vec<u8>>| {
        let frame = frame?;
        let picture = crop.cut(&frame);
        let _ = whole_frames.send(frame);
        Ok(picture)
    });
    let mut warned_bars = false;
    let started = Instant::now();
    let mut done = 0;
    // Seconds from the frame before to each frame the models upscaled. Repeated frames inside
    // a still shot, and the time spent writing them, stay out of the rate.
    let mut upscale_seconds: Vec<f64> = vec![];
    let mut last_emitted = 0.0;
    let mut emit = |Upscaled { index, rgb: picture, repeated }| -> relayvsr::error::Result<()> {
        done += 1;
        let input = uncut.recv().expect("every frame the models upscale was read");
        let Composed { rgb: output, bars_lit } = crop.compose(&input, picture, scale);
        if bars_lit && !warned_bars {
            warned_bars = true;
            reporter.event(
                json!({"event": "warning", "code": "bars_lit", "frame": index}),
                || format!("frame {index} has more than black in its bars: they are upscaled bilinearly there; --upscale-black-bars runs the models on them"),
            );
        }
        if let Some(previews) = &mut previews {
            previews.offer(index, &input, &output, Some(done) == total);
        }
        writer.write(output)?;
        let elapsed = started.elapsed().as_secs_f64();
        if !repeated {
            upscale_seconds.push(elapsed - last_emitted);
        }
        last_emitted = elapsed;
        let recent = &upscale_seconds[upscale_seconds.len().saturating_sub(RATE_WINDOW)..];
        let per_frame = recent.iter().sum::<f64>() / recent.len().max(1) as f64;
        let eta = total.map(|t| t.saturating_sub(done) as f64 * per_frame);
        reporter.event(
            json!({"event": "progress", "frame": index, "done": done, "total": total, "elapsed": elapsed, "seconds_per_frame": per_frame, "eta": eta}),
            || format!("frame {index}: {per_frame:.2} s per frame, {} s left", eta.map_or("?".into(), |e| format!("{e:.0}"))),
        );
        Ok(())
    };
    match model {
        Model::Apple(mut upscaler) => {
            for (index, frame) in frames.enumerate() {
                emit(Upscaled { index, rgb: upscaler.upscale(&frame?)?, repeated: false })?;
            }
        }
        Model::RelayVsr(models) => {
            let (wan, flash) = &*models;
            match grid {
                Some(grid) => {
                    let picture = frames.next().expect("an image is one frame")?;
                    let rgb = tile::upscale(wan, flash, grid, args.seed, &picture, |done| {
                        let total = grid.count();
                        if total > 1 {
                            reporter.event(json!({"event": "tile", "done": done, "total": total}), || format!("tile {done} of {total}"));
                        }
                    })?;
                    emit(Upscaled { index: 0, rgb, repeated: false })?;
                }
                None => {
                    Upscaler::new(wan, flash, crop.height, crop.width, args.seed)?.reuse_still(!args.every_frame).run(frames, emit)?;
                }
            }
        }
    }
    writer.finish()?;
    let elapsed = started.elapsed().as_secs_f64();
    // MLX's memory; Apple's models do not use MLX.
    let peak = match args.model {
        ModelKind::RelayVsr => Some(mlx_rs::memory::peak_memory()? as f64 / (1u64 << 30) as f64),
        ModelKind::Apple(_) => None,
    };
    let count = done;
    let [input_bytes, output_bytes] = [&args.input, &args.output].map(|path| std::fs::metadata(path).map_or(0, |file| file.len()));
    reporter.event(
        json!({"event": "done", "output": args.output, "frames": count, "elapsed": elapsed, "peak_memory_gib": peak, "input_bytes": input_bytes, "output_bytes": output_bytes}),
        || {
            let memory = peak.map_or(String::new(), |peak| format!(", peak GPU memory {peak:.1} GiB"));
            format!("{count} frames in {elapsed:.1} s ({:.2} s per frame){memory}", elapsed / count.max(1) as f64)
        },
    );
    Ok(())
}

/// A Mac app started from Finder hands its children `PATH=/usr/bin:/bin:/usr/sbin:/sbin`, which
/// leaves out Homebrew's ffmpeg: look in Homebrew's folders after the ones `PATH` names.
fn add_homebrew_to_path() {
    let mut dirs: Vec<PathBuf> = std::env::var_os("PATH").map(|p| std::env::split_paths(&p).collect()).unwrap_or_default();
    for dir in ["/opt/homebrew/bin", "/usr/local/bin"] {
        if !dirs.iter().any(|d| d == Path::new(dir)) {
            dirs.push(dir.into());
        }
    }
    if let Ok(path) = std::env::join_paths(dirs) {
        // SAFETY: called first thing in main, before any other thread starts.
        unsafe { std::env::set_var("PATH", path) };
    }
}

/// Inside Unsquish.app MLX's kernels are in Contents/Resources, as codesign allows only code in
/// Contents/MacOS. Elsewhere MLX loads them from where mlx-sys installed them when it was built.
fn use_bundled_metallib() {
    use std::os::unix::ffi::OsStrExt;
    let Some(path) = std::env::current_exe().ok().and_then(|exe| Some(exe.parent()?.join("../Resources/mlx.metallib"))) else {
        return;
    };
    if let (true, Ok(path)) = (path.is_file(), std::ffi::CString::new(path.as_os_str().as_bytes())) {
        // SAFETY: a NUL-terminated path, set before MLX loads its library.
        unsafe { mlx_sys::mlx_metal_set_metallib_path(path.as_ptr()) };
    }
}

fn main() {
    add_homebrew_to_path();
    use_bundled_metallib();
    let args = match parse_args() {
        Ok(args) => args,
        Err(message) => {
            eprintln!("{message}");
            std::process::exit(2);
        }
    };
    let reporter = Arc::new(Reporter { json: args.json });
    if args.json {
        // A panic still prints to stderr, but its last line there is only a hint about
        // RUST_BACKTRACE: report the message itself as the error event.
        let default_hook = std::panic::take_hook();
        let hook_reporter = reporter.clone();
        std::panic::set_hook(Box::new(move |info| {
            default_hook(info);
            let payload = info.payload();
            let message = payload
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "panic".into());
            hook_reporter.event(json!({"event": "error", "message": message}), String::new);
        }));
    }
    if let Err(error) = run(&args, reporter.clone()) {
        let mut event = json!({"event": "error", "message": error.to_string()});
        if let Some(e) = error.downcast_ref::<ImageTooLarge>() {
            event["code"] = json!("image_too_large");
            event["needed_gb"] = json!(e.needed_gb.round());
            event["installed_gb"] = json!(e.installed_gb.round());
            event["fits_megapixels"] = json!((e.fits_megapixels * 10.0).floor() / 10.0);
        }
        reporter.event(event, || format!("error: {error}"));
        std::process::exit(1);
    }
}
