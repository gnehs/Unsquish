//! Upscale a video with RelayVSR.
//!
//!     relayvsr <input> <output.mp4> [options]
//!
//! With `--progress json`, stdout carries one JSON event per line for a front end:
//! `start`, `progress`, `preview` and `done`, or `error` before a non-zero exit.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use mlx_rs::Dtype;
use relayvsr::checkpoint::Checkpoint;
use relayvsr::flash::model::FlashModel;
use relayvsr::pipeline::Upscaler;
use relayvsr::video::{probe, AudioSource, Decoder, Encoder, FrameReader, FrameWriter};
use relayvsr::wan::model::WanModel;
use serde_json::json;

const USAGE: &str = "usage: relayvsr <input> <output.mp4> [--scale 2|4] [--encoder x264|h264-videotoolbox|hevc-videotoolbox] \
[--decoder software|videotoolbox] [--seed N] [--start-frame N] [--max-frames N] [--weights DIR] \
[--progress text|json] [--preview-dir DIR] [--preview-interval SECONDS]";

/// Longest side of preview images, in pixels: enough for a viewer to zoom into 4K output.
const PREVIEW_SIZE: usize = 3840;
/// Frames the time estimate averages over, about two keyframe windows.
const RATE_WINDOW: usize = 32;

struct Args {
    input: PathBuf,
    output: PathBuf,
    weights: PathBuf,
    seed: u64,
    start_frame: usize,
    max_frames: Option<usize>,
    /// Output size over input size. 2 runs the native 2x model when its weights are present,
    /// and otherwise halves the 4x model's output.
    scale: usize,
    encoder: Encoder,
    decoder: Decoder,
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
        encoder: Encoder::X264,
        decoder: Decoder::Software,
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
            "--encoder" => args.encoder = value("--encoder")?.parse()?,
            "--decoder" => args.decoder = value("--decoder")?.parse()?,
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
fn write_jpeg(rgb: &[u8], width: usize, height: usize, path: &Path) -> std::io::Result<()> {
    let fit = format!("scale='min({PREVIEW_SIZE},iw)':'min({PREVIEW_SIZE},ih)':force_original_aspect_ratio=decrease:flags=bicubic");
    let mut child = Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24"])
        .args(["-s", &format!("{width}x{height}"), "-i", "-", "-vf", &fit, "-q:v", "3", "-frames:v", "1"])
        .arg(path)
        .stdin(Stdio::piped())
        .spawn()?;
    child.stdin.take().unwrap().write_all(rgb)?;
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
        let (dir, (w, h), scale) = (self.dir.clone(), self.input_size, self.scale);
        let work = move || {
            let input_path = dir.join(format!("{index:08}-in.jpg"));
            let output_path = dir.join(format!("{index:08}-out.jpg"));
            let saved = write_jpeg(&input, w, h, &input_path)
                .and_then(|()| write_jpeg(&output, scale * w, scale * h, &output_path));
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

fn run(args: &Args, reporter: Arc<Reporter>) -> Result<(), Box<dyn std::error::Error>> {
    let info = probe(&args.input)?;
    let available = info.frames.map(|n| n.saturating_sub(args.start_frame));
    let total = match (available, args.max_frames) {
        (Some(n), Some(max)) => Some(n.min(max)),
        (n, max) => n.or(max),
    };
    let scale = args.scale;
    // The weights folder holds `wan.safetensors` and `flash.safetensors` (4x), and optionally
    // `wan_x2.safetensors` and `flash_x2.safetensors` (native 2x).
    let native_x2 = ["wan_x2", "flash_x2"].map(|name| args.weights.join(format!("{name}.safetensors")));
    let suffix = if scale == 2 && native_x2.iter().all(|path| path.exists()) { "_x2" } else { "" };
    let model_scale = if suffix.is_empty() { 4 } else { 2 };
    reporter.event(
        json!({
            "event": "start",
            "frames": total,
            "width": info.width,
            "height": info.height,
            "output_width": scale * info.width,
            "output_height": scale * info.height,
            "model_scale": model_scale,
            "fps": info.fps,
            "output": args.output,
        }),
        || format!("{}x{} at {} fps, {} frames", info.width, info.height, info.frame_rate, total.map_or("?".into(), |n| n.to_string())),
    );    let wan = WanModel::load(&mut Checkpoint::open(args.weights.join(format!("wan{suffix}.safetensors")))?)?;
    let flash = FlashModel::load(&mut Checkpoint::open(args.weights.join(format!("flash{suffix}.safetensors")))?, Dtype::Bfloat16)?;
    let upscaler = Upscaler::new(&wan, &flash, info.height, info.width, args.seed)?;

    let frames = FrameReader::open(&args.input, &info, args.decoder)?
        .skip(args.start_frame)
        .take(args.max_frames.unwrap_or(usize::MAX));
    let audio = info.audio_codec.as_deref().map(|codec| AudioSource {
        path: &args.input,
        codec,
        start_seconds: args.start_frame as f64 / info.fps,
        duration_seconds: args.max_frames.map(|n| n as f64 / info.fps),
    });
    let frame = (model_scale * info.width, model_scale * info.height);
    let size = (scale * info.width, scale * info.height);
    let mut writer = FrameWriter::create(&args.output, frame, size, &info.frame_rate, audio, args.encoder)?;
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
                scale: model_scale,
            })
        }
        None => None,
    };

    let started = Instant::now();
    let mut finished_at: Vec<f64> = vec![];
    upscaler.run(frames, |index, input, output| {
        let done = finished_at.len() + 1;
        if let Some(previews) = &mut previews {
            previews.offer(index, input, &output, Some(done) == total);
        }
        writer.write(output)?;
        let elapsed = started.elapsed().as_secs_f64();
        finished_at.push(elapsed);
        let recent = finished_at.len().saturating_sub(RATE_WINDOW + 1);
        let per_frame = (elapsed - if recent > 0 { finished_at[recent] } else { 0.0 }) / (done - recent).max(1) as f64;
        let eta = total.map(|t| t.saturating_sub(done) as f64 * per_frame);
        reporter.event(
            json!({"event": "progress", "frame": index, "done": done, "total": total, "elapsed": elapsed, "seconds_per_frame": per_frame, "eta": eta}),
            || format!("frame {index}: {per_frame:.2} s per frame, {} s left", eta.map_or("?".into(), |e| format!("{e:.0}"))),
        );
        Ok(())
    })?;
    writer.finish()?;
    let elapsed = started.elapsed().as_secs_f64();
    let peak = mlx_rs::memory::peak_memory()? as f64 / (1u64 << 30) as f64;
    let count = finished_at.len();
    reporter.event(
        json!({"event": "done", "output": args.output, "frames": count, "elapsed": elapsed, "peak_memory_gib": peak}),
        || format!("{count} frames in {elapsed:.1} s ({:.2} s per frame), peak GPU memory {peak:.1} GiB", elapsed / count.max(1) as f64),
    );
    Ok(())
}

fn main() {
    let args = match parse_args() {
        Ok(args) => args,
        Err(message) => {
            eprintln!("{message}");
            std::process::exit(2);
        }
    };
    let reporter = Arc::new(Reporter { json: args.json });
    if let Err(error) = run(&args, reporter.clone()) {
        reporter.event(json!({"event": "error", "message": error.to_string()}), || format!("error: {error}"));
        std::process::exit(1);
    }
}
