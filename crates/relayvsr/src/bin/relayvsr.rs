//! Upscale a video 4x with RelayVSR.
//!
//!     relayvsr <input> <output.mp4> [--seed N] [--start-frame N] [--max-frames N]

use std::path::PathBuf;
use std::time::Instant;

use mlx_rs::Dtype;
use relayvsr::checkpoint::Checkpoint;
use relayvsr::flash::model::FlashModel;
use relayvsr::pipeline::Upscaler;
use relayvsr::video::{probe, AudioSource, FrameReader, FrameWriter};
use relayvsr::wan::model::WanModel;

struct Args {
    input: PathBuf,
    output: PathBuf,
    weights: PathBuf,
    seed: u64,
    start_frame: usize,
    max_frames: Option<usize>,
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
            flag if flag.starts_with("--") => return Err(format!("unknown option {flag}")),
            _ => positional.push(PathBuf::from(arg)),
        }
    }
    let [input, output] = <[PathBuf; 2]>::try_from(positional)
        .map_err(|_| "usage: relayvsr <input> <output.mp4> [--seed N] [--start-frame N] [--max-frames N] [--weights DIR]".to_owned())?;
    (args.input, args.output) = (input, output);
    Ok(args)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = parse_args()?;
    let info = probe(&args.input)?;
    let started = Instant::now();
    let wan = WanModel::load(&mut Checkpoint::open(args.weights.join("wan.safetensors"))?)?;
    let flash = FlashModel::load(&mut Checkpoint::open(args.weights.join("flash.safetensors"))?, Dtype::Bfloat16)?;
    eprintln!("{}x{} at {} fps, models opened in {:.1} s", info.width, info.height, info.frame_rate, started.elapsed().as_secs_f32());

    let frames = FrameReader::open(&args.input, &info)?
        .skip(args.start_frame)
        .take(args.max_frames.unwrap_or(usize::MAX));
    let audio = info.audio_codec.as_deref().map(|codec| AudioSource {
        path: &args.input,
        codec,
        start_seconds: args.start_frame as f64 / info.fps,
        duration_seconds: args.max_frames.map(|n| n as f64 / info.fps),
    });
    let mut writer = FrameWriter::create(&args.output, 4 * info.width, 4 * info.height, &info.frame_rate, audio)?;

    let upscaler = Upscaler::new(&wan, &flash, info.height, info.width, args.seed);
    let started = Instant::now();
    let mut count = 0;
    upscaler.run(frames, |index, rgb| {
        writer.write(rgb)?;
        count += 1;
        if count % 16 == 0 {
            let elapsed = started.elapsed().as_secs_f64();
            eprintln!("frame {index}: {:.2} s per frame", elapsed / count as f64);
        }
        Ok(())
    })?;
    writer.finish()?;
    let elapsed = started.elapsed().as_secs_f64();
    let peak = mlx_rs::memory::peak_memory()? as f64 / (1u64 << 30) as f64;
    eprintln!(
        "{count} frames in {elapsed:.1} s ({:.2} s per frame), peak GPU memory {peak:.1} GiB",
        elapsed / count.max(1) as f64
    );
    Ok(())
}
