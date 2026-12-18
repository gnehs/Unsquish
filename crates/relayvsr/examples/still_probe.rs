//! Measure what reusing the upscaled frame across still shots costs and saves, on raw RGB24
//! frames (`ffmpeg -i clip.mp4 -f rawvideo -pix_fmt rgb24 clip.rgb`), with the 4x model.
//!
//!     cargo run -p relayvsr --release --example still_probe -- <weights dir> speed <frames.rgb> <width> <height>
//!     cargo run -p relayvsr --release --example still_probe -- <weights dir> truth <frames.rgb> <width> <height> <original.rgb>
//!     cargo run -p relayvsr --release --example still_probe -- <weights dir> shift <frames.rgb> <width> <height>
//!
//! `speed` times every frame against reuse, alternating twice, and prints each frame's PSNR
//! between the two. `truth` prints each frame's PSNR from the original the frames were
//! downscaled from, with and without reuse. `shift` runs every frame twice, the second time
//! without the first frame, and prints the PSNR of the frames from 64 on: how far the output
//! moves when only the keyframes move, which reuse also does to the frames after a still shot.

use std::time::Instant;

use mlx_rs::Dtype;
use relayvsr::checkpoint::Checkpoint;
use relayvsr::flash::model::FlashModel;
use relayvsr::pipeline::Upscaler;
use relayvsr::wan::model::WanModel;

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    let mse = a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).powi(2)).sum::<f64>() / a.len() as f64;
    10.0 * (255.0f64 * 255.0 / mse).log10()
}

fn line(values: impl Iterator<Item = f64>) -> String {
    values.map(|x| format!("{x:.1}")).collect::<Vec<_>>().join(" ")
}

fn main() -> relayvsr::error::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [dir, mode, raw, width, height, rest @ ..] = &args[..] else {
        panic!("usage: still_probe <weights dir> speed|truth|shift <frames.rgb> <width> <height> [original.rgb]");
    };
    let (width, height): (usize, usize) = (width.parse().unwrap(), height.parse().unwrap());
    let dir = std::path::Path::new(dir);
    let wan = WanModel::load(&mut Checkpoint::open(dir.join("wan.safetensors"))?)?;
    let flash = FlashModel::load(&mut Checkpoint::open(dir.join("flash.safetensors"))?, Dtype::Bfloat16)?;
    let input: Vec<Vec<u8>> = std::fs::read(raw).unwrap().chunks_exact(width * height * 3).map(<[u8]>::to_vec).collect();
    let run = |frames: &[Vec<u8>], reuse: bool| -> relayvsr::error::Result<Vec<Vec<u8>>> {
        let upscaler = Upscaler::new(&wan, &flash, height, width, 42)?.reuse_still(reuse);
        let mut out = vec![];
        let start = Instant::now();
        upscaler.run(frames.iter().cloned().map(Ok), |frame| {
            out.push(frame.rgb);
            Ok(())
        })?;
        println!("reuse={reuse}: {} frames in {:.1} s", out.len(), start.elapsed().as_secs_f64());
        Ok(out)
    };
    match mode.as_str() {
        "speed" => {
            let mut last = (vec![], vec![]);
            for _ in 0..2 {
                last = (run(&input, false)?, run(&input, true)?);
            }
            let (every, reuse) = last;
            println!("reuse vs every frame: {}", line(every.iter().zip(&reuse).map(|(a, b)| psnr(a, b))));
        }
        "truth" => {
            let original = std::fs::read(&rest[0]).unwrap();
            for reuse in [false, true] {
                let out = run(&input, reuse)?;
                println!("reuse={reuse} vs original: {}", line(out.iter().map(|o| psnr(o, &original))));
            }
        }
        "shift" => {
            let every = run(&input, false)?;
            let shifted = run(&input[1..], false)?;
            println!("keyframes one frame later: {}", line((64..every.len()).map(|t| psnr(&every[t], &shifted[t - 1]))));
        }
        _ => panic!("unknown mode {mode}"),
    }
    Ok(())
}
