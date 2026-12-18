//! Time the whole Upscaler on synthetic frames, without ffmpeg: per-frame intervals and
//! peak GPU memory, for either model scale.
//!
//!     cargo run -p relayvsr --release --example pipeline_bench -- <weights dir> <2|4> <height> <width> <frames>

use std::time::Instant;

use mlx_rs::Dtype;
use relayvsr::checkpoint::Checkpoint;
use relayvsr::flash::model::FlashModel;
use relayvsr::pipeline::Upscaler;
use relayvsr::wan::model::WanModel;

fn main() -> relayvsr::error::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [dir, scale, height, width, frames] = &args[..] else {
        panic!("usage: pipeline_bench <weights dir> <2|4> <height> <width> <frames>");
    };
    let suffix = if scale == "2" { "_x2" } else { "" };
    let (height, width, frames): (usize, usize, usize) = (height.parse().unwrap(), width.parse().unwrap(), frames.parse().unwrap());
    let dir = std::path::Path::new(dir);
    let wan = WanModel::load(&mut Checkpoint::open(dir.join(format!("wan{suffix}.safetensors")))?)?;
    let flash = FlashModel::load(&mut Checkpoint::open(dir.join(format!("flash{suffix}.safetensors")))?, Dtype::Bfloat16)?;
    let upscaler = Upscaler::new(&wan, &flash, height, width, 0)?;
    let input: Vec<Vec<u8>> = (0..frames)
        .map(|i| (0..height * width * 3).map(|p| ((p * 7 + i * 13) % 251) as u8).collect())
        .collect();
    mlx_rs::memory::reset_peak_memory()?;
    let start = Instant::now();
    let mut last = start;
    let mut gaps = vec![];
    upscaler.run(input.into_iter().map(Ok), |frame| {
        let now = Instant::now();
        gaps.push((frame.index, (now - last).as_secs_f64(), frame.rgb.len()));
        last = now;
        Ok(())
    })?;
    let total = start.elapsed().as_secs_f64();
    for (index, gap, _) in &gaps {
        print!("{index}:{gap:.2} ");
    }
    println!();
    let peak = mlx_rs::memory::peak_memory()? as f64 / (1u64 << 30) as f64;
    println!("{scale}x {height}x{width}: {} frames in {total:.1} s ({:.2} s per frame), peak GPU memory {peak:.1} GiB", gaps.len(), total / gaps.len() as f64);
    Ok(())
}
