//! Time Wan keyframes on random inputs at a given LQ resolution.
//!
//!     cargo run -p relayvsr --release --example wan_bench -- 540 960 8

use std::time::Instant;

use mlx_rs::{random, Dtype};
use relayvsr::checkpoint::Checkpoint;
use relayvsr::wan::model::WanModel;

fn main() -> relayvsr::error::Result<()> {
    let args: Vec<usize> = std::env::args().skip(1).map(|a| a.parse().expect("number")).collect();
    let [height, width, keyframes] = args[..] else {
        panic!("usage: wan_bench <lq height> <lq width> <keyframes>");
    };
    let weights = concat!(env!("CARGO_MANIFEST_DIR"), "/../../inference/weights/wan.safetensors");
    let start = Instant::now();
    let model = WanModel::load(&mut Checkpoint::open(weights)?)?;
    println!("load {:.1} s", start.elapsed().as_secs_f32());

    // The pipeline pads the LQ frame to a multiple of 8, then upsamples it 4x.
    let (h, w) = (4 * height.next_multiple_of(8) as i32, 4 * width.next_multiple_of(8) as i32);
    let channels = model.config().in_channels;
    let mut stream = model.stream(1000.0)?;
    let mut times = vec![];
    for index in 0..keyframes {
        let lq = random::uniform::<_, f32>(-1.0, 1.0, &[1, h, w, 3], None)?.as_dtype(Dtype::Bfloat16)?;
        let noise = random::normal::<f32>(&[1, h / 16, w / 16, channels], None, None, None)?;
        lq.eval()?;
        noise.eval()?;
        let start = Instant::now();
        let flow = model.forward(&mut stream, &noise, &lq)?;
        flow.eval()?;
        let seconds = start.elapsed().as_secs_f32();
        println!("keyframe {index}: {seconds:.2} s");
        times.push(seconds);
    }
    let first_full = 4.min(times.len() - 1);
    let steady = &mut times[first_full..];
    steady.sort_by(f32::total_cmp);
    println!("median with a full cache: {:.2} s", steady[steady.len() / 2]);
    Ok(())
}
