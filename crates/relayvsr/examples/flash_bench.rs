//! Time Flash decoding on random inputs at a given LR resolution: two endpoint
//! conditions, then one window of frames.
//!
//!     cargo run -p relayvsr --release --example flash_bench -- 540 960 16

use std::time::Instant;

use mlx_rs::{random, Dtype};
use relayvsr::checkpoint::Checkpoint;
use relayvsr::flash::model::FlashModel;

fn main() -> relayvsr::error::Result<()> {
    let args: Vec<usize> = std::env::args().skip(1).map(|a| a.parse().expect("number")).collect();
    let [height, width, frames] = args[..] else {
        panic!("usage: flash_bench <lr height> <lr width> <frames>");
    };
    let weights = concat!(env!("CARGO_MANIFEST_DIR"), "/../../inference/weights/flash.safetensors");
    let model = FlashModel::load(&mut Checkpoint::open(weights)?, Dtype::Bfloat16)?;
    // The pipeline pads the LR frame to a multiple of 8.
    let (h, w) = (height.next_multiple_of(8) as i32, width.next_multiple_of(8) as i32);

    let mut conditions = vec![];
    for _ in 0..2 {
        let latent = random::normal::<f32>(&[1, h / 4, w / 4, 48], None, None, None)?;
        latent.eval()?;
        let start = Instant::now();
        let prepared = model.prepare_condition(&latent)?;
        for (key, value) in &prepared.caches {
            key.eval()?;
            value.eval()?;
        }
        println!("condition: {:.3} s", start.elapsed().as_secs_f32());
        conditions.push(prepared);
    }

    let mut stream = model.begin_stream(&conditions[0], &conditions[1])?;
    let mut times = vec![];
    for index in 0..frames {
        let lr = random::uniform::<_, f32>(-1.0, 1.0, &[1, h, w, 3], None)?.as_dtype(Dtype::Bfloat16)?;
        lr.eval()?;
        let start = Instant::now();
        model.decode(&mut stream, &lr)?.eval()?;
        let seconds = start.elapsed().as_secs_f32();
        println!("frame {index}: {seconds:.3} s");
        times.push(seconds);
    }
    let steady = &mut times[1.min(frames - 1)..];
    steady.sort_by(f32::total_cmp);
    println!("median after the first frame: {:.3} s", steady[steady.len() / 2]);
    Ok(())
}
