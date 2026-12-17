//! Time Wan keyframes on random inputs at a given LQ resolution.
//!
//!     cargo run -p relayvsr --release --example wan_bench -- 540 960 8
//!     cargo run -p relayvsr --release --example wan_bench -- 1080 1920 8 path/to/wan_x2.safetensors

use std::time::Instant;

use mlx_rs::{random, Dtype};
use relayvsr::checkpoint::Checkpoint;
use relayvsr::wan::model::WanModel;

fn main() -> relayvsr::error::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let number = |i: usize| -> usize { args.get(i).expect("usage: wan_bench <lq height> <lq width> <keyframes> [weights]").parse().expect("number") };
    let (height, width, keyframes) = (number(0), number(1), number(2));
    let default = concat!(env!("CARGO_MANIFEST_DIR"), "/../../inference/weights/wan.safetensors");
    let weights = args.get(3).map_or(default, String::as_str);
    let start = Instant::now();
    let model = WanModel::load(&mut Checkpoint::open(weights)?)?;
    println!("load {:.1} s", start.elapsed().as_secs_f32());

    // The pipeline pads the LQ frame to two latent pixels; the 4x model then reads it
    // upsampled 4x, the 2x model as it is. Latent pixels cover 16 LQ-model pixels.
    let scale = model.config().upscale_factor() as usize;
    let pad = 2 * 16 / scale;
    let lq_scale = if scale == 4 { 4 } else { 1 };
    let (h, w) = ((lq_scale * height.next_multiple_of(pad)) as i32, (lq_scale * width.next_multiple_of(pad)) as i32);
    let latent_stride = if scale == 4 { 16 } else { 8 };
    let channels = model.config().in_channels;
    let mut stream = model.stream(1000.0)?;
    let mut times = vec![];
    for index in 0..keyframes {
        let lq = random::uniform::<_, f32>(-1.0, 1.0, &[1, h, w, 3], None)?.as_dtype(Dtype::Bfloat16)?;
        let noise = random::normal::<f32>(&[1, h / latent_stride, w / latent_stride, channels], None, None, None)?;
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
