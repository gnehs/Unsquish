//! Break one steady-state Flash frame into its parts: the 4x model at 540p by default,
//! or any checkpoint at a given LR size.
//!
//!     cargo run -p relayvsr --release --example flash_profile
//!     cargo run -p relayvsr --release --example flash_profile -- path/to/flash_x2.safetensors 1088 1920

use std::time::Instant;

use mlx_rs::{ops, random, Array, Dtype};
use relayvsr::checkpoint::Checkpoint;
use relayvsr::flash::attention::LocalAttention;
use relayvsr::flash::model::FlashModel;
use relayvsr::flash::rope::PlaneRope;
use relayvsr::int8::Precision;

const RUNS: usize = 15;

fn time(name: &str, mut run: impl FnMut() -> Array) -> f64 {
    for _ in 0..3 {
        run().eval().unwrap();
    }
    let mut ms: Vec<f64> = (0..RUNS)
        .map(|_| {
            let start = Instant::now();
            run().eval().unwrap();
            start.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    ms.sort_by(f64::total_cmp);
    println!("{name:<48} {:8.2} ms   ({:.2} to {:.2})", ms[RUNS / 2], ms[0], ms[RUNS - 1]);
    ms[RUNS / 2]
}

fn bf16(shape: &[i32]) -> Array {
    let x = random::normal::<f32>(shape, None, None, None).unwrap().as_dtype(Dtype::Bfloat16).unwrap();
    x.eval().unwrap();
    x
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let default = concat!(env!("CARGO_MANIFEST_DIR"), "/../../inference/weights/flash.safetensors");
    let weights = args.first().map_or(default, String::as_str);
    let size = |i: usize, fallback: i32| args.get(i).map_or(fallback, |a| a.parse().expect("LR size"));
    let model = FlashModel::load(&mut Checkpoint::open(weights).unwrap(), Dtype::Bfloat16).unwrap();
    let config = model.config();
    let v = config.variant().unwrap();
    let hidden = config.hidden_dim(v.dim);
    let (height, width) = (size(1, 544), size(2, 960));
    let stride = model.token_stride() as i32;
    let grid = ((height / stride) as usize, (width / stride) as usize);
    let n = (grid.0 * grid.1) as i32;
    println!("{}x model, LR {height}x{width}", model.scale());
    println!("tokens {n}, dim {}, heads {}/{}, ffn {hidden}, depth {}, head dim {}", v.dim, v.heads, v.kv_heads, v.depth, config.spatial_head_dim);

    let latent = |_| random::normal::<f32>(&[1, height / stride, width / stride, 48], None, None, None).unwrap();
    let start = model.prepare_condition(&latent(0)).unwrap();
    let end = model.prepare_condition(&latent(1)).unwrap();
    let mut stream = model.begin_stream(&start, &end).unwrap();
    let lr = bf16(&[1, height, width, 3]);
    for _ in 0..2 {
        model.decode(&mut stream, &lr).unwrap().eval().unwrap();
    }
    let total = time("whole frame (decode)", || model.decode(&mut stream, &lr).unwrap());
    let encode = time("encode LR", || model.encode_lr(&lr).unwrap());
    let tokens = bf16(&[1, n, v.dim]);
    let reconstruct = time("reconstruct (head, then fused shuffle + bicubic)", || model.reconstruct(&tokens, &lr).unwrap());
    let blocks = total - encode - reconstruct;
    println!("{:<48} {blocks:8.2} ms  (whole minus the two above; {:.2} ms per block)", "blocks", blocks / v.depth as f64);

    println!("-- one block's pieces --");
    let x = bf16(&[n, v.dim]);
    let w = |o| bf16(&[v.dim, o]);
    let mm = |name: &str, a: &Array, b: &Array, count: f64| time(name, || ops::matmul(a, b).unwrap()) * count;
    let kv = v.kv_heads * 64;
    let mut sum = 0.0;
    sum += mm("q + output projections x2", &x, &w(v.dim), 2.0);
    sum += mm("k, v projections x2", &x, &w(kv), 2.0);
    sum += mm("gate_up", &x, &w(2 * hidden), 1.0);
    let inner = bf16(&[n, hidden]);
    sum += mm("down", &inner, &bf16(&[hidden, v.dim]), 1.0);
    let gate_up = bf16(&[1, n, 2 * hidden]);
    sum += time("swiglu (fused)", || relayvsr::kernels::swiglu(&gate_up).unwrap());
    let attention = LocalAttention::new(Precision::Int8).unwrap();
    let bf16_attention = LocalAttention::new(Precision::Bf16).unwrap();
    let q = bf16(&[1, v.heads, n, 64]);
    let keys = bf16(&[1, v.kv_heads, 4 * n, 64]);
    let windows = [[48, 48], [48, 48], [24, 24], [24, 24]];
    sum += time("local attention kernel, int8 scores (4 planes)", || attention.attend(&q, &keys, &keys, grid, &windows).unwrap());
    time("local attention kernel, bf16 scores", || bf16_attention.attend(&q, &keys, &keys, grid, &windows).unwrap());
    let rope = PlaneRope::new(0, grid.0, grid.1, config.rope_theta, Dtype::Bfloat16).unwrap();
    let rope2 = PlaneRope::concat(&[&rope, &rope]).unwrap();
    let video = bf16(&[1, v.kv_heads, 2 * n, 64]);
    sum += time("rope on query", || rope.apply(&q).unwrap());
    sum += time("rope on 2 video frames of keys", || rope2.apply(&video).unwrap());
    sum += time("concatenate keys and values (x2)", || {
        let k = ops::concatenate(&[&video, &video], 2).unwrap();
        ops::concatenate(&[&k, &k], 2).unwrap()
    }) * 2.0;
    let norm = mlx_rs::fast::rms_norm(&x, None, 1e-6).unwrap();
    norm.eval().unwrap();
    sum += time("rms norm (x4 per block: two on dim, k and v)", || mlx_rs::fast::rms_norm(&x, None, 1e-6).unwrap()) * 4.0;
    sum += time("residual add (x2)", || x.add(&x).unwrap()) * 2.0;
    println!("{:<48} {sum:8.2} ms  (sum of pieces) vs {:.2} ms measured per block", "", blocks / v.depth as f64);
}
