//! Break one 540p Wan block (full four-frame cache) into its costs: the whole block, its
//! matrix multiplications, the window kernel, and the elementwise work around them.

use std::time::Instant;

use mlx_rs::{fast, ops, random, Array, Dtype};
use relayvsr::checkpoint::Checkpoint;
use relayvsr::wan::block::{StreamingRope, WanBlock};
use relayvsr::wan::cache::SelfAttentionCache;
use relayvsr::wan::model::Precision;
use relayvsr::wan::rope::{apply_rotary, streaming_positions, RopeTables};
use relayvsr::wan::window_attention::{SpatialSpec, WindowPlan};

const H: usize = 68;
const W: usize = 120;
const N: i32 = (H * W) as i32;
const DIM: i32 = 3072;
const FFN: i32 = 14336;
const FRAMES: usize = 4;

fn bf16(shape: &[i32]) -> Array {
    let x = random::normal::<f32>(shape, None, Some(0.02), None).unwrap().as_dtype(Dtype::Bfloat16).unwrap();
    x.eval().unwrap();
    x
}

/// Median milliseconds of `run` over 7 timed calls after 2 warmups.
fn time(name: &str, mut run: impl FnMut() -> Array) -> f64 {
    for _ in 0..2 {
        run().eval().unwrap();
    }
    let mut samples: Vec<f64> = (0..7)
        .map(|_| {
            let start = Instant::now();
            run().eval().unwrap();
            start.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    samples.sort_by(f64::total_cmp);
    let median = samples[3];
    println!("{name:<44} {median:8.2} ms   ({:.2} to {:.2})", samples[0], samples[6]);
    median
}

fn main() {
    let weights = concat!(env!("CARGO_MANIFEST_DIR"), "/../../inference/weights/wan.safetensors");
    let mut ckpt = Checkpoint::open(weights).unwrap();
    let config = ckpt.wan_config().unwrap();
    let block = WanBlock::load(&mut ckpt, "blocks.15", &config, Precision::Bf16).unwrap();
    let int8_block = WanBlock::load(&mut ckpt, "blocks.16", &config, Precision::Int8).unwrap();

    let hidden = bf16(&[1, N, DIM]);
    let temb = bf16(&[1, 1, 6, DIM]);
    let cross = (bf16(&[1, 512, 24, 128]), bf16(&[1, 512, 24, 128]));
    let frame = 10;
    let (qp, kp) = streaming_positions(frame, FRAMES, 8);
    let tables = RopeTables::new(128, 1024);
    let rope = StreamingRope { query: tables.for_positions(H, W, &[qp]).unwrap(), key: tables.for_positions(H, W, &kp).unwrap() };
    let plan = WindowPlan::new(SpatialSpec {
        frames: 1, height: H, width: W, window_height: 22, window_width: 40,
        temporal_window: FRAMES, key_frames: FRAMES, query_frame_offset: FRAMES - 1, key_frame_offset: 0,
    })
    .unwrap();
    let slots: Vec<_> = (0..FRAMES).map(|_| (bf16(&[1, N, 24, 128]), bf16(&[1, N, 24, 128]))).collect();

    let block_ms = time("whole block", || {
        let mut cache = SelfAttentionCache::from_slots(FRAMES, slots.clone(), frame).unwrap();
        block.forward(&hidden, &temb, &rope, Some(&plan), &mut cache, &cross).unwrap()
    });
    time("whole block, int8 projections", || {
        let mut cache = SelfAttentionCache::from_slots(FRAMES, slots.clone(), frame).unwrap();
        int8_block.forward(&hidden, &temb, &rope, Some(&plan), &mut cache, &cross).unwrap()
    });

    let square = bf16(&[DIM, DIM]);
    let up = bf16(&[DIM, FFN]);
    let down = bf16(&[FFN, DIM]);
    let x = bf16(&[N, DIM]);
    let x_ffn = bf16(&[N, FFN]);
    let flops = |m: f64, k: f64, n: f64| 2.0 * m * k * n;
    let mm = |name: &str, a: &Array, b: &Array, count: f64, f: f64| {
        let ms = time(name, || ops::matmul(a, b).unwrap()) * count;
        println!("{:<44} {:8.2} ms   x{count} = {:.2} ms, {:.1} TFLOPS", "", ms / count, ms, f / (ms / count) / 1e9);
        ms
    };
    let n = N as f64;
    let mut matmul_ms = 0.0;
    matmul_ms += mm("projection [8160,3072]x[3072,3072]", &x, &square, 6.0, flops(n, 3072.0, 3072.0));
    matmul_ms += mm("ffn in [8160,3072]x[3072,14336]", &x, &up, 1.0, flops(n, 3072.0, 14336.0));
    matmul_ms += mm("ffn out [8160,14336]x[14336,3072]", &x_ffn, &down, 1.0, flops(n, 14336.0, 3072.0));

    let q = bf16(&[1, N, 24, 128]);
    let keys = bf16(&[1, 4 * N, 24, 128]);
    let window_ms = time("window kernel", || plan.attend(&q, &keys, &keys).unwrap());
    let heads = |x: &Array| x.transpose_axes(&[0, 2, 1, 3]).unwrap();
    let cross_ms = time("cross attention SDPA (512 keys)", || {
        fast::scaled_dot_product_attention(heads(&q), heads(&cross.0), heads(&cross.1), 0.088, None, None).unwrap()
    });

    println!("-- elementwise pieces --");
    time("rope on 4-frame keys (f32 math)", || apply_rotary(&keys, &rope.key.0, &rope.key.1).unwrap());
    time("rope on query", || apply_rotary(&q, &rope.query.0, &rope.query.1).unwrap());
    time("cache concatenate K and V (4 frames)", || {
        let k: Vec<&Array> = slots.iter().map(|s| &s.0).collect();
        let v: Vec<&Array> = slots.iter().map(|s| &s.1).collect();
        ops::concatenate(&k, 1).unwrap().add(ops::concatenate(&v, 1).unwrap()).unwrap()
    });
    let (scale, shift) = (temb.index_axis(1), temb.index_axis(0));
    time("layer norm + modulate (fused)", || {
        relayvsr::kernels::layer_norm(&hidden, 1e-6, None, Some((&scale, &shift))).unwrap()
    });
    time("gated residual (fused)", || relayvsr::kernels::gated_residual(&hidden, &hidden, &scale).unwrap());
    time("gelu tanh on ffn hidden (f32)", || relayvsr::nn::gelu_tanh(&x_ffn).unwrap());
    time("rms norm on q", || fast::rms_norm(&x, None, 1e-6).unwrap());

    println!("-- once per keyframe --");
    let start = Instant::now();
    let (c, s) = tables.for_positions(H, W, &kp).unwrap();
    c.eval().unwrap();
    s.eval().unwrap();
    println!("{:<44} {:8.2} ms", "RoPE tables on the CPU (4 frames)", start.elapsed().as_secs_f64() * 1e3);
    let lq_proj = relayvsr::wan::lq_proj::LqProjection::load(&mut ckpt, &config).unwrap();
    let lq = bf16(&[1, 32 * H as i32, 32 * W as i32, 3]);
    time("LQ projection, 4x model (4K bilinear input)", || lq_proj.forward(&lq).unwrap());
    // The 2x model reads the frame itself, unshuffled by 8, when given its checkpoint.
    if let Some(path) = std::env::args().nth(1) {
        let mut x2 = Checkpoint::open(path).unwrap();
        let x2_config = x2.wan_config().unwrap();
        let lq_proj = relayvsr::wan::lq_proj::LqProjection::load(&mut x2, &x2_config).unwrap();
        let lq = bf16(&[1, 16 * H as i32, 16 * W as i32, 3]);
        time("LQ projection, 2x model (1080p input)", || lq_proj.forward(&lq).unwrap());
    }

    let accounted = matmul_ms + window_ms + cross_ms;
    println!("-- summary per block --");
    println!("whole block {block_ms:.1} ms; matmuls {matmul_ms:.1} + window {window_ms:.1} + cross {cross_ms:.1} = {accounted:.1} ms; rest {:.1} ms", block_ms - accounted);
    println!("per keyframe (x30): {:.2} s, of which rest {:.2} s", block_ms * 30.0 / 1e3, (block_ms - accounted) * 30.0 / 1e3);
}

trait IndexAxis {
    fn index_axis(&self, i: i32) -> Array;
}

impl IndexAxis for Array {
    fn index_axis(&self, i: i32) -> Array {
        use mlx_rs::ops::indexing::IndexOp;
        self.index((.., .., i)).as_dtype(Dtype::Float32).unwrap()
    }
}
