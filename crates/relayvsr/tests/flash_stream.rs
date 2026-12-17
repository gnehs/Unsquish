//! Parity with the first PyTorch Flash window recorded by
//! `inference/tools/dump_flash_stream.py`: the Rust decoder primes both endpoints from the
//! recorded Wan latents and decodes the recorded LR frames.
//! Run with `cargo test -p relayvsr -- --ignored`.

use std::collections::HashMap;
use std::path::PathBuf;

use mlx_rs::{Array, Dtype};
use relayvsr::checkpoint::Checkpoint;
use relayvsr::flash::model::FlashModel;
use relayvsr::int8::Precision;

fn inference_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../inference")
}

/// `scale` is "" for the 4x model and "_x2" for the native 2x one.
fn fixture_path(scale: &str, name: &str) -> PathBuf {
    inference_dir().join(format!("fixtures/flash_stream{scale}/{name}.safetensors"))
}

fn fixture(scale: &str, name: &str) -> HashMap<String, Array> {
    Array::load_safetensors_with_metadata(fixture_path(scale, name)).expect("fixture").0
}

/// `[B, C, H, W]` to `[B, H, W, C]`.
fn channels_last(x: &Array) -> Array {
    x.transpose_axes(&[0, 2, 3, 1]).unwrap()
}

/// (relative L2 error, max absolute error), compared in float32.
fn compare(actual: &Array, expected: &Array) -> (f32, f32) {
    let a = actual.as_dtype(Dtype::Float32).unwrap();
    let e = expected.as_dtype(Dtype::Float32).unwrap();
    let diff = a.subtract(&e).unwrap();
    let norm = |x: &Array| x.square().unwrap().sum(None).unwrap().sqrt().unwrap().item_exact::<f32>();
    (norm(&diff) / norm(&e), diff.abs().unwrap().max(None).unwrap().item_exact::<f32>())
}

/// PSNR in dB of images in [-1, 1].
fn psnr(actual: &Array, expected: &Array) -> f32 {
    let a = actual.as_dtype(Dtype::Float32).unwrap();
    let e = expected.as_dtype(Dtype::Float32).unwrap();
    let (a, e) = (mlx_rs::ops::clip(&a, (-1.0, 1.0)).unwrap(), mlx_rs::ops::clip(&e, (-1.0, 1.0)).unwrap());
    let mse = a.subtract(&e).unwrap().square().unwrap().mean(None).unwrap().item_exact::<f32>();
    10.0 * (4.0f32 / mse).log10()
}

#[test]
#[ignore = "needs inference/weights and inference/fixtures"]
fn window_matches_pytorch() {
    window_matches("", Precision::Bf16);
}

#[test]
#[ignore = "needs inference/weights and inference/fixtures"]
fn window_matches_pytorch_x2() {
    window_matches("_x2", Precision::Bf16);
}

#[test]
#[ignore = "needs inference/weights and inference/fixtures"]
fn int8_window_matches_pytorch() {
    window_matches("", Precision::Int8);
}

#[test]
#[ignore = "needs inference/weights and inference/fixtures"]
fn int8_window_matches_pytorch_x2() {
    window_matches("_x2", Precision::Int8);
}

fn window_matches(scale: &str, precision: Precision) {
    let mut ckpt = Checkpoint::open(inference_dir().join(format!("weights/flash{scale}.safetensors"))).unwrap();
    let model = FlashModel::load_with(&mut ckpt, Dtype::Bfloat16, precision).unwrap();
    assert!(ckpt.remaining().is_empty(), "unused tensors: {:?}", ckpt.remaining());

    let endpoints: Vec<_> = (0..2)
        .map(|index| {
            let f = fixture(scale, &format!("endpoint{index}"));
            let prepared = model.prepare_condition(&channels_last(&f["latent"])).unwrap();
            let last = prepared.caches.len() - 1;
            for block in [0, last] {
                let (key, value) = &prepared.caches[block];
                for (name, actual) in [("key", key), ("value", value)] {
                    let (rel, _) = compare(actual, &f[&format!("{name}.{block}")]);
                    println!("endpoint {index} block {block} {name}: relative L2 {rel:.2e}");
                    assert!(rel < 2e-2, "endpoint {index} block {block} {name}: {rel}");
                }
            }
            prepared
        })
        .collect();

    let mut stream = model.begin_stream(&endpoints[0], &endpoints[1]).unwrap();
    let steps = (0..).take_while(|step| fixture_path(scale, &format!("step{step}")).exists()).count();
    assert!(steps > 0, "no recorded decode steps");
    for step in 0..steps {
        let f = fixture(scale, &format!("step{step}"));
        let lr_frame = channels_last(&f["lr_frame"]);
        lr_frame.eval().unwrap();
        let start = std::time::Instant::now();
        let prediction = model.decode(&mut stream, &lr_frame).unwrap();
        prediction.eval().unwrap();
        let elapsed = start.elapsed().as_secs_f32();
        let expected = channels_last(&f["prediction"]);
        let (rel, max_abs) = compare(&prediction, &expected);
        let db = psnr(&prediction, &expected);
        println!("frame {step} ({elapsed:.2} s): relative L2 {rel:.2e}, max abs {max_abs:.3}, PSNR {db:.1} dB");
        assert!(db > 40.0, "frame {step} PSNR {db}");
    }
}
