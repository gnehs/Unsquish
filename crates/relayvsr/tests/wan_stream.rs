//! Parity with consecutive PyTorch keyframe steps recorded by
//! `inference/tools/dump_wan_stream.py`: the Rust model replays the same LQ frames and
//! noise and must predict the same flow. Run with `cargo test -p relayvsr -- --ignored`.

use std::collections::HashMap;
use std::path::PathBuf;

use mlx_rs::{Array, Dtype};
use relayvsr::checkpoint::Checkpoint;
use relayvsr::int8::Precision;
use relayvsr::wan::model::{euler_step, WanModel};

fn inference_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../inference")
}

/// `scale` is "" for the 4x model and "_x2" for the native 2x one.
fn fixture_path(scale: &str, name: &str) -> PathBuf {
    inference_dir().join(format!("fixtures/wan_stream{scale}/{name}.safetensors"))
}

fn fixture(scale: &str, name: &str) -> (HashMap<String, Array>, HashMap<String, String>) {
    Array::load_safetensors_with_metadata(fixture_path(scale, name)).expect("fixture")
}

/// `[B, C, 1, H, W]` to `[B, H, W, C]`.
fn channels_last(x: &Array) -> Array {
    x.squeeze_axes(&[2]).unwrap().transpose_axes(&[0, 2, 3, 1]).unwrap()
}

/// (relative L2 error, cosine similarity), compared in float32.
fn compare(actual: &Array, expected: &Array) -> (f32, f32) {
    let a = actual.as_dtype(Dtype::Float32).unwrap();
    let e = expected.as_dtype(Dtype::Float32).unwrap();
    let dot = |x: &Array, y: &Array| x.multiply(y).unwrap().sum(None).unwrap().item_exact::<f32>();
    let rel = (dot(&a.subtract(&e).unwrap(), &a.subtract(&e).unwrap()) / dot(&e, &e)).sqrt();
    (rel, dot(&a, &e) / (dot(&a, &a) * dot(&e, &e)).sqrt())
}

#[test]
#[ignore = "needs inference/weights and inference/fixtures"]
fn keyframes_match_pytorch() {
    keyframes_match("", Precision::Bf16);
}

#[test]
#[ignore = "needs inference/weights and inference/fixtures"]
fn keyframes_match_pytorch_x2() {
    keyframes_match("_x2", Precision::Bf16);
}

#[test]
#[ignore = "needs inference/weights and inference/fixtures"]
fn int8_keyframes_match_pytorch() {
    keyframes_match("", Precision::Int8);
}

#[test]
#[ignore = "needs inference/weights and inference/fixtures"]
fn int8_keyframes_match_pytorch_x2() {
    keyframes_match("_x2", Precision::Int8);
}

fn keyframes_match(scale: &str, precision: Precision) {
    let mut ckpt = Checkpoint::open(inference_dir().join(format!("weights/wan{scale}.safetensors"))).unwrap();
    let model = WanModel::load_with(&mut ckpt, precision).unwrap();
    // int8 activations add about 3e-2 relative error to the flow; the video it decodes is
    // as close to PyTorch's as the bfloat16 path's (41.5 dB PSNR, both).
    let (max_rel, min_cos) = match precision {
        Precision::Bf16 => (2e-2, 0.9995),
        Precision::Int8 => (5e-2, 0.999),
    };
    let (conditioning, meta) = fixture(scale, "conditioning");
    let timesteps: Vec<f32> = serde_json::from_str(&meta["timesteps"]).unwrap();
    let sigmas: Vec<f32> = serde_json::from_str(&meta["sigmas"]).unwrap();
    let mut stream = model.stream(timesteps[0]).unwrap();

    let last = model.config().num_layers - 1;
    let c = stream.conditioning();
    let checks = [
        ("temb", &c.temb),
        ("timestep_proj", &c.timestep_proj),
        ("encoder_hidden_states", &c.text),
        ("cross_key.0", &stream.cross_kv(0).0),
        ("cross_value.0", &stream.cross_kv(0).1),
        (&*format!("cross_key.{last}"), &stream.cross_kv(last).0),
    ];
    for (name, actual) in checks {
        let (rel, _) = compare(actual, &conditioning[name]);
        println!("{name}: relative L2 {rel:.2e}");
        assert!(rel < 1e-2, "{name} relative error {rel}");
    }

    let steps = (0..).take_while(|step| fixture_path(scale, &format!("step{step}")).exists()).count();
    assert!(steps > 0, "no recorded keyframe steps");
    for step in 0..steps {
        let (t, _) = fixture(scale, &format!("step{step}"));
        let noise = channels_last(&t["noise"]);
        let lq_frame = channels_last(&t["lq_frame"]);
        lq_frame.eval().unwrap();
        let start = std::time::Instant::now();
        let flow = model.forward(&mut stream, &noise, &lq_frame).unwrap();
        flow.eval().unwrap();
        let elapsed = start.elapsed().as_secs_f32();
        let latent = euler_step(&noise, &flow, sigmas[0], sigmas[1]).unwrap();
        let (flow_rel, flow_cos) = compare(&flow, &channels_last(&t["model_pred"]));
        let (latent_rel, latent_cos) = compare(&latent, &channels_last(&t["latent"]));
        println!(
            "keyframe {step} ({elapsed:.2} s): flow relative L2 {flow_rel:.2e} (cos {flow_cos:.6}), latent relative L2 {latent_rel:.2e} (cos {latent_cos:.6})"
        );
        assert!(flow_rel < max_rel && flow_cos > min_cos, "keyframe {step} flow relative error {flow_rel}");
    }
}
