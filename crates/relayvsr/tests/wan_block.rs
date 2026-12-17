//! Parity with the PyTorch Wan block, from tensors recorded by
//! `inference/tools/dump_wan_block.py`. Run with `cargo test -p relayvsr -- --ignored`
//! after downloading the weights and recording the fixtures.

use std::collections::HashMap;
use std::path::PathBuf;

use mlx_rs::{Array, Dtype};
use mlx_rs::ops::indexing::IndexOp;
use relayvsr::checkpoint::Checkpoint;
use relayvsr::wan::block::{StreamingRope, WanBlock};
use relayvsr::wan::cache::SelfAttentionCache;
use relayvsr::wan::model::Precision;
use relayvsr::wan::rope::{streaming_positions, RopeTables};
use relayvsr::wan::window_attention::{SpatialSpec, WindowPlan};

fn inference_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../inference")
}

struct Fixture {
    tensors: HashMap<String, Array>,
    frame_index: usize,
    cache_window: usize,
    spec: Option<SpatialSpec>,
}

fn fixture(block: usize) -> Fixture {
    let path = inference_dir().join(format!("fixtures/wan_block/block{block:02}.safetensors"));
    let (tensors, meta) = Array::load_safetensors_with_metadata(&path).expect("fixture");
    let spec: serde_json::Value = serde_json::from_str(&meta["spec"]).unwrap();
    let field = |name: &str| spec[name].as_u64().unwrap() as usize;
    Fixture {
        frame_index: meta["frame_index"].parse().unwrap(),
        cache_window: meta["cache_window"].parse().unwrap(),
        spec: (!spec.is_null()).then(|| SpatialSpec {
            frames: field("frames"),
            height: field("height"),
            width: field("width"),
            window_height: field("window_height"),
            window_width: field("window_width"),
            temporal_window: field("temporal_window"),
            key_frames: field("key_frames"),
            query_frame_offset: field("query_frame_offset"),
            key_frame_offset: field("key_frame_offset"),
        }),
        tensors,
    }
}

/// (relative L2 error, max absolute error), compared in float32.
fn compare(actual: &Array, expected: &Array) -> (f32, f32) {
    let a = actual.as_dtype(Dtype::Float32).unwrap();
    let e = expected.as_dtype(Dtype::Float32).unwrap();
    let diff = a.subtract(&e).unwrap();
    let norm = |x: &Array| x.square().unwrap().sum(None).unwrap().sqrt().unwrap().item_exact::<f32>();
    (norm(&diff) / norm(&e), diff.abs().unwrap().max(None).unwrap().item_exact::<f32>())
}

#[test]
#[ignore = "needs inference/weights and inference/fixtures"]
fn rope_tables_match_pytorch() {
    let f = fixture(0);
    let spec = f.spec.unwrap();
    let (query, keys) = streaming_positions(f.frame_index, f.cache_window, 8);
    let tables = RopeTables::new(128, 1024);
    let (qc, qs) = tables.for_positions(spec.height, spec.width, &[query]).unwrap();
    let (kc, ks) = tables.for_positions(spec.height, spec.width, &keys).unwrap();
    for (name, actual) in [("query_cos", qc), ("query_sin", qs), ("key_cos", kc), ("key_sin", ks)] {
        let (_, max_abs) = compare(&actual, &f.tensors[name]);
        println!("{name}: max abs {max_abs:.2e}");
        assert!(max_abs < 1e-5, "{name} differs by {max_abs}");
    }
}

#[test]
#[ignore = "needs inference/weights and inference/fixtures"]
fn block_matches_pytorch() {
    let mut ckpt = Checkpoint::open(inference_dir().join("weights/wan.safetensors")).unwrap();
    let config = ckpt.wan_config().unwrap();
    for index in [0, 15] {
        let f = fixture(index);
        let t = |name: &str| f.tensors[name].clone();
        let block = WanBlock::load(&mut ckpt, &format!("blocks.{index}"), &config, Precision::Bf16).unwrap();
        let tokens = t("hidden_in").shape()[1];
        let slots = (0..f.frame_index.min(f.cache_window) as i32)
            .map(|s| {
                let range = s * tokens..(s + 1) * tokens;
                (t("cache_key").index((.., range.clone())), t("cache_value").index((.., range)))
            })
            .collect();
        let mut cache = SelfAttentionCache::from_slots(f.cache_window, slots, f.frame_index).unwrap();
        let rope = StreamingRope {
            query: (t("query_cos"), t("query_sin")),
            key: (t("key_cos"), t("key_sin")),
        };
        let plan = f.spec.map(|s| WindowPlan::new(s).unwrap());
        let out = block
            .forward(
                &t("hidden_in"),
                &t("temb"),
                &rope,
                plan.as_ref(),
                &mut cache,
                &(t("cross_key"), t("cross_value")),
            )
            .unwrap();
        let (rel, max_abs) = compare(&out, &t("hidden_out"));
        let (change, _) = compare(&t("hidden_in"), &t("hidden_out"));
        println!("block {index}: relative L2 {rel:.2e} (block changes its input by {change:.2e}), max abs {max_abs:.3}");
        assert_eq!(out.dtype(), Dtype::Bfloat16);
        assert!(rel < 1e-2, "block {index} relative error {rel}");
    }
}
