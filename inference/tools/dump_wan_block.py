"""Record Wan transformer block inputs and outputs from a real streaming run.

The Rust port replays these through its own block and compares the outputs.

    uv run python tools/dump_wan_block.py --input clips/demo_360p.mp4 \
        --out fixtures/wan_block --keyframe 2 --blocks 0 15
"""

import argparse
import inspect
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import inference  # noqa: E402
import refvsr_inference.checkpoints as checkpoints  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--keyframe", type=int, default=2, help="0-based Wan keyframe to record")
    parser.add_argument("--blocks", type=int, nargs="+", default=[0])
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    load = checkpoints.load_checkpoints
    seen = {"keyframe": -1}

    def record(wan):
        def count(module, positional, kwargs):
            seen["keyframe"] += 1

        wan.register_forward_pre_hook(count, with_kwargs=True)
        for index in args.blocks:
            block = wan.blocks[index]
            captured = {}

            def before(module, positional, kwargs, captured=captured):
                if seen["keyframe"] != args.keyframe + 1:  # +1: conditioning precompute call
                    return
                bound = inspect.signature(module.forward).bind(*positional, **kwargs).arguments
                hidden, temb, rope = bound["hidden_states"], bound["temb"], bound["rotary_emb"]
                spec, cache = bound.get("block_mask"), bound["self_attn_cache"]
                cross = bound["cross_attn_cache"]
                valid = min(rope.frame_index, cache.window_size) * hidden.shape[1]
                captured.update(
                    hidden_in=hidden.clone(),
                    temb=temb.clone(),
                    query_cos=rope.query[0].clone(),
                    query_sin=rope.query[1].clone(),
                    key_cos=rope.key[0].clone(),
                    key_sin=rope.key[1].clone(),
                    cache_key=cache._storage[0][:, :valid].clone(),
                    cache_value=cache._storage[1][:, :valid].clone(),
                    cross_key=cross.key_value[0].clone(),
                    cross_value=cross.key_value[1].clone(),
                )
                captured["meta"] = {
                    "frame_index": rope.frame_index,
                    "cache_window": cache.window_size,
                    "spec": None if spec is None else vars(spec),
                }

            def after(module, positional, kwargs, output, captured=captured, index=index):
                if "hidden_in" not in captured:
                    return
                tensors = {k: v.contiguous().cpu() for k, v in captured.items() if k != "meta"}
                tensors["hidden_out"] = output.contiguous().cpu()
                meta = {k: json.dumps(v) for k, v in captured["meta"].items()}
                save_file(tensors, args.out / f"block{index:02d}.safetensors", metadata=meta)
                print(f"saved block {index}: frame_index={captured['meta']['frame_index']}")
                captured.clear()

            block.register_forward_pre_hook(before, with_kwargs=True)
            block.register_forward_hook(after, with_kwargs=True)

    def load_and_record(*a, **k):
        wan, flash = load(*a, **k)
        record(wan)
        return wan, flash

    inference.load_checkpoints = load_and_record
    window = 16
    frames = (args.keyframe) * (window - 1) + 1
    sys.argv = [
        "inference.py", "--input", str(args.input), "--output", str(args.out / "run.mp4"),
        "--device", args.device, "--max-frames", str(frames), "--overwrite",
        "--segment-frames", str(15 * ((frames + 14) // 15)),
    ]
    inference.main(inference.parse_args())


if __name__ == "__main__":
    main()
