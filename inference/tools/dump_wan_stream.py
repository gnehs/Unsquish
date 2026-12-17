"""Record consecutive Wan keyframe steps and the streaming conditioning from a real run.

The Rust port replays the recorded noise through its own model and compares each step.

    uv run python tools/dump_wan_stream.py --input clips/demo_360p.mp4 \
        --out fixtures/wan_stream --keyframes 3
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import inference  # noqa: E402
from refvsr_inference.models.wan.sampling import WanVSRPipeline  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--keyframes", type=int, default=3)
    parser.add_argument("--device", default="mps")
    # Anything else, such as --wan-checkpoint and --flash-checkpoint, goes to inference.py.
    args, passthrough = parser.parse_known_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cpu = lambda t: t.detach().contiguous().cpu()  # noqa: E731
    prepare = WanVSRPipeline.prepare_streaming
    sample = WanVSRPipeline._sample_streaming_frame
    steps = []

    def prepare_and_record(self, *, model, **kwargs):
        prepare(self, model=model, **kwargs)
        cache = self._streaming_conditioning_cache
        tensors = {
            "temb": cpu(cache.temb),
            "timestep_proj": cpu(cache.timestep_proj),
            "encoder_hidden_states": cpu(cache.encoder_hidden_states),
        }
        for index in (0, len(cache.cross_attention_caches) - 1):
            key, value = cache.cross_attention_caches[index].key_value
            tensors[f"cross_key.{index}"] = cpu(key)
            tensors[f"cross_value.{index}"] = cpu(value)
        timesteps = self._set_timesteps(kwargs["device"])
        meta = {"timesteps": json.dumps(timesteps.tolist()), "sigmas": json.dumps(self._scheduler.sigmas.tolist())}
        save_file(tensors, args.out / "conditioning.safetensors", metadata=meta)

    def sample_and_record(self, *, model, frame_lq_videos, frame_latents, **kwargs):
        captured = {}
        handle = model.register_forward_hook(lambda m, a, out: captured.update(model_pred=cpu(out)))
        try:
            latent = sample(
                self, model=model, frame_lq_videos=frame_lq_videos, frame_latents=frame_latents, **kwargs
            )
        finally:
            handle.remove()
        step = len(steps)
        if step < args.keyframes:
            save_file(
                {
                    "lq_frame": cpu(frame_lq_videos),
                    "noise": cpu(frame_latents),
                    "model_pred": captured["model_pred"],
                    "latent": cpu(latent),
                },
                args.out / f"step{step}.safetensors",
            )
            print(f"saved keyframe step {step}")
        steps.append(step)
        return latent

    WanVSRPipeline.prepare_streaming = prepare_and_record
    WanVSRPipeline._sample_streaming_frame = sample_and_record
    frames = (args.keyframes - 1) * 15 + 1
    sys.argv = [
        "inference.py", "--input", str(args.input), "--output", str(args.out / "run.mp4"),
        "--device", args.device, "--max-frames", str(frames), "--overwrite",
        "--segment-frames", str(15 * ((frames + 14) // 15)),
        *passthrough,
    ]
    inference.main(inference.parse_args())


if __name__ == "__main__":
    main()
