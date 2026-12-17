"""Record the first Flash window of a real run: both endpoint latents, their condition
caches, and the first decode steps' LR inputs and outputs.

The Rust port primes its own conditions from the same latents, decodes the same LR
frames and compares.

    uv run python tools/dump_flash_stream.py --input clips/demo_360p.mp4 \
        --out fixtures/flash_stream --steps 3
"""

import argparse
import sys
from pathlib import Path

from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import inference  # noqa: E402
from refvsr_inference.models.flash.model import FlashVSRConditionNet  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--device", default="mps")
    # Anything else, such as --wan-checkpoint and --flash-checkpoint, goes to inference.py.
    args, passthrough = parser.parse_known_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cpu = lambda t: t.detach().contiguous().cpu()  # noqa: E731
    prepare = FlashVSRConditionNet.prepare_condition
    decode = FlashVSRConditionNet.decode_step
    endpoints = []
    steps = []

    def prepare_and_record(self, latent):
        prepared = prepare(self, latent)
        if len(endpoints) < 2:
            tensors = {"latent": cpu(latent)}
            for index in (0, len(prepared.caches) - 1):
                tensors[f"key.{index}"] = cpu(prepared.caches[index].key)
                tensors[f"value.{index}"] = cpu(prepared.caches[index].value)
            save_file(tensors, args.out / f"endpoint{len(endpoints)}.safetensors")
            endpoints.append(latent)
        return prepared

    def decode_and_record(self, lr_frame, state=None, **kwargs):
        captured = {}
        handle = self.lr_encoder.register_forward_hook(lambda m, a, out: captured.update(tokens=cpu(out)))
        try:
            prediction, next_state = decode(self, lr_frame, state, **kwargs)
        finally:
            handle.remove()
        if len(steps) < args.steps:
            tensors = {"lr_frame": cpu(lr_frame), "lr_tokens": captured["tokens"], "prediction": cpu(prediction)}
            metadata = {"total_frames": str(next_state.total_frames)}
            save_file(tensors, args.out / f"step{len(steps)}.safetensors", metadata=metadata)
            print(f"saved Flash step {len(steps)}")
        steps.append(None)
        return prediction, next_state

    FlashVSRConditionNet.prepare_condition = prepare_and_record
    FlashVSRConditionNet.decode_step = decode_and_record
    sys.argv = [
        "inference.py", "--input", str(args.input), "--output", str(args.out / "run.mp4"),
        "--device", args.device, "--max-frames", str(args.steps), "--overwrite",
        *passthrough,
    ]
    inference.main(inference.parse_args())


if __name__ == "__main__":
    main()
