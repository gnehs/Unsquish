# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = []
# ///
"""Run with `python inference.py` after installing the project environment."""

import argparse
import time
from pathlib import Path

import torch

from refvsr_inference.checkpoints import load_checkpoints
from refvsr_inference.media import input_fps
from refvsr_inference.models.wan.sampling import WanVSRPipeline
from refvsr_inference.runtime.job import Job, JobSpec
from refvsr_inference.runtime.streaming import CollaborativeFrameStream


def parse_args():
    parser = argparse.ArgumentParser(description="RelayVSR 4x video super-resolution")
    project_root = Path(__file__).resolve().parent
    parser.add_argument(
        "--input", type=Path, default=project_root / "assets" / "demo" / "input.mp4",
        help="Video or ordered frame directory (default: assets/demo/input.mp4)",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output MP4")
    weights = project_root / "weights"
    parser.add_argument(
        "--wan-checkpoint", type=Path, default=weights / "wan.safetensors",
        help="Wan checkpoint (default: weights/wan.safetensors)",
    )
    parser.add_argument(
        "--flash-checkpoint", type=Path, default=weights / "flash.safetensors",
        help="Flash checkpoint (default: weights/flash.safetensors, S step-60000 EMA)",
    )
    parser.add_argument("--window-size", type=int, default=16, help="Reference interval + 1")
    parser.add_argument("--fps", help="Override FPS; required for frame directories")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--segment-frames",
        type=int,
        default=480,
        help="Frames per resumable segment; a multiple of window-size - 1",
    )
    parser.add_argument(
        "--warmup-keyframes",
        type=int,
        help="Wan keyframes replayed before a resumed segment (default: the KV cache size)",
    )
    return parser.parse_args()


@torch.no_grad()
def main(args):
    if args.window_size < 2 or args.cpu_threads < 1:
        raise ValueError("Require window-size >= 2 and cpu-threads >= 1.")
    if args.output.suffix.lower() != ".mp4":
        raise ValueError("Output must end with .mp4.")
    if args.output.resolve() == args.input.resolve():
        raise ValueError("Input and output must differ.")
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {args.output}; use --overwrite to replace it.")
    for checkpoint in (args.wan_checkpoint, args.flash_checkpoint):
        if checkpoint.suffix != ".safetensors" or not checkpoint.is_file():
            raise FileNotFoundError(f"RelayVSR checkpoint not found: {checkpoint}")
    torch.set_num_threads(args.cpu_threads)
    fps = input_fps(args.input, args.fps)
    device = torch.device(args.device)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    load_started = time.perf_counter()
    wan, flash = load_checkpoints(
        args.wan_checkpoint, args.flash_checkpoint, device=device, dtype=dtype
    )
    sampler = WanVSRPipeline(
        scheduler_config={"num_train_timesteps": 1000, "shift": 5.0},
        sampling={
            "execution_mode": "streaming",
            "num_inference_steps": 1,
            "timesteps": [1000],
            "guidance_scale": 1.0,
            "seed": args.seed,
            "kv_cache_window_size": wan.temporal_context_frames,
        },
    )
    sampler.prepare_streaming(
        model=wan, prompt_embeds=wan.prompt_embeds, device=device, compute_dtype=dtype
    )
    stream = CollaborativeFrameStream(
        wan_model=wan,
        flash_model=flash,
        wan_pipeline=sampler,
        prompt_embeds=wan.prompt_embeds,
        device=device,
        compute_dtype=dtype,
        window_size=args.window_size,
        seed=args.seed,
    )
    print(f"Loaded checkpoints in {time.perf_counter() - load_started:.1f}s", flush=True)
    peak = 0

    def sample_memory():
        nonlocal peak
        if device.type == "mps":
            peak = max(peak, torch.mps.driver_allocated_memory())
        elif device.type == "cuda":
            peak = max(peak, torch.cuda.max_memory_allocated(device))

    job = Job(
        JobSpec(
            input=str(args.input.resolve()),
            start_frame=args.start_frame,
            max_frames=args.max_frames,
            fps=str(fps),
            window_size=args.window_size,
            seed=args.seed,
            dtype=args.dtype,
            segment_frames=args.segment_frames,
        ),
        args.output,
    )
    started = time.perf_counter()

    def on_frame(index):
        sample_memory()
        print(
            f"frame {index}: {time.perf_counter() - started:.1f}s elapsed, "
            f"peak {peak / 2**30:.1f} GiB",
            flush=True,
        )

    warmup = args.warmup_keyframes
    frames = job.run(
        stream,
        fps,
        warmup_keyframes=wan.temporal_context_frames if warmup is None else warmup,
        on_frame=on_frame,
    )
    print(
        f"Saved {frames} frames to {args.output} ({time.perf_counter() - started:.2f}s, "
        f"peak device memory {peak / 2**30:.1f} GiB)"
    )

if __name__ == "__main__":
    main(parse_args())
