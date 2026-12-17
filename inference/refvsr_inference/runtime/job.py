"""Resumable upscaling of long videos as fixed-length MP4 segments.

Segments live in ``<output>.parts/``. Each one is published atomically, so a
crash loses at most the segment in progress; rerunning the same job continues
from the first missing segment. A resumed stream starts one window early and
replays the preceding Wan keyframes, which refills the KV cache and gives the
seam frame the same Flash window as an uninterrupted run.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from ..media import IMAGE_SUFFIXES, VideoWriter, assemble, iter_frames, video_start_time
from .streaming import CollaborativeFrameStream, InputFrame


@dataclass(frozen=True)
class JobSpec:
    """Everything that must match for existing segments to be reused."""

    input: str
    start_frame: int
    max_frames: int | None
    fps: str
    window_size: int
    seed: int
    dtype: str
    segment_frames: int


class Job:
    def __init__(self, spec: JobSpec, output: Path):
        step = spec.window_size - 1
        if spec.segment_frames < step or spec.segment_frames % step:
            raise ValueError(f"segment_frames must be a positive multiple of {step}.")
        self.spec = spec
        self.output = Path(output)
        self.parts = self.output.with_name(self.output.name + ".parts")
        self.manifest_path = self.parts / "job.json"

    def _load(self):
        if not self.manifest_path.exists():
            return {"spec": asdict(self.spec), "segments": [], "finished": False}
        manifest = json.loads(self.manifest_path.read_text())
        if manifest["spec"] != asdict(self.spec):
            raise ValueError(
                f"{self.parts} belongs to a job with different settings; "
                "delete it or rerun with the original settings."
            )
        return manifest

    def _save(self, manifest):
        temporary = self.manifest_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(manifest, indent=2))
        temporary.replace(self.manifest_path)

    def segment_path(self, index):
        return self.parts / f"{index:06d}.mp4"

    def _frames(self, first, warmup_indices, fps):
        """Warmup packets and a generator of InputFrames from ``first`` on."""
        offset = warmup_indices[0] if warmup_indices else first
        limit = None if self.spec.max_frames is None else self.spec.max_frames - offset
        decoded = iter_frames(
            self.spec.input, start_frame=self.spec.start_frame + offset, max_frames=limit
        )
        wanted = set(warmup_indices)
        warmup = []
        index = offset
        for rgb in decoded:
            if index == first:
                break
            if index in wanted:
                warmup.append(InputFrame(index, rgb, source_time=index / float(fps)))
            index += 1
        else:
            raise ValueError(f"Input ended before frame {first}.")

        def packets():
            try:
                yield InputFrame(first, rgb, source_time=first / float(fps))
                for i, frame in enumerate(decoded, start=first + 1):
                    yield InputFrame(i, frame, source_time=i / float(fps))
            finally:
                decoded.close()

        return warmup, packets()

    @torch.no_grad()
    def run(self, stream: CollaborativeFrameStream, fps, *, warmup_keyframes, on_frame=None):
        self.parts.mkdir(parents=True, exist_ok=True)
        manifest = self._load()
        self._save(manifest)
        step = self.spec.window_size - 1
        length = self.spec.segment_frames

        if not manifest["finished"]:
            done = len(manifest["segments"])
            next_frame = done * length
            # Start one window early so the seam frame is decoded in its usual window.
            first = max(0, next_frame - step)
            warmup_indices = [
                first - step * k for k in range(warmup_keyframes, 0, -1) if first - step * k >= 0
            ]
            warmup, packets = self._frames(first, warmup_indices, fps)
            writer = None
            segment = done
            try:
                for result in stream.frames(packets, warmup=warmup):
                    if result.index < next_frame:
                        continue
                    if writer is None:
                        writer = VideoWriter(self.segment_path(segment), fps).__enter__()
                    rgb = result.rgb[0].add(1).mul_(127.5).clamp_(0, 255).to(torch.uint8)
                    writer.write(rgb.permute(1, 2, 0).contiguous().cpu())
                    if on_frame is not None:
                        on_frame(result.index)
                    if writer.frames == length:
                        writer.__exit__(None, None, None)
                        writer = None
                        manifest["segments"].append(length)
                        self._save(manifest)
                        segment += 1
                if writer is not None:
                    frames = writer.frames
                    writer.__exit__(None, None, None)
                    writer = None
                    manifest["segments"].append(frames)
            except BaseException as error:
                if writer is not None:
                    writer.__exit__(type(error), error, error.__traceback__)
                raise
            finally:
                packets.close()
            manifest["finished"] = True
            self._save(manifest)

        segments = [(self.segment_path(i), n) for i, n in enumerate(manifest["segments"])]
        source = Path(self.spec.input)
        is_video = source.is_file() and source.suffix.lower() not in IMAGE_SUFFIXES
        assemble(
            segments,
            self.output,
            fps=fps,
            audio_source=source if is_video else None,
            audio_start=video_start_time(source) + self.spec.start_frame / float(fps),
        )
        shutil.rmtree(self.parts)
        return sum(manifest["segments"])
