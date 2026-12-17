"""Incremental RGB input and atomic MP4 output, with rational frame rates."""

from __future__ import annotations

import os
import tempfile
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def _publish(temporary: Path, path: Path):
    """Move a finished temporary file into place with normal (umask) permissions."""
    umask = os.umask(0)
    os.umask(umask)
    temporary.chmod(0o666 & ~umask)
    temporary.replace(path)


def _video_stream(container):
    if not container.streams.video:
        raise ValueError("Input has no video stream.")
    return container.streams.video[0]


def input_fps(path, override=None):
    if override is not None:
        fps = Fraction(str(override))
    else:
        path = Path(path)
        if path.is_dir() or path.suffix.lower() in IMAGE_SUFFIXES:
            raise ValueError("Image inputs require --fps, for example --fps 24.")
        with av.open(str(path)) as container:
            fps = _video_stream(container).average_rate
            if fps is None:
                raise ValueError("Video frame rate is unavailable; specify --fps.")
    if fps <= 0:
        raise ValueError("FPS must be positive.")
    return fps


def iter_frames(path, *, max_frames=None, start_frame=0):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if start_frame < 0 or (max_frames is not None and max_frames < 1):
        raise ValueError("Require start_frame >= 0 and max_frames >= 1.")

    def images():
        paths = (
            sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
            if path.is_dir()
            else [path]
        )
        for image_path in paths:
            with Image.open(image_path) as image:
                yield np.asarray(image.convert("RGB")).copy()

    def video():
        with av.open(str(path)) as container:
            stream = _video_stream(container)
            stream.codec_context.thread_count = 1
            for frame in container.decode(stream):
                yield frame.to_ndarray(format="rgb24")

    source = images() if path.is_dir() or path.suffix.lower() in IMAGE_SUFFIXES else video()
    count = 0
    try:
        for index, rgb in enumerate(source):
            if index < start_frame:
                continue
            yield torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).contiguous()
            count += 1
            if count == max_frames:
                break
    finally:
        source.close()
    if count == 0:
        raise ValueError("No frames were decoded from the requested input range.")


class VideoWriter:
    def __init__(self, path, fps):
        self.path, self.fps = Path(path), fps
        self.container = self.stream = None
        self.frames = 0

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = tempfile.NamedTemporaryFile(
            prefix=".refvsr-", suffix=".mp4", dir=self.path.parent, delete=False
        )
        self.temporary = Path(handle.name)
        handle.close()
        self.container = av.open(str(self.temporary), mode="w", format="mp4")
        return self

    def write(self, frame):
        rgb = frame.numpy() if isinstance(frame, torch.Tensor) else frame
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
            raise ValueError("Expected uint8 RGB [H,W,3].")
        h, w = rgb.shape[:2]
        if self.stream is None:
            self.stream = self.container.add_stream("libx264", rate=self.fps)
            self.stream.height, self.stream.width = h, w
            self.stream.pix_fmt = "yuv420p" if h % 2 == w % 2 == 0 else "yuv444p"
            self.stream.options = {"crf": "18", "preset": "fast"}
            self.stream.codec_context.thread_count = 1
        if (h, w) != (self.stream.height, self.stream.width):
            raise ValueError("Output dimensions changed.")
        for packet in self.stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
            self.container.mux(packet)
        self.frames += 1

    def __exit__(self, exc_type, exc, traceback):
        try:
            if exc_type is None:
                if self.stream is None:
                    raise ValueError("Cannot publish an empty video.")
                for packet in self.stream.encode():
                    self.container.mux(packet)
                self.container.close()
                self.container = None
                _publish(self.temporary, self.path)
        finally:
            if self.container is not None:
                self.container.close()
            self.temporary.unlink(missing_ok=True)


# Audio codecs MP4 can carry as-is; anything else is re-encoded to AAC.
_MP4_AUDIO = {"aac", "mp3", "alac", "ac3", "eac3", "opus", "flac"}


def _segment_packets(segments, fps, stream):
    """Video packets of consecutive segments on one timeline, as (seconds, packet)."""
    offset = Fraction(0)
    for segment, frames in segments:
        with av.open(str(segment)) as container:
            source = _video_stream(container)
            shift = round(offset / source.time_base)
            for packet in container.demux(source):
                if packet.dts is None:
                    continue
                packet.pts += shift
                packet.dts += shift
                packet.stream = stream
                yield float(packet.dts * source.time_base), packet
        offset += Fraction(frames) / fps


def _audio_packets(container, source, stream, start, end):
    """Audio packets in [start, end) seconds of the source, retimed to start at zero."""
    shift = round(Fraction(start) / source.time_base)
    encoder = None if source.codec_context.name in _MP4_AUDIO else stream
    for packet in container.demux(source):
        if packet.pts is None:
            continue
        seconds = float(packet.pts * source.time_base)
        if seconds < start:
            continue
        if seconds >= end:
            break
        if encoder is None:
            packet.pts -= shift
            if packet.dts is not None:
                packet.dts -= shift
            packet.stream = stream
            yield seconds - start, packet
            continue
        for frame in packet.decode():
            frame.pts -= shift
            for encoded in encoder.encode(frame):
                yield float(encoded.pts * encoded.time_base), encoded
    if encoder is not None:
        for encoded in encoder.encode():
            yield float(encoded.pts * encoded.time_base), encoded


def assemble(segments, output, *, fps, audio_source=None, audio_start=0.0):
    """Concatenate (path, frame_count) MP4 segments and copy the matching audio range.

    Writes atomically: the result appears at ``output`` only when complete.
    """
    import heapq

    output = Path(output)
    total = sum(frames for _, frames in segments)
    handle = tempfile.NamedTemporaryFile(
        prefix=".refvsr-", suffix=".mp4", dir=output.parent, delete=False
    )
    temporary = Path(handle.name)
    handle.close()
    audio_container = None
    try:
        with av.open(str(segments[0][0])) as first:
            template = _video_stream(first)
            out = av.open(str(temporary), mode="w", format="mp4")
            try:
                video = out.add_stream_from_template(template)
                streams = [_segment_packets(segments, fps, video)]
                if audio_source is not None:
                    audio_container = av.open(str(audio_source))
                    if audio_container.streams.audio:
                        source = audio_container.streams.audio[0]
                        if source.codec_context.name in _MP4_AUDIO:
                            audio = out.add_stream_from_template(source)
                        else:
                            audio = out.add_stream("aac", rate=source.codec_context.sample_rate)
                            audio.layout = source.codec_context.layout
                        end = audio_start + float(Fraction(total) / fps)
                        streams.append(
                            _audio_packets(audio_container, source, audio, audio_start, end)
                        )
                for _, packet in heapq.merge(*streams, key=lambda item: item[0]):
                    out.mux(packet)
            finally:
                out.close()
        _publish(temporary, output)
    finally:
        if audio_container is not None:
            audio_container.close()
        temporary.unlink(missing_ok=True)


def video_start_time(path):
    """Seconds at which the first video frame is presented (0 for image inputs)."""
    path = Path(path)
    if path.is_dir() or path.suffix.lower() in IMAGE_SUFFIXES:
        return 0.0
    with av.open(str(path)) as container:
        stream = _video_stream(container)
        if stream.start_time is None:
            return 0.0
        return float(stream.start_time * stream.time_base)
