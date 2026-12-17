"""Thin MLX launchers for the fused windowed attention Metal kernels in metal/.

The Metal sources are the contract shared with the Rust side: the header goes in
`header`, the body in `source`, and every shape-dependent value is a template
parameter, exactly as passed below.
"""

from functools import cache
from pathlib import Path

import mlx.core as mx

METAL = Path(__file__).parent / "metal"


@cache
def _kernel(name, input_names):
    return mx.fast.metal_kernel(
        name=name,
        input_names=list(input_names),
        output_names=["out"],
        header=(METAL / "local_attention.h").read_text(),
        source=(METAL / f"{name}.metal").read_text(),
    )


def _cdiv(a, b):
    return -(-a // b)


def wan_spatial_attention(
    query,
    key,
    value,
    *,
    height,
    width,
    window,
    temporal_window,
    frames=1,
    key_frames=None,
    query_frame_offset=0,
    key_frame_offset=0,
    tile=(2, 8),
    simdgroups=(2, 2),
):
    """[B, frames*H*W, heads, D] -> same; SpatialAttentionSpec.mask_mod semantics."""
    key_frames = frames if key_frames is None else key_frames
    b, n, heads, dim = query.shape
    if n != frames * height * width or key.shape != (b, key_frames * height * width, heads, dim):
        raise ValueError("Q/K/V do not match the spatial grid and frame counts.")
    if key.shape != value.shape or dim % 32 or tile[0] * tile[1] != 16:
        raise ValueError("Unsupported shape: D must be a multiple of 32 and the tile hold 16 queries.")
    qk_offset = query_frame_offset - key_frame_offset
    if qk_offset < 0 or qk_offset + frames > key_frames:
        raise ValueError("Every query must have a corresponding key frame")
    sgx, sgy = simdgroups
    tqh, tqw = tile
    return _kernel("wan_spatial_attention", ("q", "k", "v"))(
        inputs=[query, key, value],
        template=[
            ("T", query.dtype),
            ("H", height),
            ("W", width),
            ("D", dim),
            ("HEADS", heads),
            ("FRAMES", frames),
            ("KEY_FRAMES", key_frames),
            ("QK_OFFSET", qk_offset),
            ("WH", min(window[0], height)),
            ("WW", min(window[1], width)),
            ("TWIN", temporal_window),
            ("TQH", tqh),
            ("TQW", tqw),
            ("SGX", sgx),
            ("SGY", sgy),
        ],
        grid=(
            _cdiv(width, tqw * sgx) * 32 * sgx * sgy,
            _cdiv(height, tqh * sgy) * frames,
            b * heads,
        ),
        threadgroup=(32 * sgx * sgy, 1, 1),
        output_shapes=[query.shape],
        output_dtypes=[query.dtype],
    )[0]


def flash_local_attention(
    query,
    key,
    value,
    *,
    height,
    width,
    windows,
    query_frames=1,
    condition_planes=None,
    temporal_window=1,
    kv_plane_mask=None,
    tile=(4, 4),
):
    """Q=[B,Hq,T*H*W,D], K/V=[B,Hkv,P*H*W,D]; local_attention_mask semantics, no relative RoPE."""
    b, hq, n, dim = query.shape
    hkv, planes = key.shape[1], len(windows)
    if n != query_frames * height * width or key.shape != (b, hkv, planes * height * width, dim):
        raise ValueError("Q/K/V do not match the spatial grid, planes, or GQA grouping.")
    if key.shape != value.shape or hq % hkv or dim % 32 or tile[0] * tile[1] != 16:
        raise ValueError("Unsupported shape: D must be a multiple of 32 and the tile hold 16 queries.")
    if condition_planes is None and query_frames != 1:
        raise ValueError("Multiple query frames require explicit condition_planes.")
    if kv_plane_mask is None:
        kv_plane_mask = mx.ones((b, planes), dtype=mx.bool_)
    tqh, tqw = tile
    groups = hq // hkv
    return _kernel("flash_local_attention", ("q", "k", "v", "windows", "plane_mask"))(
        inputs=[query, key, value, mx.array(windows, dtype=mx.int32), kv_plane_mask],
        template=[
            ("T", query.dtype),
            ("H", height),
            ("W", width),
            ("D", dim),
            ("HQ", hq),
            ("HKV", hkv),
            ("QF", query_frames),
            ("P", planes),
            ("CP", -1 if condition_planes is None else condition_planes),
            ("TWIN", temporal_window),
            ("TQH", tqh),
            ("TQW", tqw),
        ],
        grid=(_cdiv(width, tqw) * 32 * groups, _cdiv(height, tqh) * query_frames, b * hkv),
        threadgroup=(32 * groups, 1, 1),
        output_shapes=[query.shape],
        output_dtypes=[query.dtype],
    )[0]
