"""Thin MLX launchers for the fused windowed attention Metal kernels in metal/.

The Metal sources are the contract shared with the Rust side: the header goes in
`header`, the body in `source`, and every shape-dependent value is a template
parameter, exactly as passed below.
"""

import os
from functools import cache
from pathlib import Path

import mlx.core as mx

METAL = Path(__file__).parent / "metal"
# RELAYVSR_PORTABLE=1 builds the kernels without the neural accelerators (LA_PORTABLE), as the
# Rust side does on M1 to M4, so they can be tested on an M5 too.
PORTABLE = os.environ.get("RELAYVSR_PORTABLE") == "1"


@cache
def _kernel(name, input_names):
    header = (METAL / "local_attention.h").read_text()
    return mx.fast.metal_kernel(
        name=f"{name}_portable" if PORTABLE else name,
        input_names=list(input_names),
        output_names=["out"],
        header=f"#define LA_PORTABLE\n{header}" if PORTABLE else header,
        source=(METAL / f"{name}.metal").read_text(),
    )


def _cdiv(a, b):
    return -(-a // b)


def _int8_rows(x):
    """Symmetric int8 per row of the last axis, and the float32 scales."""
    x = x.astype(mx.float32)
    scale = mx.maximum(mx.abs(x).max(axis=-1) / 127.0, 1e-12)
    return mx.clip(mx.round(x / scale[..., None]), -127, 127).astype(mx.int8), scale


def _qk_inputs(query, key, key_token_axis, qk8):
    """Kernel inputs q, k, q_scale, k_scale. With qk8, Q is quantized per token and K,
    centred over its tokens per head (a constant shift of each query's scores), with one
    scale per head."""
    if not qk8:
        unused = mx.zeros((16,), dtype=mx.float32)  # MLX passes tiny inputs as constant
        return query, key, unused, unused
    key = key.astype(mx.float32)
    q, q_scale = _int8_rows(query)
    centred = key - key.mean(axis=key_token_axis, keepdims=True)
    k_scale = mx.maximum(mx.abs(centred).max(axis=(key_token_axis, -1), keepdims=True) / 127.0, 1e-12)
    k = mx.clip(mx.round(centred / k_scale), -127, 127).astype(mx.int8)
    return q, k, q_scale, k_scale.reshape(key.shape[0], -1)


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
    qk8=False,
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
    q, k, q_scale, k_scale = _qk_inputs(query, key, 1, qk8)
    return _kernel("wan_spatial_attention", ("q", "k", "v", "q_scale", "k_scale"))(
        inputs=[q, k, value, q_scale, k_scale],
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
            ("QK8", qk8),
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
    qk8=False,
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
    q, k, q_scale, k_scale = _qk_inputs(query, key, 2, qk8)
    return _kernel("flash_local_attention", ("q", "k", "v", "windows", "plane_mask", "q_scale", "k_scale"))(
        inputs=[q, k, value, mx.array(windows, dtype=mx.int32), kv_plane_mask, q_scale, k_scale],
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
            ("QK8", qk8),
        ],
        grid=(_cdiv(width, tqw) * 32 * groups, _cdiv(height, tqh) * query_frames, b * hkv),
        threadgroup=(32 * groups, 1, 1),
        output_shapes=[query.shape],
        output_dtypes=[query.dtype],
    )[0]
