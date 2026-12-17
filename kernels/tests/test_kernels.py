"""Fused kernels vs the dense CPU fp32 references of inference/tests.

Run from kernels/: uv run python -m pytest tests  (or uv run python tests/test_kernels.py)
With RELAYVSR_PORTABLE=1 they test the build without the neural accelerators (M1 to M4).
"""

import itertools
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "kernels"), str(ROOT / "inference"), str(ROOT / "inference" / "tests")]

from local_attention import flash_local_attention, wan_spatial_attention  # noqa: E402
from refvsr_inference.models.flash._local_attention import local_attention  # noqa: E402
from refvsr_inference.models.wan.spatial_attention import SpatialAttentionSpec  # noqa: E402
from test_spatial_attention import CASES as WAN_CASES  # noqa: E402
from test_spatial_attention import dense_reference  # noqa: E402

# Max abs error on O(1) outputs. fp32 is loose because the neural accelerator
# matmuls round fp32 operands to about 10 mantissa bits (see la_mma).
DTYPES = ((mx.float32, 5e-3), (mx.bfloat16, 2e-2))
# int8 Q/K scores (SageAttention style) on unit-variance inputs; P and V in bf16.
QK8_ATOL = 6e-2

WAN_EXTRA = [
    # frames, height, width, wh, ww, temporal, key_frames, q_offset, k_offset
    (1, 68, 120, 22, 40, 4, 4, 3, 0),  # 540p production grid
    (1, 7, 5, 22, 40, 4, 1, 0, 0),  # window larger than the image in both axes
    (2, 33, 47, 22, 40, 4, 5, 3, 1),  # key_frame_offset, 2-row tiles cut at the bottom
]

FLASH_CASES = [
    # windows, query_frames, condition_planes, temporal_window, plane mask, (H, W), heads
    (((48, 48), (48, 48), (24, 24), (24, 24)), 1, None, 1, False, (30, 70), (8, 2)),
    (((48, 48), (48, 48), (24, 24), (24, 24)), 1, None, 1, True, (30, 70), (8, 2)),
    (((48, 48), (48, 48), (24, 24), (24, 24)), 1, None, 1, True, (13, 9), (8, 2)),
    (((48, 48), (48, 48), (24, 24)), 1, None, 1, False, (37, 61), (8, 2)),  # first frame
    (((48, 48),), 1, None, 1, False, (30, 70), (8, 2)),  # condition_only
    (((8, 12), (8, 12), (4, 6), (4, 6), (4, 6)), 3, 2, 2, True, (30, 70), (8, 2)),
    (((8, 12), (8, 12), (4, 6), (4, 6), (4, 6)), 3, 2, 2, True, (13, 9), (8, 2)),
    (((10, 6), (24, 24)), 1, None, 1, False, (21, 19), (4, 4)),  # no GQA
    (((48, 48), (48, 48), (24, 24), (24, 24)), 1, None, 1, True, (135, 240), (8, 2)),
]


def _mx(t, dtype):
    return mx.array(t.numpy()).astype(dtype)


def _err(got, expected):
    return float(np.abs(np.array(got.astype(mx.float32)) - expected.numpy()).max())


def test_wan_matches_dense_mask():
    torch.manual_seed(0)
    for case in WAN_CASES + WAN_EXTRA:
        frames, h, w, wh, ww, tw, kf, qo, ko = case
        spec = SpatialAttentionSpec(frames, h, w, wh, ww, tw, kf, qo, ko)
        heads, dim = (2, 128) if h * w > 4000 else (3, 64)
        q = torch.randn(1, frames * h * w, heads, dim)
        k = torch.randn(1, kf * h * w, heads, dim)
        v = torch.randn(1, kf * h * w, heads, dim)
        expected = dense_reference(q, k, v, spec)
        for (dtype, atol), tile in itertools.product(DTYPES, ((2, 8), (4, 4), (1, 16))):
            got = wan_spatial_attention(
                _mx(q, dtype), _mx(k, dtype), _mx(v, dtype),
                height=h, width=w, window=(wh, ww), temporal_window=tw, frames=frames,
                key_frames=kf, query_frame_offset=qo, key_frame_offset=ko, tile=tile,
            )
            err = _err(got, expected)
            assert err < atol, (case, dtype, tile, err)
        got = wan_spatial_attention(
            _mx(q, mx.bfloat16), _mx(k, mx.bfloat16), _mx(v, mx.bfloat16),
            height=h, width=w, window=(wh, ww), temporal_window=tw, frames=frames,
            key_frames=kf, query_frame_offset=qo, key_frame_offset=ko, qk8=True,
        )
        err = _err(got, expected)
        assert err < QK8_ATOL, (case, "qk8", err)


def test_flash_matches_dense_mask():
    torch.manual_seed(0)
    for case in FLASH_CASES:
        windows, qf, cp, tw, plane_mask, (h, w), (hq, hkv) = case
        planes = len(windows)
        q = torch.randn(2, hq, qf * h * w, 64)
        k = torch.randn(2, hkv, planes * h * w, 64)
        v = torch.randn_like(k)
        kv_mask = None
        if plane_mask:
            kv_mask = torch.ones(2, planes, dtype=torch.bool)
            kv_mask[1, 1] = False
            if cp is None:
                kv_mask[0, :] = False  # a sample with no visible key outputs zeros
        kwargs = dict(
            height=h, width=w, windows=windows, query_frames=qf,
            condition_planes=cp, temporal_window=tw,
        )
        # The dense mask is too large at the production grid; the tiled path is
        # itself checked against it by inference/tests/test_local_attention.py.
        backend = "tiled" if h * w > 10_000 else "sdpa"
        expected = local_attention(q, k, v, backend=backend, kv_plane_mask=kv_mask, **kwargs)
        if kv_mask is not None and cp is None:
            expected[0] = 0  # SDPA yields NaN for fully masked rows; Triton yields 0.
        mx_mask = None if kv_mask is None else mx.array(kv_mask.numpy())
        for (dtype, atol), tile in itertools.product(DTYPES, ((4, 4), (2, 8))):
            got = flash_local_attention(
                _mx(q, dtype), _mx(k, dtype), _mx(v, dtype),
                kv_plane_mask=mx_mask, tile=tile, **kwargs,
            )
            err = _err(got, expected)
            assert err < atol, (case[:6], dtype, tile, err)
        got = flash_local_attention(
            _mx(q, mx.bfloat16), _mx(k, mx.bfloat16), _mx(v, mx.bfloat16),
            kv_plane_mask=mx_mask, qk8=True, **kwargs,
        )
        err = _err(got, expected)
        assert err < QK8_ATOL, (case[:6], "qk8", err)


if __name__ == "__main__":
    test_wan_matches_dense_mask()
    print("wan ok")
    test_flash_matches_dense_mask()
    print("flash ok")
