"""Benchmark the fused kernels against tiled SDPA (torch MPS and MLX) at 540p shapes.

uv run python bench.py [--rounds 7] [--only wan|flash] [--sweep]

Each round times every side once, in a rotating order, so drift and other GPU
users hit all sides alike. One sample is the mean of --inner back-to-back calls
ended by a device sync.
"""

import argparse
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "kernels"), str(ROOT / "inference")]

from local_attention import flash_local_attention, wan_spatial_attention  # noqa: E402
from refvsr_inference.models.flash._local_attention import _tiled_local_attention  # noqa: E402
from refvsr_inference.models.wan.spatial_attention import (  # noqa: E402
    SpatialAttentionSpec,
    _tiled_sdpa_spatial_attention,
)

WAN = dict(height=68, width=120, window=(22, 40), temporal_window=4, key_frames=4, heads=24, dim=128)
FLASH = dict(
    height=135, width=240, windows=((48, 48), (48, 48), (24, 24), (24, 24)), hq=8, hkv=2, dim=64
)


def _sync_torch(x):
    torch.mps.synchronize()
    return x


def _sync_mx(x):
    mx.eval(x)
    mx.synchronize()
    return x


def _starts(size, window):
    return np.clip(np.arange(size) - window // 2, 0, size - window)


def mlx_tiled_wan(q, k, v, *, height, width, window, temporal_window, key_frames, th=16, tw=32):
    """Port of _tiled_sdpa_spatial_attention for one query frame at the last key frame."""
    b, _, heads, dim = q.shape
    wh, ww = window
    q = q.reshape(b, height, width, heads, dim)
    k = k.reshape(b, key_frames, height, width, heads, dim)
    v = v.reshape(b, key_frames, height, width, heads, dim)
    first = max(0, key_frames - temporal_window)
    tops, lefts = _starts(height, wh), _starts(width, ww)
    rows, cols = min(height, wh + th - 1), min(width, ww + tw - 1)
    out_rows = []
    for y0 in range(0, height, th):
        y1 = min(y0 + th, height)
        ry = min(int(tops[y0]), height - rows)
        ky = mx.arange(ry, ry + rows)
        top = mx.array(tops[y0:y1])[:, None]
        row_ok = (top <= ky) & (ky < top + wh)
        out_cols = []
        for x0 in range(0, width, tw):
            x1 = min(x0 + tw, width)
            rx = min(int(lefts[x0]), width - cols)
            kx = mx.arange(rx, rx + cols)
            left = mx.array(lefts[x0:x1])[:, None]
            col_ok = (left <= kx) & (kx < left + ww)
            mask = (row_ok[:, None, :, None] & col_ok[None, :, None, :]).reshape(
                (y1 - y0) * (x1 - x0), rows * cols
            )
            mask = mx.tile(mask, (1, key_frames - first))
            qt = q[:, y0:y1, x0:x1].reshape(b, -1, heads, dim).transpose(0, 2, 1, 3)
            kt = k[:, first:, ry : ry + rows, rx : rx + cols].reshape(b, -1, heads, dim)
            vt = v[:, first:, ry : ry + rows, rx : rx + cols].reshape(b, -1, heads, dim)
            o = mx.fast.scaled_dot_product_attention(
                qt, kt.transpose(0, 2, 1, 3), vt.transpose(0, 2, 1, 3), scale=dim**-0.5, mask=mask
            )
            out_cols.append(o.transpose(0, 2, 1, 3).reshape(b, y1 - y0, x1 - x0, heads, dim))
        out_rows.append(mx.concatenate(out_cols, axis=2))
    return mx.concatenate(out_rows, axis=1).reshape(b, -1, heads, dim)


def mlx_tiled_flash(q, k, v, *, height, width, windows, th=16, tw=32):
    """Port of _tiled_local_attention for one query frame, no plane mask."""
    b, hq, _, dim = q.shape
    hkv, planes = k.shape[1], len(windows)
    q = q.reshape(b, hq, height, width, dim)
    k = k.reshape(b, hkv, planes, height, width, dim)
    v = v.reshape(b, hkv, planes, height, width, dim)
    out_rows = []
    for y0 in range(0, height, th):
        y1 = min(y0 + th, height)
        out_cols = []
        for x0 in range(0, width, tw):
            x1 = min(x0 + tw, width)
            keys, values, masks = [], [], []
            for plane, (wh, ww) in enumerate(windows):
                ky0, ky1 = max(0, y0 - wh // 2), min(height, y1 - 1 + wh // 2)
                kx0, kx1 = max(0, x0 - ww // 2), min(width, x1 - 1 + ww // 2)
                keys.append(k[:, :, plane, ky0:ky1, kx0:kx1].reshape(b, hkv, -1, dim))
                values.append(v[:, :, plane, ky0:ky1, kx0:kx1].reshape(b, hkv, -1, dim))
                dy = mx.arange(ky0, ky1) - mx.arange(y0, y1)[:, None]
                dx = mx.arange(kx0, kx1) - mx.arange(x0, x1)[:, None]
                rows = (dy >= -(wh // 2)) & (dy < wh // 2)
                cols = (dx >= -(ww // 2)) & (dx < ww // 2)
                masks.append(
                    (rows[:, None, :, None] & cols[None, :, None, :]).reshape((y1 - y0) * (x1 - x0), -1)
                )
            tile = q[:, :, y0:y1, x0:x1].reshape(b, hq, -1, dim)
            o = mx.fast.scaled_dot_product_attention(
                tile,
                mx.concatenate(keys, axis=2),
                mx.concatenate(values, axis=2),
                scale=dim**-0.5,
                mask=mx.concatenate(masks, axis=-1),
            )
            out_cols.append(o.reshape(b, hq, y1 - y0, x1 - x0, dim))
        out_rows.append(mx.concatenate(out_cols, axis=3))
    return mx.concatenate(out_rows, axis=2).reshape(b, hq, -1, dim)


def _cdiv(a, b):
    return -(-a // b)


def wan_issued_keys(tile, *, height, width, window, temporal_window, key_frames, **_):
    """Keys the fused kernel scores for all queries, counting padding to 32-key blocks."""
    (tqh, tqw), (wh, ww) = tile, window
    total = 0
    for y0 in range(0, height, tqh):
        rows = min(max(min(y0 + tqh, height) - 1 - wh // 2, 0), height - wh) - min(max(y0 - wh // 2, 0), height - wh) + wh
        for x0 in range(0, width, tqw):
            cols = min(max(min(x0 + tqw, width) - 1 - ww // 2, 0), width - ww) - min(max(x0 - ww // 2, 0), width - ww) + ww
            total += 16 * _cdiv(rows * cols, 32) * 32
    return total * min(temporal_window, key_frames)


def flash_issued_keys(tile, *, height, width, windows, **_):
    tqh, tqw = tile
    total = 0
    for y0 in range(0, height, tqh):
        for x0 in range(0, width, tqw):
            for wh, ww in windows:
                rows = min(height, min(y0 + tqh, height) - 1 + wh // 2) - max(0, y0 - wh // 2)
                cols = min(width, min(x0 + tqw, width) - 1 + ww // 2) - max(0, x0 - ww // 2)
                total += 16 * _cdiv(rows * cols, 32) * 32
    return total


def wan_sides(tiles):
    c = WAN
    h, w, heads, dim, kf = c["height"], c["width"], c["heads"], c["dim"], c["key_frames"]
    rng = np.random.default_rng(0)
    data = [rng.standard_normal(s, dtype=np.float32) for s in
            ((1, h * w, heads, dim), (1, kf * h * w, heads, dim), (1, kf * h * w, heads, dim))]
    t = [torch.from_numpy(x).to("mps", torch.bfloat16) for x in data]
    m = [mx.array(x).astype(mx.bfloat16) for x in data]
    spec = SpatialAttentionSpec(1, h, w, *c["window"], c["temporal_window"], kf, kf - 1, 0)
    kw = dict(height=h, width=w, window=c["window"], temporal_window=c["temporal_window"], key_frames=kf)
    reference = _tiled_sdpa_spatial_attention(*(x.float() for x in t), spec)
    sides = {
        "torch tiled (MPS)": (lambda: _tiled_sdpa_spatial_attention(*t, spec), _sync_torch),
        "mlx tiled": (lambda: mlx_tiled_wan(*m, **kw), _sync_mx),
    }
    issued = {}
    for tile, sg in tiles:
        issued[f"fused {tile[0]}x{tile[1]} sg{sg[0]}x{sg[1]}"] = 4 * heads * dim * wan_issued_keys(tile, **WAN)
        sides[f"fused {tile[0]}x{tile[1]} sg{sg[0]}x{sg[1]}"] = (
            lambda tile=tile, sg=sg: wan_spatial_attention(
                *m, **kw, frames=1, query_frame_offset=kf - 1, tile=tile, simdgroups=sg
            ),
            _sync_mx,
        )
    # 4 frames x 22x40 visible keys per query, QK^T and PV.
    useful_flops = 4 * h * w * heads * dim * kf * 22 * 40
    return sides, reference, useful_flops, issued


def flash_sides(tiles):
    c = FLASH
    h, w, hq, hkv, dim, windows = c["height"], c["width"], c["hq"], c["hkv"], c["dim"], c["windows"]
    planes = len(windows)
    rng = np.random.default_rng(0)
    data = [rng.standard_normal(s, dtype=np.float32) for s in
            ((1, hq, h * w, dim), (1, hkv, planes * h * w, dim), (1, hkv, planes * h * w, dim))]
    t = [torch.from_numpy(x).to("mps", torch.bfloat16) for x in data]
    m = [mx.array(x).astype(mx.bfloat16) for x in data]
    kw = dict(height=h, width=w, windows=windows)
    tkw = dict(kw, query_frames=1, condition_planes=None, temporal_window=1, kv_plane_mask=None)
    reference = _tiled_local_attention(*(x.float() for x in t), **tkw)
    sides = {
        "torch tiled (MPS)": (lambda: _tiled_local_attention(*t, **tkw), _sync_torch),
        "mlx tiled": (lambda: mlx_tiled_flash(*m, **kw), _sync_mx),
    }
    issued = {}
    for tile, _ in tiles:
        issued[f"fused {tile[0]}x{tile[1]}"] = 4 * hq * dim * flash_issued_keys(tile, **FLASH)
        sides[f"fused {tile[0]}x{tile[1]}"] = (
            lambda tile=tile: flash_local_attention(*m, **kw, tile=tile),
            _sync_mx,
        )
    rows =[np.minimum(np.arange(h) + wh // 2, h) - np.maximum(np.arange(h) - wh // 2, 0) for wh, _ in windows]
    cols = [np.minimum(np.arange(w) + ww // 2, w) - np.maximum(np.arange(w) - ww // 2, 0) for _, ww in windows]
    keys = sum(int(r.sum()) * int(c_.sum()) for r, c_ in zip(rows, cols))
    useful_flops = 4 * hq * dim * keys
    return sides, reference, useful_flops, issued


def _to_np(x):
    if isinstance(x, torch.Tensor):
        return x.float().cpu().numpy()
    return np.array(x.astype(mx.float32))


def run(name, sides, reference, useful_flops, issued, rounds, inner):
    print(f"\n== {name}")
    reference = _to_np(reference)
    scale = np.abs(reference).max()
    print(f"  bf16 output vs torch tiled fp32 on the same inputs (max |ref| {scale:.4f}):")
    for label, (fn, sync) in sides.items():
        out = _to_np(sync(fn()))
        rel = np.linalg.norm(out - reference) / np.linalg.norm(reference)
        print(f"  check {label:28s} rel L2 {rel:.2e}  max|diff| {np.abs(out - reference).max():.2e}  "
              f"finite {np.isfinite(out).all()}")
    for fn, sync in sides.values():
        for _ in range(2):
            sync(fn())
    samples = {label: [] for label in sides}
    labels = list(sides)
    for r in range(rounds):
        order = labels[r % len(labels):] + labels[: r % len(labels)]
        for label in order:
            fn, sync = sides[label]
            start = time.perf_counter()
            for _ in range(inner):
                out = fn()
                if sync is _sync_mx:
                    mx.async_eval(out)  # MLX is lazy: an unevaluated call does no work.
            sync(out)
            samples[label].append((time.perf_counter() - start) / inner * 1e3)
    base = statistics.median(samples["torch tiled (MPS)"])
    print(f"  {'side':28s} {'median ms':>10s} {'range ms':>17s} {'vs torch':>9s} "
          f"{'useful TFLOPS':>14s} {'issued TFLOPS':>14s}")
    for label, s in samples.items():
        med = statistics.median(s)
        issued_tflops = f"{issued[label] / med / 1e9:14.2f}" if label in issued else ""
        print(f"  {label:28s} {med:10.2f} {min(s):8.2f}-{max(s):<8.2f} {base / med:8.2f}x "
              f"{useful_flops / med / 1e9:14.2f} {issued_tflops}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--inner", type=int, default=3)
    parser.add_argument("--only", choices=("wan", "flash"))
    parser.add_argument("--sweep", action="store_true", help="also time other tile shapes")
    args = parser.parse_args()
    wan_tiles = [((2, 8), (2, 2))]
    flash_tiles = [((4, 4), None)]
    if args.sweep:
        wan_tiles += [((4, 4), (4, 1)), ((2, 8), (4, 1)), ((1, 16), (4, 1)), ((4, 4), (2, 2)), ((4, 4), (1, 4))]
        flash_tiles += [((2, 8), None), ((1, 16), None)]
    if args.only != "flash":
        run("Wan spatial attention, 68x120 grid, 1 query frame, 4 key frames, 24 heads, d128",
            *wan_sides(wan_tiles), args.rounds, args.inner)
    if args.only != "wan":
        run("Flash local attention, 135x240 grid, planes 48,48,24,24, 8/2 heads, d64",
            *flash_sides(flash_tiles), args.rounds, args.inner)


if __name__ == "__main__":
    main()
