"""Exact boundary-preserving spatial attention for inference (Triton on CUDA, tiled SDPA elsewhere).

Q/K already carry spatial RoPE and their resolved temporal RoPE. Each program handles a 2-D query
tile and directly loads its rectangular KV neighborhood. No replicated
KV windows or quadratic mask are materialized. Training uses FlexAttention.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class SpatialAttentionSpec:
    frames: int
    height: int
    width: int
    window_height: int
    window_width: int
    temporal_window: int
    key_frames: int | None = None
    query_frame_offset: int = 0
    key_frame_offset: int = 0

    def mask_mod(self):
        height, width = self.height, self.width
        wh, ww = min(self.window_height, height), min(self.window_width, width)
        span = height * width
        q_offset, k_offset, window = (
            self.query_frame_offset,
            self.key_frame_offset,
            self.temporal_window,
        )

        def mask(batch, head, q, k):
            del batch, head
            qt, kt = q // span + q_offset, k // span + k_offset
            qy, qx = q % span // width, q % width
            ky, kx = k % span // width, k % width
            top = torch.clamp(qy - wh // 2, 0, height - wh)
            left = torch.clamp(qx - ww // 2, 0, width - ww)
            return (
                (kt <= qt)
                & (kt > qt - window)
                & (ky >= top)
                & (ky < top + wh)
                & (kx >= left)
                & (kx < left + ww)
            )

        return mask



def spatial_attention(query, key, value, spec: SpatialAttentionSpec):
    """[B,T*H*W,heads,dim] -> same layout, exact shifted rectangular mask."""
    if query.is_cuda:
        from ._spatial_attention_triton import spatial_attention as triton_spatial_attention

        return triton_spatial_attention(query, key, value, spec)
    return _tiled_sdpa_spatial_attention(query, key, value, spec)


def _window_starts(size, window, device):
    return torch.clamp(torch.arange(size, device=device) - window // 2, 0, size - window)


def _tiled_sdpa_spatial_attention(query, key, value, spec, tile_height=16, tile_width=32):
    """Device-agnostic equivalent of the Triton kernel.

    Each query tile attends to the smallest rectangle covering every window in the tile, so
    SDPA only sees a mask the size of one tile against one neighborhood.
    """
    height, width = spec.height, spec.width
    wh, ww = min(spec.window_height, height), min(spec.window_width, width)
    key_frames = spec.frames if spec.key_frames is None else spec.key_frames
    b, _, heads, dim = query.shape
    query = query.view(b, spec.frames, height, width, heads, dim)
    key = key.view(b, key_frames, height, width, heads, dim)
    value = value.view(b, key_frames, height, width, heads, dim)
    output = torch.empty_like(query)
    tops = _window_starts(height, wh, query.device)
    lefts = _window_starts(width, ww, query.device)
    rows = min(height, wh + tile_height - 1)
    cols = min(width, ww + tile_width - 1)

    for frame in range(spec.frames):
        qt = frame + spec.query_frame_offset
        first = max(0, qt - spec.temporal_window + 1 - spec.key_frame_offset)
        last = qt - spec.key_frame_offset + 1
        if first >= last:
            raise ValueError("Every query must have a corresponding key frame")
        for y0 in range(0, height, tile_height):
            y1 = min(y0 + tile_height, height)
            ry = min(int(tops[y0]), height - rows)
            row_ok = (tops[y0:y1, None] <= torch.arange(ry, ry + rows, device=query.device)) & (
                torch.arange(ry, ry + rows, device=query.device) < tops[y0:y1, None] + wh
            )
            for x0 in range(0, width, tile_width):
                x1 = min(x0 + tile_width, width)
                rx = min(int(lefts[x0]), width - cols)
                col_ok = (
                    lefts[x0:x1, None] <= torch.arange(rx, rx + cols, device=query.device)
                ) & (torch.arange(rx, rx + cols, device=query.device) < lefts[x0:x1, None] + ww)
                # [tile_h, tile_w, rows, cols] -> [tile_q, rows*cols], shared by every key frame.
                mask = (row_ok[:, None, :, None] & col_ok[None, :, None, :]).reshape(
                    (y1 - y0) * (x1 - x0), rows * cols
                )
                mask = mask.repeat(1, last - first)
                q = query[:, frame, y0:y1, x0:x1].reshape(b, -1, heads, dim).transpose(1, 2)
                k = key[:, first:last, ry : ry + rows, rx : rx + cols]
                v = value[:, first:last, ry : ry + rows, rx : rx + cols]
                k = k.reshape(b, -1, heads, dim).transpose(1, 2)
                v = v.reshape(b, -1, heads, dim).transpose(1, 2)
                attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
                output[:, frame, y0:y1, x0:x1] = attended.transpose(1, 2).reshape(
                    b, y1 - y0, x1 - x0, heads, dim
                )
    return output.view(b, -1, heads, dim)
