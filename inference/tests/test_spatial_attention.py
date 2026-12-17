import itertools

import torch
import torch.nn.functional as F

from refvsr_inference.models.wan.spatial_attention import (
    SpatialAttentionSpec,
    _tiled_sdpa_spatial_attention,
)


def dense_reference(query, key, value, spec):
    """Materialize the original mask_mod over every (query, key) pair."""
    key_frames = spec.frames if spec.key_frames is None else spec.key_frames
    q_idx = torch.arange(spec.frames * spec.height * spec.width)
    k_idx = torch.arange(key_frames * spec.height * spec.width)
    mask = spec.mask_mod()(None, None, q_idx[:, None], k_idx[None, :])
    out = F.scaled_dot_product_attention(
        query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), attn_mask=mask
    )
    return out.transpose(1, 2)


CASES = [
    # frames, height, width, wh, ww, temporal, key_frames, q_offset, k_offset
    (1, 45, 78, 22, 40, 4, 4, 3, 0),  # streaming step, full cache
    (1, 45, 78, 22, 40, 4, 2, 1, 0),  # streaming step, warming cache
    (1, 20, 50, 22, 40, 4, 3, 2, 0),  # window taller than the image
    (3, 17, 33, 6, 10, 2, 3, 0, 0),  # several query frames, temporal window cuts in
    (2, 9, 70, 5, 40, 3, 4, 2, 0),  # odd sizes, partial tiles
]


def test_matches_dense_mask(device="cpu", dtype=torch.float32, atol=2e-5):
    torch.manual_seed(0)
    for frames, h, w, wh, ww, tw, kf, qo, ko in CASES:
        spec = SpatialAttentionSpec(frames, h, w, wh, ww, tw, kf, qo, ko)
        heads, dim = 3, 32
        q = torch.randn(1, frames * h * w, heads, dim, dtype=dtype, device=device)
        k = torch.randn(1, kf * h * w, heads, dim, dtype=dtype, device=device)
        v = torch.randn(1, kf * h * w, heads, dim, dtype=dtype, device=device)
        expected = dense_reference(q.cpu().float(), k.cpu().float(), v.cpu().float(), spec)
        for th, tw_ in itertools.product((4, 16), (8, 32)):
            got = _tiled_sdpa_spatial_attention(q, k, v, spec, th, tw_).cpu().float()
            err = (got - expected).abs().max().item()
            assert err < atol, (spec, th, tw_, err)


if __name__ == "__main__":
    test_matches_dense_mask()
    print("cpu fp32 ok")
    if torch.backends.mps.is_available():
        test_matches_dense_mask("mps", torch.float32, atol=1e-4)
        print("mps fp32 ok")
        test_matches_dense_mask("mps", torch.bfloat16, atol=0.05)
        print("mps bf16 ok")
