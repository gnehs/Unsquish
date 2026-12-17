import itertools

import torch

from refvsr_inference.models.flash._local_attention import local_attention

# windows, query_frames, condition_planes, temporal_window, with plane mask
CASES = [
    (((48, 48), (48, 48), (24, 24), (24, 24)), 1, None, 1, False),
    (((48, 48), (48, 48), (24, 24), (24, 24)), 1, None, 1, True),
    (((48, 48),), 1, None, 1, False),  # condition_only
    (((8, 12), (8, 12), (4, 6), (4, 6), (4, 6)), 3, 2, 2, True),  # parallel frames
]


def run(device, dtype, atol):
    torch.manual_seed(0)
    for (windows, qf, cp, tw, plane_mask), (h, w) in itertools.product(CASES, ((30, 70), (13, 9))):
        planes = len(windows)
        q = torch.randn(2, 8, qf * h * w, 32, dtype=dtype, device=device)
        k = torch.randn(2, 2, planes * h * w, 32, dtype=dtype, device=device)
        v = torch.randn_like(k)
        kv_mask = None
        if plane_mask and cp != 0:
            kv_mask = torch.ones(2, planes, dtype=torch.bool, device=device)
            kv_mask[1, 1] = False
        kwargs = dict(
            height=h, width=w, windows=windows, query_frames=qf,
            condition_planes=cp, temporal_window=tw, kv_plane_mask=kv_mask,
        )
        cpu_kwargs = dict(kwargs, kv_plane_mask=None if kv_mask is None else kv_mask.cpu())
        expected = local_attention(q.cpu().float(), k.cpu().float(), v.cpu().float(), backend="sdpa", **cpu_kwargs)
        got = local_attention(q, k, v, backend="tiled", **kwargs).cpu().float()
        err = (got - expected).abs().max().item()
        assert err < atol, (windows, qf, cp, h, w, err)
        if cp is not None:
            angles = torch.rand(tw, 8) * 3
            rope = (angles.cos(), angles.sin())
            expected = local_attention(
                q.cpu().float(), k.cpu().float(), v.cpu().float(), backend="sdpa",
                relative_rope=rope, **cpu_kwargs,
            )
            got = local_attention(
                q, k, v, backend="tiled",
                relative_rope=tuple(t.to(device, dtype) for t in rope), **kwargs,
            ).cpu().float()
            err = (got - expected).abs().max().item()
            assert err < atol * 4, ("relative", windows, h, w, err)


if __name__ == "__main__":
    run("cpu", torch.float32, 2e-5)
    print("cpu fp32 ok")
    run("mps", torch.float32, 1e-4)
    print("mps fp32 ok")
    run("mps", torch.bfloat16, 0.05)
    print("mps bf16 ok")
