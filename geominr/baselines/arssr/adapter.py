"""Two-slice adapter; official ArSSR encoder/model/decoder stay unchanged."""

import sys
from pathlib import Path
import torch
from torch.nn import functional as F


def make_model():
    # Official train.py defaults, including decoder depth 8 (not MLP class default 4).
    upstream = Path(__file__).resolve().parents[3] / "external/ArSSR"
    if not (upstream / "model.py").is_file():
        raise FileNotFoundError(
            "Fetch the pinned ArSSR checkout as described in README.md"
        )
    sys.path.insert(0, str(upstream))
    try:
        from model import ArSSR
    finally:
        sys.path.pop(0)
    return ArSSR(
        encoder_name="RDN", feature_dim=128, decoder_depth=8, decoder_width=256
    )


def conditioning(slices):
    # B,1,x,r,angle; the middle/query slice never enters the encoder.
    return slices[:, [0, 2]].permute(0, 3, 2, 1).unsqueeze(1).contiguous()


def relative_angle(angles):
    t = (angles[:, 1] - angles[:, 0]) / (angles[:, 2] - angles[:, 0])
    assert torch.isfinite(t).all() and ((t > 0) & (t < 1)).all()
    return t


def coordinates(t, h=64, w=64):
    # align_corners=False voxel centers; a two-voxel axis has centers -.5,+.5.
    x = (torch.arange(w, device=t.device, dtype=t.dtype) + 0.5) * 2 / w - 1
    r = (torch.arange(h, device=t.device, dtype=t.dtype) + 0.5) * 2 / h - 1
    xx, rr = torch.meshgrid(x, r, indexing="ij")
    xy = torch.stack((xx, rr), -1).reshape(1, w * h, 2).expand(len(t), -1, -1)
    return torch.cat((xy, (t - 0.5).reshape(-1, 1, 1).expand(-1, w * h, 1)), -1)


def predict(net, slices, t):
    b, _, h, w = slices.shape
    y = net(conditioning(slices), coordinates(t, h, w))
    return y.reshape(b, w, h).transpose(1, 2).unsqueeze(1).contiguous()


def endpoint_checks(net, slices):
    b, _, h, w = slices.shape
    feature = conditioning(slices)
    errors = []
    for value in [0.0, 0.25, 0.5, 0.75, 1.0]:
        t = torch.full((b,), value, device=slices.device)
        q = coordinates(t, h, w)
        raw = F.grid_sample(
            feature,
            q.flip(-1).unsqueeze(1).unsqueeze(1),
            mode="bilinear",
            align_corners=False,
        )[:, :, 0, 0, :]
        raw = raw.reshape(b, w, h).transpose(1, 2).unsqueeze(1)
        expected = slices[:, 0:1] * (1 - value) + slices[:, 2:3] * value
        error = float((raw - expected).abs().max())
        assert error < 1e-5, "Axis/t mapping failed"
        errors.append(error)
    # Random initialization is not expected to reproduce input intensities.
    with torch.no_grad():
        left = predict(net, slices, torch.zeros(b, device=slices.device))
        right = predict(net, slices, torch.ones(b, device=slices.device))
        assert torch.isfinite(left).all() and torch.isfinite(right).all()
        changed = slices.clone()
        changed[:, 1] = torch.rand_like(changed[:, 1])
        mid = torch.full((b,), 0.5, device=slices.device)
        assert torch.equal(predict(net, slices, mid), predict(net, changed, mid)), (
            "Query target leakage"
        )
    return {
        "raw_trilinear_max_errors_t_0_025_05_075_1": errors,
        "model_endpoints_finite": True,
        "query_target_exclusion_verified": True,
        "normalization": "x/r voxel centers; t -> t-0.5 for depth 2",
    }
