"""Train ArSSR or evaluate the validation-selected checkpoint."""

import json
import random
import sys
import time
from pathlib import Path

import lpips
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.data import build_train_dataloader, build_val_dataloader
from geominr.baselines.arssr.adapter import (
    endpoint_checks,
    make_model,
    predict,
    relative_angle,
)
from geominr.config import load_config, save_config
from geominr.models.utils.metrics import EPI, PSNR, SSI, SSIM_slicewise


@torch.no_grad()
def evaluate(net, loader, device, lp, test=False):
    net.eval()
    metrics = {}
    for slices, angles, _ in loader:
        slices = slices.to(device)
        target = slices[:, 1:2]
        pred = predict(net, slices, relative_angle(angles.to(device))).clamp(0, 1)
        values = {
            "PSNR": PSNR(pred, target, reduction="none"),
            "SSIM": SSIM_slicewise(pred, target, reduction="none"),
            "LPIPS": lp(pred.repeat(1, 3, 1, 1), target.repeat(1, 3, 1, 1)),
        }
        if test:
            values.update(
                SSI=SSI(pred, target, reduction="none"),
                EPI=EPI(pred, target, reduction="none"),
            )
        for name, scores in values.items():
            metrics.setdefault(name, []).extend(scores.flatten().cpu().tolist())
    return {
        name: {"mean": np.mean(scores), "sd": np.std(scores, ddof=1)}
        for name, scores in metrics.items()
    }


def main():
    cfg = load_config()
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = make_model().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg.lr, betas=tuple(cfg.betas))
    root = Path(cfg.data_dir)
    output = Path(cfg.output_dir)
    checkpoint = output / "best.pt"
    common = dict(
        patch_size=tuple(cfg.patch_size),
        batch_size=cfg.batch_size,
        pin_memory=device.type == "cuda",
    )
    lp = lpips.LPIPS(net="alex").to(device).eval()
    if cfg.mode == "test":
        net.load_state_dict(torch.load(checkpoint, map_location=device)["model"])
        loader = build_val_dataloader(
            root / "test",
            mode="test",
            seed=cfg.seed,
            jitter_h=cfg.test_jitter,
            jitter_w=cfg.test_jitter,
            **common,
        )
        print(json.dumps(evaluate(net, loader, device, lp, test=True), indent=2))
        return
    if cfg.mode != "train":
        raise ValueError("mode must be train or test")
    train = build_train_dataloader(root / "train", num_workers=8, **common)
    val = build_val_dataloader(root / "val", mode="val", seed=cfg.seed, **common)
    save_config(cfg, output)
    run = None
    if cfg.wandb.enabled:
        import wandb

        run = wandb.init(name="arssr-baseline", dir=str(output))
    net.eval()
    slices, angles, _ = next(iter(val))
    slices = slices[:2].to(device)
    endpoint_checks(net, slices)
    with torch.no_grad():
        p = predict(net, slices, relative_angle(angles[:2].to(device))).clamp(0, 1)
        target = slices[:, 1:2]
        torch.testing.assert_close(
            lp(p, target),
            lp(p.repeat(1, 3, 1, 1), target.repeat(1, 3, 1, 1)),
            atol=1e-7,
            rtol=1e-6,
        )
    started = time.monotonic()
    best = -float("inf")
    for epoch in range(cfg.epochs):
        if epoch and time.monotonic() - started >= cfg.max_hours * 3600:
            break
        net.train()
        for group in optimizer.param_groups:
            group["lr"] = cfg.lr * cfg.lr_factor ** (epoch // cfg.lr_step)
        for slices, angles, _ in train:
            slices = slices.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = predict(net, slices, relative_angle(angles.to(device)))
            loss = torch.nn.functional.l1_loss(pred, slices[:, 1:2])
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            optimizer.step()
        scores = evaluate(net, val, device, lp)
        record = {k: v["mean"] for k, v in scores.items()}
        print(epoch + 1, record, flush=True)
        if run:
            run.log(record, step=epoch + 1)
        if record["PSNR"] > best:
            best = float(record["PSNR"])
            pending = checkpoint.with_suffix(".tmp")
            torch.save(
                {
                    "model": net.state_dict(),
                    "epoch": epoch + 1,
                    "validation_psnr": best,
                },
                pending,
            )
            pending.replace(checkpoint)
    if run:
        run.finish()


if __name__ == "__main__":
    main()
