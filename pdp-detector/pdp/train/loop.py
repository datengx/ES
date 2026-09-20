"""Training loop: AdamW + cosine, curriculum, separate metric logging."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from ..data.dataset import PDPDataset, TargetEncoder, as_torch
from ..model.decode import decode
from ..model.loss import LossWeights, PDPLoss
from ..model.pdpnet import PDPNet
from .curriculum import Curriculum


@dataclass
class TrainConfig:
    epochs: int = 150
    batch_size: int = 256
    lr: float = 3e-3
    min_lr: float = 1e-5
    weight_decay: float = 1e-4
    warmup_steps: int = 200
    num_workers: int = 0
    seed: int = 0
    log_every: int = 20
    device: str = "cpu"
    grad_clip: float = 5.0
    curriculum: Curriculum = field(default_factory=Curriculum)
    loss: LossWeights = field(default_factory=LossWeights)


def cosine_lr(step: int, total: int, base: float, min_lr: float,
              warmup: int) -> float:
    if step < warmup:
        return base * (step + 1) / max(1, warmup)
    t = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (base - min_lr) * (1.0 + math.cos(math.pi * min(1.0, t)))


@torch.no_grad()
def evaluate(model: PDPNet, loader, device: str, stride: int | None = None,
             tol_px: float = 2.0) -> dict:
    """Recall @ tol and offset error, reported separately.

    Heatmap quality and offset quality fail independently: a model can hold a
    good peak-detection rate while its regression head quietly drifts, and one
    blended number hides exactly that.
    """
    model.eval()
    if stride is None:
        stride = model.cfg.downscale
    hits = tot = 0
    dists: list[float] = []
    peak_hits = peak_tot = 0

    for x, hm, off, mask in loader:
        x = x.to(device)
        out = model(x)
        pts, _ = decode(out.cpu(), k=3, stride=stride)

        for b in range(x.shape[0]):
            gt = _centers_from_target(hm[b], off[b], mask[b], stride)
            if len(gt) == 0:
                continue
            pred = pts[b].numpy()
            for g in gt:
                tot += 1
                d = np.linalg.norm(pred - g[None, :], axis=1)
                j = int(np.argmin(d))
                if d[j] <= tol_px:
                    hits += 1
                    dists.append(float(d[j]))
                # Peak-only recall: did any predicted cell land in the right
                # cell at all, ignoring the offset head entirely?
                peak_tot += 1
                if np.min(np.abs(pred - g[None, :]).max(axis=1)) <= stride:
                    peak_hits += 1

    # An untrained model matches nothing, which is expected on the first
    # epochs rather than an error; report NaN for the distance stats without
    # emitting numpy's all-NaN-slice warnings into the training log.
    d = np.asarray(dists, dtype=np.float64)
    nan = float("nan")
    return {
        f"recall@{tol_px:g}px": hits / max(1, tot),
        "cell_recall": peak_hits / max(1, peak_tot),
        "rmse_px": float(np.sqrt((d ** 2).mean())) if d.size else nan,
        "p50_px": float(np.percentile(d, 50)) if d.size else nan,
        "p90_px": float(np.percentile(d, 90)) if d.size else nan,
        "n_gt": tot,
    }


def _centers_from_target(hm, off, mask, stride: int) -> np.ndarray:
    """Recover the exact GT centres from an encoded target."""
    m = mask[0].numpy() if hasattr(mask, "numpy") else mask[0]
    ys, xs = np.nonzero(m > 0.5)
    o = off.numpy() if hasattr(off, "numpy") else off
    return np.stack([(xs + o[0, ys, xs]) * stride,
                     (ys + o[1, ys, xs]) * stride], axis=-1)


def train(model: PDPNet, train_ds: PDPDataset, val_ds: PDPDataset | None,
          cfg: TrainConfig, out_dir: str | Path | None = None,
          progress=print) -> dict:
    from torch.utils.data import DataLoader

    torch.manual_seed(cfg.seed)
    device = cfg.device
    model = model.to(device)
    crit = PDPLoss(cfg.loss)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                            weight_decay=cfg.weight_decay)

    steps_per_epoch = max(1, len(train_ds) // cfg.batch_size)
    total_steps = steps_per_epoch * cfg.epochs
    history: list[dict] = []
    step = 0
    out_dir = Path(out_dir) if out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    val_loader = None
    if val_ds is not None:
        val_loader = DataLoader(as_torch(val_ds), batch_size=cfg.batch_size,
                                shuffle=False, num_workers=cfg.num_workers)

    best = math.inf
    for epoch in range(cfg.epochs):
        sev = cfg.curriculum.severity(epoch)
        train_ds.set_severity(sev)
        # Re-seed per epoch so each pass draws fresh augmentation rather than
        # replaying the same deterministic samples every time.
        train_ds.seed = cfg.seed + 7919 * (epoch + 1)
        loader = DataLoader(as_torch(train_ds), batch_size=cfg.batch_size,
                            shuffle=True, num_workers=cfg.num_workers,
                            drop_last=True)

        model.train()
        agg: dict[str, float] = {}
        n_batches = 0
        t0 = time.time()
        for x, hm, off, mask in loader:
            lr = cosine_lr(step, total_steps, cfg.lr, cfg.min_lr, cfg.warmup_steps)
            for g in opt.param_groups:
                g["lr"] = lr

            x, hm = x.to(device), hm.to(device)
            off, mask = off.to(device), mask.to(device)

            out = model(x)
            loss, parts = crit(out, hm, off, mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()

            for k, v in parts.items():
                agg[k] = agg.get(k, 0.0) + v
            n_batches += 1
            step += 1

        rec = {"epoch": epoch, "severity": round(sev, 4), "lr": round(lr, 6),
               "secs": round(time.time() - t0, 1)}
        rec.update({k: round(v / max(1, n_batches), 5) for k, v in agg.items()})

        if val_loader is not None:
            val_ds.set_severity(sev)
            rec.update({f"val_{k}": (round(v, 4) if isinstance(v, float) else v)
                        for k, v in evaluate(model, val_loader, device).items()})
            score = rec.get("val_rmse_px", math.inf)
            if np.isfinite(score) and score < best and out_dir:
                best = score
                torch.save({"model": model.state_dict(),
                            "cfg": asdict(model.cfg) if hasattr(model, "cfg") else {},
                            "epoch": epoch}, out_dir / "best.pt")

        history.append(rec)
        if progress and (epoch % max(1, cfg.log_every) == 0
                         or epoch == cfg.epochs - 1):
            progress("  " + "  ".join(f"{k}={v}" for k, v in rec.items()))
        if out_dir:
            (out_dir / "history.jsonl").write_text(
                "\n".join(json.dumps(h) for h in history), encoding="utf-8")

    if out_dir:
        torch.save({"model": model.state_dict(), "epoch": cfg.epochs - 1},
                   out_dir / "last.pt")
    return {"history": history, "best_val_rmse": best}
