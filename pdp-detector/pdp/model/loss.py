"""Penalty-reduced focal loss (CornerNet) + masked L1 on offsets."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


def focal_loss(pred_logits: torch.Tensor, target: torch.Tensor,
               alpha: float = 2.0, beta: float = 4.0,
               eps: float = 1e-4) -> torch.Tensor:
    """CornerNet's penalty-reduced focal loss.

    `target` is the Gaussian-splatted heatmap; cells at exactly 1.0 are
    positives and everything else is a negative whose loss is scaled down by
    ``(1 - target)^beta``.  That penalty reduction is the whole trick: a cell
    one step from a true centre is *almost* right, and punishing it as hard as
    a cell on the other side of the frame teaches the network to produce
    needle-thin peaks that sub-pixel offsets cannot then refine.

    Normalisation is by the number of positives, so the loss magnitude does
    not depend on how many capstones happen to be visible -- negatives-only
    frames stay well behaved instead of contributing zero gradient scale.
    """
    pred = torch.sigmoid(pred_logits).clamp(eps, 1.0 - eps)

    pos = target.eq(1.0).float()
    neg = 1.0 - pos

    pos_loss = -torch.log(pred) * (1 - pred).pow(alpha) * pos
    neg_loss = -torch.log(1 - pred) * pred.pow(alpha) \
        * (1 - target).pow(beta) * neg

    n_pos = pos.sum()
    if n_pos == 0:
        # Pure-negative frame (the negatives corpus): only the background term
        # exists, and it must still produce gradient.
        return neg_loss.sum() / max(1.0, float(neg.sum())) * 1.0
    return (pos_loss.sum() + neg_loss.sum()) / n_pos


def offset_loss(pred: torch.Tensor, target: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
    """L1 on the offset channels, at positive cells only."""
    m = mask.expand_as(target)
    n = m.sum()
    if n == 0:
        return pred.sum() * 0.0
    return (F.l1_loss(pred * m, target * m, reduction="sum") / n)


@dataclass
class LossWeights:
    heatmap: float = 1.0
    offset: float = 1.0
    alpha: float = 2.0
    beta: float = 4.0


class PDPLoss(torch.nn.Module):
    def __init__(self, w: LossWeights | None = None):
        super().__init__()
        self.w = w or LossWeights()

    def forward(self, out: torch.Tensor, hm: torch.Tensor, off: torch.Tensor,
                mask: torch.Tensor) -> tuple[torch.Tensor, dict]:
        l_hm = focal_loss(out[:, :1], hm, self.w.alpha, self.w.beta)
        l_off = offset_loss(out[:, 1:3], off, mask)
        total = self.w.heatmap * l_hm + self.w.offset * l_off
        # Reported separately because they fail independently: a model can hold
        # a fine heatmap AP while its offset head quietly diverges, and a
        # single blended number hides exactly that.
        return total, {"loss": float(total.detach()),
                       "loss_hm": float(l_hm.detach()),
                       "loss_off": float(l_off.detach())}
