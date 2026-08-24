"""Heatmap -> capstone centres.

sigmoid -> 3x3 max-pool NMS -> top-k peaks -> add offsets -> x stride.

Kept in lock step with `data.dataset.TargetEncoder`: peak cell `k` plus
predicted offset `o` gives `(k + o) * stride` in input pixels.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def nms(heat: torch.Tensor, kernel: int = 3) -> torch.Tensor:
    """Suppress every cell that is not a local max in its `kernel` window."""
    pad = (kernel - 1) // 2
    keep = F.max_pool2d(heat, kernel, stride=1, padding=pad)
    # Exact float equality is correct here: the pooled maximum *is* one of the
    # inputs, so no tolerance is needed.  A flat plateau keeps every cell on
    # it, which top-k then resolves -- that is the intended behaviour, since
    # suppressing a plateau arbitrarily would bias the peak off centre.
    return heat * (keep == heat).float()


def topk(scores: torch.Tensor, k: int = 3
         ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n, _, h, w = scores.shape
    flat = scores.view(n, -1)
    k = min(k, flat.shape[1])
    val, idx = torch.topk(flat, k)
    return val, (idx % w).float(), torch.div(idx, w, rounding_mode="floor").float()


def decode(out: torch.Tensor, k: int = 3, stride: int = 4,
           threshold: float = 0.0, nms_kernel: int = 3
           ) -> tuple[torch.Tensor, torch.Tensor]:
    """(N,3,H,W) raw output -> (points (N,k,2) in input px, scores (N,k)).

    Points whose score is below `threshold` come back as NaN so a caller can
    tell "no third capstone" from "a third capstone at (0,0)".
    """
    heat = torch.sigmoid(out[:, :1])
    heat = nms(heat, nms_kernel)
    scores, xs, ys = topk(heat, k)

    off = out[:, 1:3]
    n = out.shape[0]
    w = out.shape[3]
    flat_idx = (ys * w + xs).long()
    ox = off[:, 0].reshape(n, -1).gather(1, flat_idx)
    oy = off[:, 1].reshape(n, -1).gather(1, flat_idx)

    px = (xs + ox) * stride
    py = (ys + oy) * stride
    pts = torch.stack([px, py], dim=-1)

    if threshold > 0.0:
        bad = scores < threshold
        pts = pts.masked_fill(bad.unsqueeze(-1), float("nan"))
    return pts, scores


def decode_with_corners(out: torch.Tensor, k: int = 3, stride: int = 4,
                        threshold: float = 0.0, nms_kernel: int = 3
                        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(N,11,H,W) -> (points (N,k,2), corners (N,k,4,2), scores (N,k)).

    Corner channels are offsets from the capstone CENTRE in cell units, so a
    corner lands at ``(cell + centre_offset + corner_offset) * stride``.  Three
    centres give 6 equations for a homography's 8 DOF; these 12 points span the
    symbol and over-determine it, which is what makes perspective recoverable.
    """
    if out.shape[1] < 11:
        raise ValueError(f"model has no corner head: {out.shape[1]} channels")

    heat = nms(torch.sigmoid(out[:, :1]), nms_kernel)
    scores, xs, ys = topk(heat, k)

    n, _, _, w = out.shape
    flat = (ys * w + xs).long()

    def gather(ch):
        return out[:, ch].reshape(n, -1).gather(1, flat)

    ox, oy = gather(1), gather(2)
    px = (xs + ox) * stride
    py = (ys + oy) * stride
    pts = torch.stack([px, py], dim=-1)

    corners = []
    for c in range(4):
        cx = (xs + ox + gather(3 + 2 * c)) * stride
        cy = (ys + oy + gather(4 + 2 * c)) * stride
        corners.append(torch.stack([cx, cy], dim=-1))
    corners = torch.stack(corners, dim=2)               # (N,k,4,2)

    if threshold > 0.0:
        bad = scores < threshold
        pts = pts.masked_fill(bad.unsqueeze(-1), float("nan"))
        corners = corners.masked_fill(bad[..., None, None], float("nan"))
    return pts, corners, scores


def decode_numpy(out: np.ndarray, k: int = 3, stride: int = 4,
                 threshold: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Same decode for the exported/reference path, without torch autograd."""
    t = torch.from_numpy(np.asarray(out, dtype=np.float32))
    single = t.ndim == 3
    if single:
        t = t[None]
    pts, sc = decode(t, k, stride, threshold)
    pts, sc = pts.numpy(), sc.numpy()
    return (pts[0], sc[0]) if single else (pts, sc)


def order_roles(points: np.ndarray) -> np.ndarray:
    """Order three detected centres as TL, TR, BL by their own geometry.

    The right-angle vertex of the capstone triangle is the top-left one -- the
    only PDP adjacent to both others.  Given TL, the remaining two are told
    apart by the sign of the cross product, which is what fixes handedness and
    therefore which is TR and which is BL.
    """
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if p.shape[0] != 3 or not np.isfinite(p).all():
        return p

    # The vertex whose two edges are closest to perpendicular is TL.
    best, best_cos = 0, np.inf
    for i in range(3):
        a, b = p[(i + 1) % 3] - p[i], p[(i + 2) % 3] - p[i]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 1e-9 or nb < 1e-9:
            continue
        c = abs(float(np.dot(a, b)) / (na * nb))
        if c < best_cos:
            best, best_cos = i, c

    tl = p[best]
    o1, o2 = p[(best + 1) % 3], p[(best + 2) % 3]
    # Image y grows downward, so a positive cross product means o1 is
    # counter-clockwise from o2, i.e. o1 is the top-right one.  Written out
    # rather than np.cross: numpy 2 deprecated the 2-D vector form.
    a, b = o1 - tl, o2 - tl
    cross = float(a[0] * b[1] - a[1] * b[0])
    tr, bl = (o1, o2) if cross > 0 else (o2, o1)
    return np.stack([tl, tr, bl])
