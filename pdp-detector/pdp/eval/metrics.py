"""Evaluation metrics (plan phase 6).

Two scoreboards, deliberately kept apart:

  * **Recall** -- does the model find capstones the classical detector misses?
  * **Precision** -- does it locate them at least as accurately as classical?

Collapsing these into one number hides the failure mode the plan calls out:
it is entirely possible to build a model that finds codes classical misses
while degrading corner accuracy enough to *lose* decodes elsewhere.  Every
function here reports both, and `regression_check` gates a release on the
precision half not moving backwards.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def match_points(pred: np.ndarray, gt: np.ndarray, tol: float
                 ) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """One-to-one greedy nearest matching within `tol` pixels.

    Greedy-by-distance, not per-GT argmin: argmin lets one prediction be
    claimed by two ground-truth points, which inflates recall on exactly the
    clustered cases (small codes, tight capstone triangles) where precision
    matters most.

    Returns (matches[(pred_i, gt_j, dist)], unmatched_pred, unmatched_gt).
    """
    pred = np.asarray(pred, dtype=np.float64).reshape(-1, 2)
    gt = np.asarray(gt, dtype=np.float64).reshape(-1, 2)
    if len(pred) == 0 or len(gt) == 0:
        return [], list(range(len(pred))), list(range(len(gt)))

    finite = np.isfinite(pred).all(axis=1)
    d = np.full((len(pred), len(gt)), np.inf)
    if finite.any():
        d[finite] = np.linalg.norm(pred[finite, None, :] - gt[None, :, :], axis=2)

    matches: list[tuple[int, int, float]] = []
    used_p, used_g = set(), set()
    order = np.dstack(np.unravel_index(np.argsort(d, axis=None), d.shape))[0]
    for i, j in order:
        i, j = int(i), int(j)
        if d[i, j] > tol:
            break
        if i in used_p or j in used_g:
            continue
        matches.append((i, j, float(d[i, j])))
        used_p.add(i)
        used_g.add(j)

    return (matches,
            [i for i in range(len(pred)) if i not in used_p],
            [j for j in range(len(gt)) if j not in used_g])


@dataclass
class DetectionStats:
    n_frames: int = 0
    n_gt: int = 0
    n_pred: int = 0
    n_matched: int = 0
    n_fp: int = 0
    dists: list[float] = field(default_factory=list)
    per_frame_all3: int = 0

    def add(self, pred: np.ndarray, gt: np.ndarray, tol: float) -> None:
        m, fp, _ = match_points(pred, gt, tol)
        self.n_frames += 1
        self.n_gt += len(np.asarray(gt).reshape(-1, 2))
        self.n_pred += int(np.isfinite(np.asarray(pred).reshape(-1, 2)).all(axis=1).sum())
        self.n_matched += len(m)
        self.n_fp += len(fp)
        self.dists.extend(d for _, _, d in m)
        if len(gt) == 3 and len(m) == 3:
            self.per_frame_all3 += 1

    def report(self, tol: float) -> dict:
        d = np.array(self.dists) if self.dists else np.array([])
        return {
            "frames": self.n_frames,
            "gt": self.n_gt,
            f"recall@{tol:g}px": self.n_matched / max(1, self.n_gt),
            "precision": self.n_matched / max(1, self.n_pred),
            "fp_per_frame": self.n_fp / max(1, self.n_frames),
            "all3_frame_rate": self.per_frame_all3 / max(1, self.n_frames),
            "rmse_px": float(np.sqrt((d ** 2).mean())) if d.size else float("nan"),
            "mae_px": float(d.mean()) if d.size else float("nan"),
            "p50_px": float(np.percentile(d, 50)) if d.size else float("nan"),
            "p90_px": float(np.percentile(d, 90)) if d.size else float("nan"),
            "p99_px": float(np.percentile(d, 99)) if d.size else float("nan"),
        }


def false_positive_rate(preds: list[np.ndarray], scores: list[np.ndarray],
                        threshold: float) -> float:
    """Detections per frame on a corpus containing no codes at all."""
    n = 0
    for p, s in zip(preds, scores):
        p = np.asarray(p).reshape(-1, 2)
        s = np.asarray(s).reshape(-1)
        keep = (s >= threshold) & np.isfinite(p).all(axis=1)
        n += int(keep.sum())
    return n / max(1, len(preds))


def sweep_threshold(neg_scores: list[np.ndarray], pos_stats_fn,
                    thresholds: np.ndarray | None = None) -> list[dict]:
    """Recall vs false-positives-per-frame across score thresholds.

    The operating point is set by the FP budget (< 0.01 / frame), not by
    picking a round number, so the sweep is the deliverable -- not the single
    recall figure that happens to fall out of threshold 0.5.
    """
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 19)
    rows = []
    for t in thresholds:
        fp = false_positive_rate([np.zeros((len(s), 2)) for s in neg_scores],
                                 neg_scores, float(t))
        row = {"threshold": float(t), "fp_per_frame": fp}
        row.update(pos_stats_fn(float(t)))
        rows.append(row)
    return rows


def regression_check(baseline: dict, candidate: dict, tol_key: str,
                     max_rmse_increase: float = 0.0) -> tuple[bool, str]:
    """Gate a release on precision not regressing.

    Recall improving is the reason to ship; RMSE quietly worsening is the
    reason a shipped model loses decodes it used to win.  Both are checked.
    """
    b_rmse = baseline.get("rmse_px", float("nan"))
    c_rmse = candidate.get("rmse_px", float("nan"))
    b_rec = baseline.get(tol_key, 0.0)
    c_rec = candidate.get(tol_key, 0.0)

    msgs = []
    ok = True
    if np.isfinite(b_rmse) and np.isfinite(c_rmse):
        delta = c_rmse - b_rmse
        if delta > max_rmse_increase:
            ok = False
            msgs.append(f"RMSE regressed {b_rmse:.4f} -> {c_rmse:.4f} px "
                        f"(+{delta:.4f}, budget +{max_rmse_increase:.4f})")
        else:
            msgs.append(f"RMSE {b_rmse:.4f} -> {c_rmse:.4f} px ({delta:+.4f})")
    if c_rec < b_rec:
        msgs.append(f"recall regressed {b_rec:.4f} -> {c_rec:.4f}")
        ok = False
    else:
        msgs.append(f"recall {b_rec:.4f} -> {c_rec:.4f} ({c_rec - b_rec:+.4f})")
    return ok, "; ".join(msgs)
