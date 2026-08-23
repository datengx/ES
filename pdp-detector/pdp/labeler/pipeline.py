"""Phase 1 labeling pipeline: image -> LabelRecord.

Hard requirements from the plan, enforced here:

1. Gate on decode success only.  No RS decode -> no label.  A frame that
   detects but does not decode is not "weak supervision", it is noise with a
   plausible shape, and it is worse than having no sample at all.
2. Sub-pixel refinement of every capstone, with the residual recorded so the
   corpus can be audited and trimmed.
3. Roles canonicalized from the homography, never from detection order.
4. Labeling happens at the source resolution; `downscale_record` then moves a
   record to the 120x120 production geometry analytically.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry import (
    PDP_ROLES,
    apply_h,
    canonicalize_quad,
    code_quad_module,
    grid_size,
    homography_from_points,
    homography_from_quad,
    module_px_size,
    pdp_centers_module,
)
from ..schema import Capstone, LabelRecord
from .backends import Backend, Detection, available_backends
from .refine import capstone_corners, refine_capstone

# A capstone whose two independent centre estimates disagree by more than this
# is not trustworthy at the precision this project needs.  Expressed in
# modules so it is resolution independent; 0.35 module at a 3 px module is
# ~1 px at source scale, which lands under 0.3 px after a 4x downscale.
DEFAULT_MAX_RESIDUAL_MODULES = 0.35

# Minimum finder-pattern score for the winning orientation.  A decode that
# lands on an orientation this weak means the quad is wrong even though the
# payload came out, which happens on heavily blurred frames.
DEFAULT_MIN_ORIENT_SCORE = 0.10


@dataclass
class LabelConfig:
    max_residual_modules: float = DEFAULT_MAX_RESIDUAL_MODULES
    min_orient_score: float = DEFAULT_MIN_ORIENT_SCORE
    refine_iters: int = 2
    supersample: int = 2
    # Fixed-point convergence tolerance, in pixels.  The default is
    # precision-first on purpose: labelling is an offline, embarrassingly
    # parallel stage, and label noise caps everything downstream, so it is the
    # wrong place to trade accuracy for wall clock.  Measured on real photos,
    # loosening to 1e-2 is ~1.7x faster and moves centres by up to 0.021 px --
    # 7% of the 0.3 px budget for a stage that is not the bottleneck.
    refine_tol: float = 1e-3
    backends: tuple[str, ...] = ("zxingcpp", "opencv", "quirc")
    # Cross-backend agreement: keep a record only if a second backend
    # independently lands within this many pixels on every capstone.
    require_agreement: bool = False
    agreement_px: float = 0.5


@dataclass
class LabelResult:
    record: LabelRecord | None
    reason: str          # "ok" or why the frame was rejected
    orient_score: float = 0.0
    max_residual_px: float = 0.0


def to_gray01(img: np.ndarray) -> np.ndarray:
    """Any image -> float64 grayscale in [0,1]."""
    a = np.asarray(img)
    if a.ndim == 3:
        # BT.601 luma; matches what the sensor pipeline hands the detector.
        a = a[..., :3] @ np.array([0.299, 0.587, 0.114])
    a = np.asarray(a, dtype=np.float64)
    if a.max() > 1.5:
        a = a / 255.0
    return np.clip(a, 0.0, 1.0)


def _refine_all(gray: np.ndarray, h: np.ndarray, version: int,
                iters: int, supersample: int, tol: float = 1e-3
                ) -> tuple[np.ndarray, list[np.ndarray], list[float], list[float]]:
    """Refine the three capstones, re-fitting the homography between rounds.

    Re-fitting matters: the initial homography comes from a decoder quad whose
    corner convention is only good to about a pixel, and that error biases the
    ring masks used for refinement.  After one round the three refined centres
    are far better anchors than the quad corners, so we re-solve using them
    plus the symbol's bottom-right corner (which the old homography still
    supplies) to pin the perspective term.
    """
    mods = pdp_centers_module(version)
    n = float(grid_size(version))
    br_mod = np.array([[n, n]])

    centers: list[np.ndarray] = []
    residuals: list[float] = []
    shifts: list[float] = []

    for it in range(max(1, iters)):
        centers, residuals, shifts = [], [], []
        for m in mods:
            c, res, shift = refine_capstone(gray, h, m, supersample=supersample,
                                            tol=tol)
            centers.append(c)
            residuals.append(res)
            shifts.append(shift)
        if it + 1 >= max(1, iters):
            break
        br_px = apply_h(h, br_mod)
        src = np.vstack([mods, br_mod])
        dst = np.vstack([np.asarray(centers), br_px])
        try:
            h = homography_from_points(src, dst)
        except np.linalg.LinAlgError:
            break

    return h, centers, residuals, shifts


def label_detection(gray: np.ndarray, det: Detection, cfg: LabelConfig,
                    image_path: str = "") -> LabelResult:
    """Turn one decoded detection into a validated LabelRecord."""
    version = det.version
    n = grid_size(version)

    quad, score = canonicalize_quad(gray, det.quad, version)
    if score < cfg.min_orient_score:
        return LabelResult(None, f"weak_orientation({score:.3f})", score)

    h = homography_from_quad(quad, version)
    h, centers, residuals, shifts = _refine_all(
        gray, h, version, cfg.refine_iters, cfg.supersample, cfg.refine_tol
    )

    mod_px = module_px_size(h, version)
    if not np.isfinite(mod_px) or mod_px <= 0.0:
        return LabelResult(None, "degenerate_homography", score)

    max_res_px = float(max(residuals))
    if not np.isfinite(max_res_px):
        return LabelResult(None, "refine_failed", score)
    if max_res_px > cfg.max_residual_modules * mod_px:
        return LabelResult(None, f"residual({max_res_px / mod_px:.3f}mod)",
                           score, max_res_px)

    mods = pdp_centers_module(version)
    capstones = [
        Capstone(
            role=role,
            center=[float(c[0]), float(c[1])],
            corners=capstone_corners(h, m, c).tolist(),
            refine_residual=float(r),
            refine_shift=float(s),
        )
        for role, m, c, r, s in zip(PDP_ROLES, mods, centers, residuals, shifts)
    ]

    rec = LabelRecord(
        image=image_path,
        src_w=int(gray.shape[1]),
        src_h=int(gray.shape[0]),
        decoded=True,
        payload_sha1=det.payload_sha1,
        version=version,
        ecc_level=det.ecc_level,
        grid_size=n,
        module_px=float(mod_px),
        homography=h.tolist(),
        capstones=capstones,
        labeler=det.backend,
    )
    rec.validate()
    return LabelResult(rec, "ok", score, max_res_px)


def label_image(img: np.ndarray, cfg: LabelConfig | None = None,
                image_path: str = "",
                backends: list[Backend] | None = None) -> list[LabelResult]:
    """Label every decodable symbol in one image."""
    cfg = cfg or LabelConfig()
    gray = to_gray01(img)
    backends = backends if backends is not None else available_backends(cfg.backends)
    if not backends:
        return [LabelResult(None, "no_backend")]

    primary = backends[0]
    dets = primary.detect(gray)
    if not dets:
        # Fall through the remaining backends: a frame the primary misses is
        # still a free label if anyone can decode it.
        for b in backends[1:]:
            dets = b.detect(gray)
            if dets:
                break
    if not dets:
        return [LabelResult(None, "no_decode")]

    results = [label_detection(gray, d, cfg, image_path) for d in dets]

    if cfg.require_agreement:
        if len(backends) < 2:
            raise RuntimeError(
                "require_agreement needs at least two working backends; only "
                f"{[b.name for b in backends]} is available.  Silently "
                "skipping the check would label the corpus as high-purity "
                "when nothing corroborated it."
            )
        # Collect from every backend: the detections in `results` may have come
        # from a fallback rather than `primary`, and `_check_agreement` skips
        # whichever backend actually produced each record by name.
        others: list[Detection] = []
        for b in backends:
            others.extend(b.detect(gray))
        results = [_check_agreement(gray, r, others, cfg) for r in results]

    return results


def _check_agreement(gray: np.ndarray, res: LabelResult,
                     others: list[Detection], cfg: LabelConfig) -> LabelResult:
    """Keep a record only if an independent backend corroborates its centres."""
    if res.record is None:
        return res
    rec = res.record
    mine = np.asarray(rec.centers())
    for d in others:
        if d.backend == rec.labeler or d.payload_sha1 != rec.payload_sha1:
            continue
        alt = label_detection(gray, d, cfg, rec.image)
        if alt.record is None:
            continue
        theirs = np.asarray(alt.record.centers())
        if np.max(np.linalg.norm(mine - theirs, axis=1)) <= cfg.agreement_px:
            rec.extra["agreed_with"] = d.backend
            return res
    return LabelResult(None, "no_agreement", res.orient_score, res.max_residual_px)


def downscale_record(rec: LabelRecord, out_w: int, out_h: int) -> LabelRecord:
    """Move a record from source resolution to the production input size.

    The decoder needs modules resolved and cannot label at 120x120, so labels
    are produced at capture resolution and transported here.  Everything is a
    similarity transform, so centres, corners and the homography all carry
    over exactly -- there is no resampling of the labels themselves.
    """
    from ..data.io import scale_matrix

    sx = out_w / float(rec.src_w)
    sy = out_h / float(rec.src_h)
    # Pixel-centre convention: x -> (x + 0.5) * s - 0.5, matching cv2.resize.
    # Plain `x * s` is off by 0.5 * (s - 1) -- 0.39 px for a 4.4x downscale,
    # which is more than the entire label-noise budget.
    s = scale_matrix(rec.src_w, rec.src_h, out_w, out_h)

    def _pt(p):
        return [(p[0] + 0.5) * sx - 0.5, (p[1] + 0.5) * sy - 0.5]

    caps = [
        Capstone(
            role=c.role,
            center=_pt(c.center),
            corners=[_pt(p) for p in c.corners],
            # Residuals are distances: scale by the geometric mean so the
            # number stays comparable when sx != sy.
            refine_residual=c.refine_residual * float(np.sqrt(sx * sy)),
            refine_shift=c.refine_shift * float(np.sqrt(sx * sy)),
        )
        for c in rec.capstones
    ]

    out = LabelRecord(
        image=rec.image, src_w=out_w, src_h=out_h, decoded=rec.decoded,
        payload_sha1=rec.payload_sha1, version=rec.version,
        ecc_level=rec.ecc_level, grid_size=rec.grid_size,
        module_px=rec.module_px * float(np.sqrt(sx * sy)),
        homography=(s @ np.asarray(rec.homography)).tolist(),
        capstones=caps, session=rec.session, code_id=rec.code_id,
        labeler=rec.labeler, extra=dict(rec.extra),
    )
    out.validate()
    return out
