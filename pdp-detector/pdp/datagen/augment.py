"""Geometric augmentation by re-warping through the stored homography.

Phase 1 records the module-space -> image-space homography for every decoded
frame, and that single fact is what makes this strictly stronger than blind
photometric jitter on a fixed pose: a real capture, with all its real sensor
noise, print texture and lighting, can be re-posed to any tilt, scale and
rotation, and the labels follow *analytically* rather than being re-estimated.

Given a source homography `H` (module -> source image) and a desired target
pose `H'` (module -> output image), the image warp is exactly

    W = H' . H^-1

and any labelled point `p` in the source moves to `W p`, which for the
capstone centres is identically `H'` applied to their known module
coordinates.  No resampling of labels, no accumulated estimation error.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry import (
    apply_h,
    grid_size,
    invert_h,
    module_px_size,
    pdp_centers_module,
)
from .render import PoseParams, pose_homography, random_pose


@dataclass
class AugmentConfig:
    module_px_range: tuple[float, float] = (1.5, 8.0)
    max_tilt_deg: float = 60.0
    # Never re-warp a capture to a *larger* module size than it was captured
    # at: upsampling invents module detail that the optics never resolved, and
    # a model trained on it learns to expect sharpness that will not be there.
    max_upscale: float = 1.0
    margin_frac: float = 0.06
    max_attempts: int = 48
    border_value: float = 1.0


def warp_matrix(h_src: np.ndarray, h_dst: np.ndarray) -> np.ndarray:
    """Source-image -> output-image warp taking pose `h_src` to pose `h_dst`."""
    return np.asarray(h_dst, dtype=np.float64) @ invert_h(h_src)


def warp_image(img: np.ndarray, w: np.ndarray, out_w: int, out_h: int,
               border_value: float = 1.0) -> np.ndarray:
    """Perspective warp with anti-aliasing on downscale.

    cv2 has no INTER_AREA for warpPerspective, so a straight bilinear warp
    aliases badly whenever the warp shrinks the image -- which is the common
    case here, since we downscale a capture to 120x120.  Pre-blurring by the
    local shrink factor is the standard fix and it matters: aliased modules
    produce false high-frequency structure that looks like finder-pattern
    rings to a small network.
    """
    import cv2

    src = np.asarray(img, dtype=np.float32)
    w = np.asarray(w, dtype=np.float64)

    # Local scale = sqrt(|det J|) where J is the true Jacobian of the
    # homography, evaluated at the source image centre.  For q = H p in
    # homogeneous form with denominator wd, J = (A - q g^T) / wd -- the second
    # term is the perspective correction and dropping it (or evaluating at the
    # origin instead of the centre) gives a scale that can be wrong by orders
    # of magnitude, which then picks a blur kernel that erases the image.
    px, py = (src.shape[1] - 1) / 2.0, (src.shape[0] - 1) / 2.0
    wd = w[2, 0] * px + w[2, 1] * py + w[2, 2]
    scale = 1.0
    if abs(wd) > 1e-12:
        qx = (w[0, 0] * px + w[0, 1] * py + w[0, 2]) / wd
        qy = (w[1, 0] * px + w[1, 1] * py + w[1, 2]) / wd
        jac = (w[:2, :2] - np.outer([qx, qy], w[2, :2])) / wd
        if np.isfinite(jac).all():
            scale = float(np.sqrt(max(abs(float(np.linalg.det(jac))), 1e-12)))

    if scale < 0.95:
        sigma = 0.5 * (1.0 / max(scale, 1e-3) - 1.0)
        if sigma > 0.3:
            k = int(2 * round(3 * sigma) + 1)
            src = cv2.GaussianBlur(src, (k, k), sigma, borderType=cv2.BORDER_REPLICATE)

    out = cv2.warpPerspective(
        src, w, (out_w, out_h), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=float(border_value),
    )
    return np.clip(out.astype(np.float64), 0.0, 1.0)


def rewarp_to_pose(img: np.ndarray, h_src: np.ndarray, version: int,
                   pose: PoseParams, out_w: int, out_h: int,
                   border_value: float = 1.0
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Re-pose a labelled frame.  Returns (image, centers, new_homography)."""
    h_dst = pose_homography(version, pose)
    w = warp_matrix(h_src, h_dst)
    out = warp_image(img, w, out_w, out_h, border_value)
    centers = apply_h(h_dst, pdp_centers_module(version))
    return out, centers, h_dst


def random_rewarp(img: np.ndarray, h_src: np.ndarray, version: int,
                  rng: np.random.Generator, out_w: int = 120, out_h: int = 120,
                  cfg: AugmentConfig | None = None
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, PoseParams]:
    """Sample a valid new pose and re-warp to it.

    "Valid" means all three PDP centres land inside the frame and the module
    size stays within both the configured range and the no-upscale guard.
    """
    cfg = cfg or AugmentConfig()
    src_module_px = module_px_size(h_src, version)

    lo, hi = cfg.module_px_range
    hi = min(hi, src_module_px * cfg.max_upscale)
    span_modules = max(1.0, grid_size(version) - 7.0)
    hi = min(hi, 0.95 * min(out_w, out_h) / span_modules)
    lo = min(lo, hi)

    mods = pdp_centers_module(version)
    pose = None
    for _ in range(cfg.max_attempts):
        cand = random_pose(rng, out_w, out_h, (lo, hi), cfg.max_tilt_deg,
                           cfg.margin_frac)
        c = apply_h(pose_homography(version, cand), mods)
        if (c[:, 0] >= 2).all() and (c[:, 0] <= out_w - 3).all() \
                and (c[:, 1] >= 2).all() and (c[:, 1] <= out_h - 3).all():
            pose = cand
            break
    if pose is None:
        pose = PoseParams(module_px=lo, tilt_deg=0.0, tilt_axis_deg=0.0,
                          roll_deg=float(rng.uniform(0, 360)),
                          cx=(out_w - 1) / 2.0, cy=(out_h - 1) / 2.0,
                          focal_px=2.0 * max(out_w, out_h))

    out, centers, h_dst = rewarp_to_pose(img, h_src, version, pose, out_w, out_h,
                                         cfg.border_value)
    return out, centers, h_dst, pose


def resize_with_labels(img: np.ndarray, centers: np.ndarray,
                       out_w: int, out_h: int
                       ) -> tuple[np.ndarray, np.ndarray]:
    """Plain resize to the production size, moving labels with it.

    Uses INTER_AREA, which is the correct (box-filter) downsampler, and scales
    coordinates in the pixel-centre convention: a point at source `x` lands at
    `(x + 0.5) * s - 0.5`, not `x * s`.
    """
    import cv2

    h, w = img.shape[:2]
    sx, sy = out_w / float(w), out_h / float(h)
    interp = cv2.INTER_AREA if (sx < 1.0 or sy < 1.0) else cv2.INTER_LINEAR
    out = cv2.resize(np.asarray(img, dtype=np.float32), (out_w, out_h),
                     interpolation=interp).astype(np.float64)
    c = np.asarray(centers, dtype=np.float64).copy()
    c[:, 0] = (c[:, 0] + 0.5) * sx - 0.5
    c[:, 1] = (c[:, 1] + 0.5) * sy - 0.5
    return out, c
