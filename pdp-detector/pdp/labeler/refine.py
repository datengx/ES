"""Sub-pixel capstone refinement (plan section 1.2).

The decoder's capstone centres come from run-length midpoints and are good to
roughly +-0.5 px.  Label noise at that level directly caps what the offset
head can learn, so every accepted capstone is re-centred here.

Method, per capstone:

  1. Take the 7x7-module neighbourhood implied by the homography.
  2. Otsu-threshold the local crop to get a foreground/background split that
     is robust to vignetting and gain differences between captures.
  3. Compute the intensity-weighted centroid of the *dark ring* -- the outer
     7x7 block minus the inner 5x5 -- in image space.

Working in image space matters: the ring is symmetric about the true centre in
module space, and over a 7x7-module patch the homography is very nearly
affine, so the image-space centroid maps to the centre.  Warping to a
rectified patch first would resample (and so bias) the very quantity being
measured.

As an independent second estimate we take the centroid of the inner 3x3 dark
square.  The distance between the two estimates is stored as
`refine_residual` and is the number to gate on: it is a genuine measure of how
consistent the capstone's own geometry is, not merely how far refinement
moved.
"""

from __future__ import annotations

import numpy as np

from ..geometry import (
    RING_INNER_DARK,
    RING_OUTER_DARK,
    _sample_bilinear,
    apply_h,
    invert_h,
)


def otsu_threshold(values: np.ndarray, bins: int = 64) -> float:
    """Otsu's threshold on a flat float array in [0,1]."""
    v = np.asarray(values, dtype=np.float64).ravel()
    if v.size == 0:
        return 0.5
    lo, hi = float(v.min()), float(v.max())
    if hi - lo < 1e-6:
        return float((lo + hi) * 0.5)
    hist, edges = np.histogram(v, bins=bins, range=(lo, hi))
    hist = hist.astype(np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    w0 = np.cumsum(hist)
    w1 = hist.sum() - w0
    m0 = np.cumsum(hist * centers)
    total = m0[-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        mu0 = m0 / w0
        mu1 = (total - m0) / w1
        var_between = w0 * w1 * (mu0 - mu1) ** 2
    var_between = np.nan_to_num(var_between, nan=-1.0, posinf=-1.0, neginf=-1.0)
    i = int(np.argmax(var_between))

    # Return the midpoint of the two class means, not the bin edge at the
    # optimal split.  On a strongly bimodal patch -- which a capstone always
    # is -- every bin edge between the two clusters is equally optimal, and
    # the argmax lands on the first one, i.e. right at the top of the dark
    # cluster.  The darkness weight is `threshold - value`, so a threshold
    # sitting on the dark pixels collapses their weights to near zero and the
    # centroid starts being decided by quantisation noise.  The inter-class
    # midpoint is stable and is the value a human would pick off the histogram.
    return float(0.5 * (mu0[i] + mu1[i]))


def _soft_band(half: np.ndarray, lo: float, hi: float,
               ramp: float = 0.25) -> np.ndarray:
    """Membership weight for a module-space annulus, with soft edges.

    A hard in/out test discretises the annulus onto the pixel grid, and that
    discretisation is not symmetric about the true centre once the code is
    rotated -- it leaves a bias of order (pixel / module) that showed up as a
    steady ~0.2 px offset on whichever capstone happened to land unluckily.
    Ramping membership over a fraction of a module accounts for partial
    coverage and removes it.
    """
    if ramp <= 0.0:
        return ((half >= lo) & (half < hi)).astype(np.float64)
    w_in = np.clip((half - (lo - ramp)) / (2 * ramp), 0.0, 1.0)
    w_out = np.clip(((hi + ramp) - half) / (2 * ramp), 0.0, 1.0)
    # Smoothstep on both edges: C1 continuous, so the weight field has no
    # kinks for the centroid to catch on.
    w_in = w_in * w_in * (3.0 - 2.0 * w_in)
    w_out = w_out * w_out * (3.0 - 2.0 * w_out)
    return w_in * w_out


def _band_centroid(half: np.ndarray, xs: np.ndarray, ys: np.ndarray,
                   vals: np.ndarray, thr: float, lo: float, hi: float,
                   ramp: float = 0.25, inside: np.ndarray | None = None
                   ) -> tuple[np.ndarray | None, float]:
    """Darkness-weighted centroid of one module-space annulus, in image space.

    `half` is each sample's max-norm distance from the capstone centre in
    module units, computed once by the caller and shared between the two
    bands -- warping the same point set through the homography twice per
    iteration was the single largest cost in the labeler.

    `inside` marks samples that fall within the real image.  Samples outside it
    are edge-clamped by the bilinear sampler, which *fabricates* a plausible
    ring where there is no data; the caller uses the returned outside-fraction
    to reject capstones whose block runs off the frame rather than quietly
    accepting a centroid pulled toward the visible side.
    """
    band = _soft_band(half, lo, hi, ramp)
    if band.sum() < 4.0:
        return None, 1.0

    # Darkness weight: 0 for anything at or above the Otsu level, growing
    # linearly into the dark tail.  Clipping at the threshold keeps bright
    # specular pixels from dragging the centroid.
    w = band * np.clip(thr - vals, 0.0, None)
    tot = float(w.sum())
    if tot <= 1e-9:
        return None, 1.0
    outside = 0.0 if inside is None else float(
        (band * (~inside)).sum() / max(band.sum(), 1e-9)
    )
    cx = float((w * xs).sum() / tot)
    cy = float((w * ys).sum() / tot)
    return np.array([cx, cy]), outside


def _translate(h: np.ndarray, delta: np.ndarray) -> np.ndarray:
    t = np.eye(3)
    t[0, 2], t[1, 2] = float(delta[0]), float(delta[1])
    return t @ h


def refine_capstone(gray: np.ndarray, h: np.ndarray, centre_mod: np.ndarray,
                    supersample: int = 2, max_iters: int = 8,
                    tol: float = 1e-3, max_outside: float = 0.01,
                    samples_per_module: float = 12.0
                    ) -> tuple[np.ndarray, float, float]:
    """Refine one capstone centre by fixed-point iteration.

    Parameters
    ----------
    gray : (H,W) float image in [0,1], 0 = black.
    h    : module-space -> image-space homography.
    centre_mod : capstone centre in module coordinates, e.g. (3.5, 3.5).
    supersample : image-grid oversampling factor; 2 costs little and
        measurably steadies the centroid when a module is only 2-3 px.
    samples_per_module : caps sampling density for large modules.  A fixed
        image-space supersampling factor makes the sample count grow with the
        square of the module size, so a 20 px module costs ~44x what a 3 px
        one does for no extra information -- the ring is already resolved.
        Density is what matters, not raw count, so it is fixed per module.

    A single centroid pass is a *contraction*, not a solve: the annulus mask is
    positioned by `h`, so an `h` that is 2 px off yields a mask 2 px off, and
    the resulting centroid recovers only about half the error.  Re-centring the
    mask on the running estimate and repeating turns it into a proper
    fixed-point iteration that converges to the true centre regardless of how
    rough the decoder's initial quad was.

    Returns
    -------
    (centre_xy, residual_px, shift_px)
        `residual_px` is the dark-ring vs inner-square disagreement.
        `shift_px` is the distance moved from the homography's nominal centre.
    """
    gray = np.asarray(gray, dtype=np.float64)
    h0 = np.asarray(h, dtype=np.float64)
    centre_mod = np.asarray(centre_mod, dtype=np.float64)

    nominal = apply_h(h0, centre_mod[None, :])[0]
    estimate = nominal.copy()
    residual = float("inf")
    inner_est: np.ndarray | None = None
    out_frac = 0.0

    for _ in range(max(1, max_iters)):
        h_local = _translate(h0, estimate - nominal)
        h_inv = invert_h(h_local)

        # Image-space bounding box of the 7x7 block, with a half-module margin.
        corners_mod = centre_mod + np.array(
            [[-4.0, -4.0], [4.0, -4.0], [4.0, 4.0], [-4.0, 4.0]]
        )
        box = apply_h(h_local, corners_mod)
        # Deliberately NOT clamped to the image: clamping would silently shrink
        # the sampled region to whatever is on screen, so a capstone running
        # off the frame would look perfectly symmetric and we would never know.
        # We sample the ideal box, let the bilinear sampler edge-clamp, and
        # track how much of the ring's mass came from fabricated data.
        x0 = int(np.floor(box[:, 0].min()))
        x1 = int(np.ceil(box[:, 0].max()))
        y0 = int(np.floor(box[:, 1].min()))
        y1 = int(np.ceil(box[:, 1].max()))
        if x1 - x0 < 3 or y1 - y0 < 3:
            return estimate, float("inf"), float(np.linalg.norm(estimate - nominal))
        if (x1 - x0) * (y1 - y0) > 4 * gray.size + 4096:
            # Degenerate homography blew the box up; refuse rather than
            # allocating an enormous grid.
            return estimate, float("inf"), float(np.linalg.norm(estimate - nominal))
        if x1 < 0 or y1 < 0 or x0 > gray.shape[1] - 1 or y0 > gray.shape[0] - 1:
            return estimate, float("inf"), float(np.linalg.norm(estimate - nominal))

        # The sampled box spans 8 modules; hold the density per module fixed
        # rather than per pixel, and never sample finer than the supersampled
        # pixel grid would.
        step_dense = 1.0 / max(1, supersample)
        target = max(8.0, samples_per_module) * 8.0
        step = max(step_dense,
                   max(x1 - x0, y1 - y0) / max(1.0, target))

        gx = np.arange(x0, x1 + 1e-9, step)
        gy = np.arange(y0, y1 + 1e-9, step)
        mx, my = np.meshgrid(gx, gy)
        xs, ys = mx.ravel(), my.ravel()

        pts = np.stack([xs, ys], axis=-1)
        vals = _sample_bilinear(gray, pts)
        thr = otsu_threshold(vals)
        inside = ((xs >= 0) & (xs <= gray.shape[1] - 1)
                  & (ys >= 0) & (ys <= gray.shape[0] - 1))

        # One warp, shared by both bands.
        mod = apply_h(h_inv, pts) - centre_mod
        half = np.maximum(np.abs(mod[:, 0]), np.abs(mod[:, 1]))

        ring, out_frac = _band_centroid(half, xs, ys, vals, thr,
                                        *RING_OUTER_DARK, inside=inside)
        inner, _ = _band_centroid(half, xs, ys, vals, thr,
                                  *RING_INNER_DARK, inside=inside)

        if ring is None and inner is None:
            return estimate, float("inf"), float(np.linalg.norm(estimate - nominal))

        # The ring carries far more dark mass and a longer lever arm, so it is
        # the better estimator; the inner square is the independent cross-check.
        new = ring if ring is not None else inner
        inner_est = inner
        moved = float(np.linalg.norm(new - estimate))
        estimate = new
        if moved < tol:
            break

    if inner_est is not None and np.isfinite(inner_est).all():
        residual = float(np.linalg.norm(estimate - inner_est))
    if out_frac > max_outside:
        # The dark ring runs off the frame.  The centroid is biased toward the
        # visible side by roughly out_frac * 3 modules (the ring's lever arm),
        # so the default 1% cap holds the induced error near 0.03 modules --
        # about 0.1 px at a 3 px module, comfortably inside the 0.3 px label
        # noise budget.  Anything worse must not become a label.
        residual = float("inf")
    return estimate, residual, float(np.linalg.norm(estimate - nominal))


def capstone_corners(h: np.ndarray, centre_mod: np.ndarray,
                     centre_px: np.ndarray | None = None) -> np.ndarray:
    """Outer 7x7 corners of a capstone, in image space, ordered TL,TR,BR,BL.

    If `centre_px` is given the corners are translated so the block is centred
    on the refined centre, keeping the corner set consistent with the centre
    the model is trained to predict.
    """
    centre_mod = np.asarray(centre_mod, dtype=np.float64)
    offs = np.array([[-3.5, -3.5], [3.5, -3.5], [3.5, 3.5], [-3.5, 3.5]])
    corners = apply_h(h, centre_mod + offs)
    if centre_px is not None:
        nominal = apply_h(h, centre_mod[None, :])[0]
        corners = corners + (np.asarray(centre_px) - nominal)
    return corners
