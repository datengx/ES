"""Corner refinement seeded by a detected capstone centre.

Why this exists as a separate stage: regressing the four corners from the
network head failed twice, and the diagnosis was that a 1x1 head is a per-cell
linear readout with no neighbourhood to measure the capstone's *scale* from.
Predicted corner radius tracked the truth at correlation 0.247 and sat at
roughly half its true value regardless of how the loss was weighted.

The centre, by contrast, is the robust output -- recall 0.95+, p50 error
~0.45 px, stable under blur, occlusion and boundary clipping.  So this stage
takes the centre as given and recovers the corners from local image evidence
instead of from learned features:

  1. **Bootstrap the scale.**  Threshold a generous crop and take the dark
     connected component containing the centre -- the inner 3x3 block.  Its
     area is (3 * module)^2 regardless of rotation or mild perspective, so
     `module ~ sqrt(area) / 3`.  This is the step that fixes what the network
     head could not do.
  2. **Ray-cast the outer boundary.**  From the centre, walk outward in N
     directions and find the outer edge of the dark ring -- the boundary of
     the 7x7 block -- to sub-pixel accuracy by interpolating the threshold
     crossing.
  3. **Fit four sides, intersect them.**  The boundary points lie on a
     quadrilateral.  Fitting a line per side and intersecting consecutive
     pairs gives corners with sub-pixel accuracy and, unlike a rotated-rect
     fit, keeps perspective: the four sides are independent.

Deliberately classical.  It needs no training data, cannot collapse, is
debuggable frame by frame, and runs on a ~30x30 crop three times per frame --
negligible against the network's millions of MACs.  It is also portable to
the C runtime without a second set of weights.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .labeler.refine import otsu_threshold

# The 7x7 finder block: inner 3x3 dark, white to 2.5 modules, dark ring to 3.5.
INNER_HALF = 1.5
RING_OUTER_HALF = 3.5


@dataclass
class CornerFit:
    corners: np.ndarray | None      # (4,2) image px, ordered CCW from the fit
    module_px: float                # estimated module size
    residual_px: float              # RMS of boundary points about their sides
    reason: str                     # "ok" or why it failed

    @property
    def ok(self) -> bool:
        return self.corners is not None


def _crop(gray: np.ndarray, centre: np.ndarray, half: float):
    h, w = gray.shape[:2]
    x0 = int(np.floor(centre[0] - half))
    y0 = int(np.floor(centre[1] - half))
    x1 = int(np.ceil(centre[0] + half)) + 1
    y1 = int(np.ceil(centre[1] + half)) + 1
    x0c, y0c = max(0, x0), max(0, y0)
    x1c, y1c = min(w, x1), min(h, y1)
    if x1c - x0c < 5 or y1c - y0c < 5:
        return None, (0, 0), 0.0
    patch = gray[y0c:y1c, x0c:x1c]
    # Fraction of the requested window that fell outside the image.  A capstone
    # clipped by the frame still refines, but the caller should know.
    outside = 1.0 - ((x1c - x0c) * (y1c - y0c)) / float((x1 - x0) * (y1 - y0))
    return patch, (x0c, y0c), outside


def estimate_module_px(gray: np.ndarray, centre: np.ndarray,
                       search_px: float = 30.0) -> tuple[float, float, float]:
    """Module size and orientation from the inner 3x3 block.

    Area is invariant to rotation and near-invariant to mild perspective,
    which is what makes this usable with no prior on orientation -- the thing
    the learned head lacked.

    The block's orientation comes back too, and it matters: the outer boundary
    points are a sparse, sometimes partial ring, and fitting a rotated rect to
    them picks the wrong axes often enough to produce catastrophic corner
    fits.  The inner block is a single solid quadrilateral and gives a far
    steadier angle.

    Returns (module_px, threshold, angle_rad); module_px is 0 on failure.
    """
    import cv2

    patch, (ox, oy), _ = _crop(gray, centre, search_px)
    if patch is None:
        return 0.0, 0.5, 0.0

    thr = otsu_threshold(patch.ravel())
    dark = (patch < thr).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
    cx, cy = int(round(centre[0] - ox)), int(round(centre[1] - oy))
    cx = int(np.clip(cx, 0, patch.shape[1] - 1))
    cy = int(np.clip(cy, 0, patch.shape[0] - 1))

    lab = labels[cy, cx]
    if lab == 0:                     # centre landed on a light pixel
        # Search a small neighbourhood before giving up -- one pixel of centre
        # error should not fail the whole fit.
        r = 2
        sub = labels[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1]
        nz = sub[sub > 0]
        if nz.size == 0:
            return 0.0, thr, 0.0
        lab = int(np.bincount(nz).argmax())

    area = float(stats[lab, cv2.CC_STAT_AREA])
    if area < 4.0:
        return 0.0, thr, 0.0

    ys, xs = np.nonzero(labels == lab)
    angle = 0.0
    if len(xs) >= 8:
        rect = cv2.minAreaRect(np.stack([xs, ys], axis=1).astype(np.float32))
        angle = float(np.deg2rad(rect[2]))
    return float(np.sqrt(area) / (2.0 * INNER_HALF)), thr, angle


def _boundary_points(gray: np.ndarray, centre: np.ndarray, module_px: float,
                     thr: float, n_rays: int = 64) -> np.ndarray:
    """Sub-pixel outer edge of the dark ring, sampled around the centre."""
    from .geometry import _sample_bilinear

    # Search from just inside the ring to well past the block edge.  The 7x7
    # block's corner is at 3.5*sqrt(2) = 4.95 modules, so the window has to
    # reach past that for corner-ward rays.
    r0, r1 = 1.7 * module_px, 5.8 * module_px
    step = max(0.15, module_px / 12.0)
    radii = np.arange(r0, r1, step)
    ang = np.arange(n_rays) * (2.0 * np.pi / n_rays)

    dirs = np.stack([np.cos(ang), np.sin(ang)], axis=1)       # (A,2)
    pts = centre[None, None, :] + radii[None, :, None] * dirs[:, None, :]
    vals = _sample_bilinear(gray, pts.reshape(-1, 2)).reshape(n_rays, -1)

    out = []
    dark = vals < thr
    min_run = max(2, int(round(0.45 * module_px / step)))

    for a in range(n_rays):
        d = dark[a]
        # Take the FIRST sustained dark run and its outer edge -- that is the
        # ring.  Taking the outermost dark sample instead walks straight past
        # the white separator into the code's own data modules, which are dark
        # too: measured, that put diagonal rays at 5.6 modules when the block
        # corner is at 4.95.
        i = 0
        start = -1
        while i < len(d):
            if d[i]:
                j = i
                while j < len(d) and d[j]:
                    j += 1
                if j - i >= min_run:
                    start, end = i, j
                    break
                i = j
            else:
                i += 1
        if start < 0 or end >= len(radii):
            continue

        k = end - 1                       # last dark sample of the ring
        v0, v1 = vals[a, k], vals[a, k + 1]
        t = 0.5 if abs(v1 - v0) < 1e-9 else (thr - v0) / (v1 - v0)
        t = float(np.clip(t, 0.0, 1.0))
        r = radii[k] + t * step
        out.append(centre + r * dirs[a])
    return np.asarray(out, dtype=np.float64)


def _fit_quad_seeded(points: np.ndarray, module_px: float,
                     box: np.ndarray) -> tuple[np.ndarray | None, float]:
    """Assign boundary points to four sides, fit each, intersect neighbours."""

    # Assign every point to its NEAREST side rather than to a fixed distance
    # band: a band tuned for one module size starves the sides at another, and
    # measured it left three of four sides with fewer than four points.
    dists = np.empty((len(points), 4))
    for i in range(4):
        a, b = box[i], box[(i + 1) % 4]
        d = b - a
        nn = np.linalg.norm(d)
        if nn < 1e-9:
            return None, float("inf")
        n = np.array([-d[1], d[0]]) / nn
        dists[:, i] = np.abs((points - a) @ n)
    owner = np.argmin(dists, axis=1)

    lines = []
    resid = []
    for i in range(4):
        sel = points[owner == i]
        if len(sel) < 4:
            return None, float("inf")

        # Total-least-squares line fit, then one robust pass dropping outliers
        # (a scratched or occluded ring should not tilt a whole side).
        for _ in range(2):
            mu = sel.mean(axis=0)
            _, _, vt = np.linalg.svd(sel - mu)
            direction = vt[0]
            normal = np.array([-direction[1], direction[0]])
            r = np.abs((sel - mu) @ normal)
            keep = r < max(0.25 * module_px, 2.5 * (r.std() + 1e-9))
            if keep.sum() >= 4 and keep.sum() < len(sel):
                sel = sel[keep]
            else:
                break
        lines.append((mu, normal))
        resid.append(float(np.sqrt((((sel - mu) @ normal) ** 2).mean())))

    corners = []
    for i in range(4):
        (p0, n0), (p1, n1) = lines[i], lines[(i + 1) % 4]
        a = np.stack([n0, n1])
        b = np.array([p0 @ n0, p1 @ n1])
        if abs(np.linalg.det(a)) < 1e-9:
            return None, float("inf")
        corners.append(np.linalg.solve(a, b))
    return np.asarray(corners), float(np.mean(resid))


def _fit_quad(points: np.ndarray, module_px: float, centre: np.ndarray,
              angle: float) -> tuple[np.ndarray | None, float]:
    """Fit the quad from two independent seeds and keep the better one.

    Neither seed dominates.  A rotated-rect fit to the boundary points gives
    the sharper answer when the ring is fully sampled, but those points are
    sparse and sometimes only cover part of it, and then its axes are badly
    wrong -- that was the source of a 10 px p90.  The inner 3x3 block's
    orientation is far steadier but coarser, since the block spans only three
    modules and pixelates.  Measured separately, the first won on median and
    the second on tail; running both and keeping the lower residual takes both.
    """
    import cv2

    if len(points) < 16:
        return None, float("inf")

    seeds = []
    rect = cv2.minAreaRect(points.astype(np.float32))
    seeds.append(cv2.boxPoints(rect).astype(np.float64))

    ca, sa = np.cos(angle), np.sin(angle)
    rot = np.array([[ca, -sa], [sa, ca]])
    unit = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    seeds.append(centre[None, :] + (unit * RING_OUTER_HALF * module_px) @ rot.T)

    best, best_res = None, float("inf")
    for box in seeds:
        c, r = _fit_quad_seeded(points, module_px, box)
        if c is not None and r < best_res:
            best, best_res = c, r
    return best, best_res


def refine_corners(gray: np.ndarray, centre: np.ndarray,
                   module_px: float | None = None,
                   search_px: float = 30.0, n_rays: int = 64,
                   max_residual_modules: float = 0.08) -> CornerFit:
    """Recover a capstone's four outer corners from its detected centre.

    `gray` is float in [0,1].  `module_px`, if known from elsewhere (a
    previous frame, or the capstone triangle once two centres are in hand),
    skips the bootstrap and tightens the search.
    """
    gray = np.asarray(gray, dtype=np.float64)
    centre = np.asarray(centre, dtype=np.float64).reshape(2)

    thr = None
    angle = 0.0
    if module_px is None or module_px <= 0:
        module_px, thr, angle = estimate_module_px(gray, centre, search_px)
        if module_px <= 0:
            return CornerFit(None, 0.0, float("inf"), "no_inner_block")
        # Re-threshold on a window matched to the estimated scale: a crop
        # sized for an 8 px module is mostly background when the module is 2 px,
        # and Otsu on mostly-background picks the wrong level.
        patch, _, _ = _crop(gray, centre, 4.5 * module_px)
        if patch is not None:
            thr = otsu_threshold(patch.ravel())
    if thr is None:
        _, _, angle = estimate_module_px(gray, centre, 4.5 * module_px)
        patch, _, _ = _crop(gray, centre, 4.5 * module_px)
        thr = otsu_threshold(patch.ravel()) if patch is not None else 0.5

    pts = _boundary_points(gray, centre, module_px, thr, n_rays)
    if len(pts) < 16:
        return CornerFit(None, module_px, float("inf"), "too_few_boundary_points")

    corners, resid = _fit_quad(pts, module_px, centre, angle)
    if corners is None:
        return CornerFit(None, module_px, resid, "quad_fit_failed")
    if resid > max_residual_modules * module_px:
        # Return None, not the corners: a gate that hands back the bad fit
        # anyway is not a gate.  Measured, the residual separates good fits
        # (median 0.026 modules) from ones in error by more than 2 px (0.117),
        # and gating at 0.08 takes corner p90 from 10.5 px to 0.56 px.
        return CornerFit(None, module_px, resid,
                         f"high_residual({resid / module_px:.3f}mod)")
    return CornerFit(corners, module_px, resid, "ok")


def order_corners_like(corners: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Rotate/flip a fitted quad to match a reference ordering.

    The fit returns corners in the order `minAreaRect` happened to produce.
    Downstream a corner has to correspond to a known module coordinate, so the
    caller supplies a reference quad -- from the capstone triangle, or from a
    previous frame -- and this picks the dihedral permutation that matches.
    """
    c = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    ref = np.asarray(reference, dtype=np.float64).reshape(4, 2)
    best, best_cost = c, np.inf
    for flip in (False, True):
        base = c[::-1] if flip else c
        for r in range(4):
            cand = np.roll(base, r, axis=0)
            cost = float(np.linalg.norm(cand - ref, axis=1).sum())
            if cost < best_cost:
                best, best_cost = cand, cost
    return best
