"""QR geometry: module-space <-> image-space, homography estimation, PDP roles.

Module space is the QR code's own coordinate system: module (0,0) is the
top-left corner *corner* of the top-left module, so the centre of module
(col,row) sits at (col+0.5, row+0.5).  A version-V code has

    N = 17 + 4V

modules per side.  The three Position Detection Patterns (finder patterns,
"capstones") are 7x7 module blocks pinned to three corners, so their centres
are at module coordinates:

    TL = (3.5,     3.5)
    TR = (N - 3.5, 3.5)
    BL = (3.5,     N - 3.5)

The bottom-right corner deliberately has no PDP -- that asymmetry is what
makes orientation recoverable, and we exploit it in `canonicalize_quad`.

Pixel coordinate convention
---------------------------
Integer image coordinates land on pixel *centres*: the value stored at
``img[r, c]`` is the sample at continuous position ``(x, y) = (c, r)``, and an
HxW image spans ``[-0.5, W-0.5] x [-0.5, H-0.5]``.  This matches OpenCV's
remap/warp convention and PyTorch's ``align_corners=True`` grids, so labels
produced here drop straight into training without a half-pixel fudge.

Every coordinate in this project -- label centres, rendered ground truth,
heatmap decoding -- uses it.  A renderer that places module ``(col,row)`` over
the half-open pixel span ``[col*s, (col+1)*s)`` therefore has that module's
centre at ``(col + 0.5) * s - 0.5``.  Getting this wrong costs a uniform
0.5 px in each axis, which is a third of the entire precision budget.
"""

from __future__ import annotations

import numpy as np

# Half-extent (in modules, measured from the capstone centre) of each ring of
# the 7x7 finder pattern.  dark 7x7 -> white 5x5 -> dark 3x3.
RING_OUTER_DARK = (2.5, 3.5)
RING_WHITE = (1.5, 2.5)
RING_INNER_DARK = (0.0, 1.5)

PDP_ROLES = ("TL", "TR", "BL")


def grid_size(version: int) -> int:
    """Modules per side for a QR version (1..40)."""
    if not 1 <= version <= 40:
        raise ValueError(f"QR version out of range: {version}")
    return 17 + 4 * version


def version_from_grid(n: int) -> int:
    if n < 21 or (n - 17) % 4:
        raise ValueError(f"not a valid QR grid size: {n}")
    return (n - 17) // 4


def pdp_centers_module(version: int) -> np.ndarray:
    """PDP centres in module coordinates, ordered TL, TR, BL.  (3,2) float64."""
    n = float(grid_size(version))
    return np.array(
        [[3.5, 3.5], [n - 3.5, 3.5], [3.5, n - 3.5]],
        dtype=np.float64,
    )


def capstone_corners_module(version: int) -> np.ndarray:
    """Outer corners of the three 7x7 finder blocks, module coords, (3,4,2).

    Ordered per capstone as the block's own (u,v), (u+7,v), (u+7,v+7),
    (u,v+7) -- i.e. in MODULE space, not image space.  That ordering is the
    whole point: it is what makes each predicted corner a correspondence with
    a known module coordinate, and therefore usable in a homography fit.

    Three capstone centres give only 6 equations for a homography's 8 degrees
    of freedom, so centres alone determine an affine and leave perspective
    unconstrained.  These 12 points span the symbol and over-determine it.
    """
    n = float(grid_size(version))
    out = []
    for u, v in ((0.0, 0.0), (n - 7.0, 0.0), (0.0, n - 7.0)):
        out.append([[u, v], [u + 7.0, v], [u + 7.0, v + 7.0], [u, v + 7.0]])
    return np.asarray(out, dtype=np.float64)


def code_quad_module(version: int) -> np.ndarray:
    """Outer corners of the symbol (excluding quiet zone), TL,TR,BR,BL."""
    n = float(grid_size(version))
    return np.array([[0.0, 0.0], [n, 0.0], [n, n], [0.0, n]], dtype=np.float64)


# --------------------------------------------------------------------------
# Homography
# --------------------------------------------------------------------------


def _normalize_points(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hartley normalisation: centroid at origin, mean distance sqrt(2)."""
    c = pts.mean(axis=0)
    d = np.sqrt(((pts - c) ** 2).sum(axis=1)).mean()
    s = np.sqrt(2.0) / d if d > 1e-12 else 1.0
    t = np.array([[s, 0.0, -s * c[0]], [0.0, s, -s * c[1]], [0.0, 0.0, 1.0]])
    return t, (pts - c) * s


def homography_from_points(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares homography mapping `src` -> `dst` (>=4 correspondences).

    Plain normalised DLT.  Kept dependency-free (numpy only) so that the
    geometry layer is testable without OpenCV and so the exact same code path
    is used by the labeler, the synthetic renderer and the augmenter.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.shape[0] < 4 or src.shape[1] != 2:
        raise ValueError(f"bad correspondence shapes: {src.shape} {dst.shape}")

    ts, sn = _normalize_points(src)
    td, dn = _normalize_points(dst)

    n = sn.shape[0]
    a = np.zeros((2 * n, 9), dtype=np.float64)
    for i in range(n):
        x, y = sn[i]
        u, v = dn[i]
        a[2 * i] = [-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u]
        a[2 * i + 1] = [0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v]

    _, _, vt = np.linalg.svd(a)
    hn = vt[-1].reshape(3, 3)
    h = np.linalg.inv(td) @ hn @ ts
    if abs(h[2, 2]) > 1e-12:
        h = h / h[2, 2]
    return h


def apply_h(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a 3x3 homography to (...,2) points.  Returns the same shape."""
    pts = np.asarray(pts, dtype=np.float64)
    flat = pts.reshape(-1, 2)
    hom = np.concatenate([flat, np.ones((flat.shape[0], 1))], axis=1)
    out = hom @ np.asarray(h, dtype=np.float64).T
    w = out[:, 2:3]
    w = np.where(np.abs(w) < 1e-12, 1e-12, w)
    return (out[:, :2] / w).reshape(pts.shape)


def invert_h(h: np.ndarray) -> np.ndarray:
    hi = np.linalg.inv(np.asarray(h, dtype=np.float64))
    if abs(hi[2, 2]) > 1e-12:
        hi = hi / hi[2, 2]
    return hi


def module_px_size(h: np.ndarray, version: int) -> float:
    """Mean image-space edge length of one module, from the symbol quad."""
    n = grid_size(version)
    quad = apply_h(h, code_quad_module(version))
    edges = [
        np.linalg.norm(quad[(i + 1) % 4] - quad[i]) for i in range(4)
    ]
    return float(np.mean(edges) / n)


# --------------------------------------------------------------------------
# Orientation recovery
# --------------------------------------------------------------------------


def _sample_bilinear(img: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Bilinear sample a 2-D float image at (...,2) xy points.  Edge-clamped."""
    h, w = img.shape[:2]
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    x = np.clip(p[:, 0], 0.0, w - 1.0)
    y = np.clip(p[:, 1], 0.0, h - 1.0)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (x - x0)[:, None] if img.ndim == 3 else (x - x0)
    fy = (y - y0)[:, None] if img.ndim == 3 else (y - y0)
    v = (
        img[y0, x0] * (1 - fx) * (1 - fy)
        + img[y0, x1] * fx * (1 - fy)
        + img[y1, x0] * (1 - fx) * fy
        + img[y1, x1] * fx * fy
    )
    return v.reshape(np.asarray(pts).shape[:-1] + img.shape[2:])


def _ring_means(gray: np.ndarray, h: np.ndarray, centre_mod: np.ndarray,
                samples: int = 5) -> tuple[float, float, float]:
    """Mean image intensity over the three rings of a putative capstone.

    Sampling is done in module space (so it is scale/pose invariant) and
    pushed through the homography, which is what makes this a cheap but
    genuinely structural test rather than a pixel heuristic.

    `samples` per module is deliberately low: this feeds a 4-way orientation
    vote whose margin between right and wrong is large (a real capstone scores
    ~+0.7, background ~0), so it needs far less resolution than the sub-pixel
    refinement does.
    """
    lin = np.linspace(-3.5 + 0.5 / samples, 3.5 - 0.5 / samples, 7 * samples)
    gx, gy = np.meshgrid(lin, lin)
    half = np.maximum(np.abs(gx), np.abs(gy))
    mod = np.stack([gx + centre_mod[0], gy + centre_mod[1]], axis=-1)
    vals = _sample_bilinear(gray, apply_h(h, mod))

    def band(lo, hi):
        m = (half >= lo) & (half < hi)
        return float(vals[m].mean()) if m.any() else 0.5

    return band(*RING_INNER_DARK), band(*RING_WHITE), band(*RING_OUTER_DARK)


def finder_score(gray: np.ndarray, h: np.ndarray, centre_mod: np.ndarray) -> float:
    """How much does the patch at `centre_mod` look like a finder pattern?

    Returns (white ring) - (mean of the two dark rings) on a 0..1 intensity
    image; ~+0.7 for a clean capstone, ~0 for flat background, negative for
    inverted structure.
    """
    inner, white, outer = _ring_means(gray, h, centre_mod)
    return float(white - 0.5 * (inner + outer))


def canonicalize_quad(gray: np.ndarray, quad: np.ndarray, version: int
                      ) -> tuple[np.ndarray, float]:
    """Rotate a symbol quad so that its first corner is the true top-left.

    `quad` is 4 image-space points in consistent winding order (either sense)
    bounding the symbol.  We try all four cyclic rotations, build the
    module->image homography for each, and score it by how strongly the three
    PDP sites look like finder patterns *and* how strongly the fourth corner
    does not.  Orientation is therefore recovered from image evidence rather
    than trusted from the decoder's point ordering, which differs per backend.

    Returns (rotated_quad, score).
    """
    quad = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    ref = code_quad_module(version)
    n = float(grid_size(version))
    br_mod = np.array([n - 3.5, n - 3.5])

    best, best_score = quad, -np.inf
    for k in range(4):
        cand = np.roll(quad, -k, axis=0)
        h = homography_from_points(ref, cand)
        pdp = pdp_centers_module(version)
        s = sum(finder_score(gray, h, c) for c in pdp) / 3.0
        s -= max(0.0, finder_score(gray, h, br_mod))  # penalise a 4th finder
        if s > best_score:
            best, best_score = cand, s
    return best, float(best_score)


def homography_from_quad(quad: np.ndarray, version: int) -> np.ndarray:
    """Module-space -> image-space homography from a canonicalized quad."""
    return homography_from_points(code_quad_module(version), quad)
