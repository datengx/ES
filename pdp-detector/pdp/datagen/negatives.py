"""Procedural negatives corpus (plan phase 6).

The false-positive bar is under 0.01 per frame, and you cannot measure that
against blank walls.  Everything here is chosen because it produces the
specific structure a finder-pattern detector is built to fire on: concentric
dark rings, hard 1:1:3:1:1-like run-length ratios, or dense high-frequency
edges.  A model that scores well on random photographs and badly here has
learned "texture", not "capstone".

`concentric_squares` is the adversarial case worth watching: it is a literal
finder pattern with the wrong ring ratios, and separating it from a real
capstone is exactly what the receptive field has to be large enough to do.
"""

from __future__ import annotations

import numpy as np

KINDS = (
    "datamatrix", "checkerboard", "concentric_squares", "concentric_rings",
    "grille", "dense_text", "logo_blobs", "barcode_1d", "grid_frame",
)


def _blank(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    return np.full((h, w), float(rng.uniform(0.7, 1.0)))


def datamatrix(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Solid-L plus dashed-L finder, i.e. the other symbology on the line."""
    img = _blank(h, w, rng)
    n = int(rng.integers(10, 22))
    mod = max(2, int(min(h, w) * rng.uniform(0.4, 0.85) / n))
    x0 = int(rng.integers(0, max(1, w - n * mod)))
    y0 = int(rng.integers(0, max(1, h - n * mod)))
    dark = float(rng.uniform(0.0, 0.25))
    cells = rng.random((n, n)) < 0.5
    cells[:, 0] = True                      # solid left
    cells[-1, :] = True                     # solid bottom
    cells[0, ::2] = True; cells[0, 1::2] = False    # dashed top
    cells[::2, -1] = True; cells[1::2, -1] = False  # dashed right
    for r in range(n):
        for c in range(n):
            if cells[r, c]:
                img[y0 + r * mod:y0 + (r + 1) * mod,
                    x0 + c * mod:x0 + (c + 1) * mod] = dark
    return img


def checkerboard(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    img = _blank(h, w, rng)
    m = int(rng.integers(2, 12))
    ys, xs = np.mgrid[0:h, 0:w]
    img[((ys // m) + (xs // m)) % 2 == 0] = float(rng.uniform(0.0, 0.3))
    return img


def concentric_squares(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Nested squares with deliberately wrong ring ratios: the hard negative."""
    img = _blank(h, w, rng)
    for _ in range(int(rng.integers(1, 4))):
        size = int(rng.integers(12, max(14, min(h, w) // 2)))
        cx = int(rng.integers(size, max(size + 1, w - size)))
        cy = int(rng.integers(size, max(size + 1, h - size)))
        dark = float(rng.uniform(0.0, 0.25))
        light = float(rng.uniform(0.75, 1.0))
        n_rings = int(rng.integers(2, 5))
        radii = np.sort(rng.uniform(0.15, 1.0, size=n_rings))[::-1] * size / 2
        for i, r in enumerate(radii):
            r = int(max(1, r))
            val = dark if i % 2 == 0 else light
            img[max(0, cy - r):cy + r, max(0, cx - r):cx + r] = val
    return img


def concentric_rings(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    img = _blank(h, w, rng)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    for _ in range(int(rng.integers(1, 3))):
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        period = rng.uniform(3.0, 10.0)
        r = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
        img = np.where(((r / period).astype(int) % 2) == 0,
                       float(rng.uniform(0.0, 0.3)), img)
    return img


def grille(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Window frames, vents, louvres: strong periodic bars."""
    img = _blank(h, w, rng)
    period = int(rng.integers(3, 14))
    width = max(1, int(period * rng.uniform(0.25, 0.6)))
    dark = float(rng.uniform(0.0, 0.35))
    ang = rng.uniform(0, np.pi)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    proj = xs * np.cos(ang) + ys * np.sin(ang)
    img[np.mod(proj, period) < width] = dark
    if rng.random() < 0.4:                 # crossed grille
        proj2 = xs * np.cos(ang + np.pi / 2) + ys * np.sin(ang + np.pi / 2)
        img[np.mod(proj2, period) < width] = dark
    return img


def dense_text(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    img = _blank(h, w, rng)
    line_h = int(rng.integers(4, 11))
    dark = float(rng.uniform(0.0, 0.3))
    y = int(rng.integers(0, line_h))
    while y < h - 2:
        x = int(rng.integers(0, 8))
        while x < w - 2:
            ww = int(rng.integers(2, 7))
            if rng.random() < 0.8:
                img[y:y + max(1, line_h - 2), x:x + ww] = dark
            x += ww + int(rng.integers(1, 3))
        y += line_h + int(rng.integers(1, 3))
    return img


def logo_blobs(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    import cv2

    img = _blank(h, w, rng).astype(np.float32)
    for _ in range(int(rng.integers(2, 8))):
        dark = float(rng.uniform(0.0, 0.4))
        c = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        if rng.random() < 0.5:
            cv2.circle(img, c, int(rng.integers(3, 25)), dark, -1)
        else:
            pts = (rng.integers(0, min(h, w), size=(int(rng.integers(3, 7)), 2))
                   + np.array(c) - min(h, w) // 2)
            cv2.fillPoly(img, [np.clip(pts, 0, min(h, w) - 1).astype(np.int32)], dark)
    return img.astype(np.float64)


def barcode_1d(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    img = _blank(h, w, rng)
    dark = float(rng.uniform(0.0, 0.25))
    x = int(rng.integers(0, 10))
    y0 = int(rng.integers(0, h // 2))
    y1 = int(rng.integers(y0 + h // 4, h))
    while x < w - 1:
        bw = int(rng.integers(1, 6))
        if rng.random() < 0.5:
            img[y0:y1, x:x + bw] = dark
        x += bw
    return img


def grid_frame(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    img = _blank(h, w, rng)
    dark = float(rng.uniform(0.0, 0.3))
    t = int(rng.integers(1, 4))
    step = int(rng.integers(8, 30))
    for y in range(int(rng.integers(0, step)), h, step):
        img[y:y + t, :] = dark
    for x in range(int(rng.integers(0, step)), w, step):
        img[:, x:x + t] = dark
    return img


_FN = {
    "datamatrix": datamatrix, "checkerboard": checkerboard,
    "concentric_squares": concentric_squares, "concentric_rings": concentric_rings,
    "grille": grille, "dense_text": dense_text, "logo_blobs": logo_blobs,
    "barcode_1d": barcode_1d, "grid_frame": grid_frame,
}


def make_negative(rng: np.random.Generator, h: int = 120, w: int = 120,
                  kind: str | None = None, degrade_cfg=None,
                  severity: float = 0.6) -> tuple[np.ndarray, str]:
    """One negative frame, degraded like a real capture."""
    kind = kind or str(rng.choice(list(KINDS)))
    img = _FN[kind](h, w, rng)

    if severity > 0.0:
        from .degrade import degrade

        # Negatives go through the same sensor chain as positives.  A negatives
        # corpus that is sharper than the training positives measures the wrong
        # thing: blur is what turns unrelated structure into ring-like blobs.
        img = degrade(img, rng, degrade_cfg, severity, None, 3.0)
    return np.clip(img, 0.0, 1.0), kind
