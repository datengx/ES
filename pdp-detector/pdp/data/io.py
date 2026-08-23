"""Bringing images and label geometry into the same coordinate space.

**The invariant:** a `LabelRecord`'s geometry -- centres, corners, homography
-- lives in `src_w x src_h` pixel space, and nothing else.  Any consumer that
loads the image at a different size *must* transform one to match the other.
Skipping that step does not fail loudly; it silently produces labels that are
uniformly wrong by a scale factor, and every metric downstream still computes.

The transform itself is a similarity, but not the naive one.  Under the
pixel-centre convention (integer coordinates on pixel centres, matching
OpenCV's resize and warp), rescaling a `W1 x H1` grid to `W2 x H2` maps

    x2 = (x1 + 0.5) * (W2 / W1) - 0.5

and *not* `x1 * (W2 / W1)`.  The two differ by `0.5 * (s - 1)`, which for a
4.4x downscale is 0.39 px -- larger than the entire label-noise budget the
whole refinement stage exists to protect.  Verified against `cv2.resize`
directly in `tests/test_data.py::test_scale_matrix_matches_cv2_resize`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..schema import LabelRecord


def scale_matrix(src_w: int, src_h: int, dst_w: int, dst_h: int) -> np.ndarray:
    """3x3 similarity mapping src pixel space to dst, pixel-centre convention."""
    sx = dst_w / float(src_w)
    sy = dst_h / float(src_h)
    return np.array([
        [sx, 0.0, 0.5 * sx - 0.5],
        [0.0, sy, 0.5 * sy - 0.5],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def load_gray(path: str | Path) -> np.ndarray | None:
    """Grayscale float image in [0,1], or None if unreadable."""
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    return img.astype(np.float64) / 255.0


def apply_matrix(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    hom = np.concatenate([p, np.ones((len(p), 1))], axis=1) @ np.asarray(m).T
    return hom[:, :2] / hom[:, 2:3]


def load_record_native(root: Path, rec: LabelRecord
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Load at the file's own resolution, lifting the record's geometry to it.

    Used for training, where the source image is often larger than the record's
    space (labels produced at capture resolution, then transported down with
    `--downscale`).  Re-warp augmentation resamples from this image, so keeping
    its native detail and scaling the *homography* up is strictly better than
    discarding pixels to match the record.

    Returns (image, homography, centers), all in the image's own pixel space.
    """
    img = load_gray(Path(root) / rec.image)
    if img is None:
        return None
    h, w = img.shape[:2]
    s = scale_matrix(rec.src_w, rec.src_h, w, h)
    homography = s @ np.asarray(rec.homography, dtype=np.float64)
    return img, homography, apply_matrix(s, np.asarray(rec.centers()))


def load_record_at(root: Path, rec: LabelRecord, size: tuple[int, int]
                   ) -> tuple[np.ndarray, np.ndarray] | None:
    """Load resized to `size` (w, h), with centres moved to match.

    Used for evaluation, where frames must arrive at the model's input size.
    """
    import cv2

    img = load_gray(Path(root) / rec.image)
    if img is None:
        return None
    out_w, out_h = size
    h, w = img.shape[:2]
    if (w, h) != (out_w, out_h):
        interp = cv2.INTER_AREA if (out_w < w or out_h < h) else cv2.INTER_LINEAR
        img = cv2.resize(img.astype(np.float32), (out_w, out_h),
                         interpolation=interp).astype(np.float64)
    # The source space is the *record's*, not the file's: the record is the
    # authority on what its own coordinates mean.
    s = scale_matrix(rec.src_w, rec.src_h, out_w, out_h)
    return img, apply_matrix(s, np.asarray(rec.centers()))
