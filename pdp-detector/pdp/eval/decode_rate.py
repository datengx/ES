"""End-to-end decode rate: do the predicted centres actually enable a decode?

The plan's evaluation table ends with "end-to-end decode rate -- the only
number that ultimately matters", and it is the one metric that cannot be
gamed.  Recall @ 2 px and centre RMSE are proxies; this is the thing they are
proxies *for*.

Method: the three PDP centres alone determine an affine map from module space
to the image (three non-collinear correspondences, three unknowns per axis).
Applying its inverse rectifies the symbol to an axis-aligned, generously
upscaled canonical view, which is then handed to a real decoder.  If it
decodes, the predicted centres were good enough to sample the grid -- which is
precisely the question.

Two things this deliberately does not do:

* It does not estimate the version.  Rectification is driven only by the three
  centres, and the decoder recovers version itself, so a wrong version guess
  cannot corrupt the measurement.
* It does not model perspective.  Three points give an affine, not a
  homography, so a steeply tilted code carries residual perspective into the
  rectified view.  That is a real limitation and it makes this metric
  *conservative* at high tilt: a failure here may be the missing fourth
  correspondence rather than a bad centre.  Read it as a lower bound.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry import homography_from_points

# Canonical rectified layout, in pixels.  The margin has to clear the quiet
# zone (4 modules) plus the 3.5 modules from a capstone centre to the symbol
# edge; at the scale below that is comfortably covered.
CANON_SIZE = 512
CANON_MARGIN = 96


def canonical_targets(size: int = CANON_SIZE,
                      margin: int = CANON_MARGIN) -> np.ndarray:
    """Where TL, TR, BL land in the rectified view."""
    return np.array([
        [margin, margin],
        [size - margin, margin],
        [margin, size - margin],
    ], dtype=np.float64)


def rectify(image: np.ndarray, centers: np.ndarray, size: int = CANON_SIZE,
            margin: int = CANON_MARGIN) -> np.ndarray | None:
    """Rectify using the affine implied by three PDP centres.

    Returns None if the centres are degenerate (collinear or coincident),
    which is itself a meaningful outcome -- a detector that emits three
    collinear points has not found a code.
    """
    import cv2

    c = np.asarray(centers, dtype=np.float64).reshape(-1, 2)
    if c.shape[0] != 3 or not np.isfinite(c).all():
        return None

    # Reject degenerate triangles: the affine solve would be ill-conditioned
    # and the rectified view meaningless.
    v1, v2 = c[1] - c[0], c[2] - c[0]
    area = abs(float(v1[0] * v2[1] - v1[1] * v2[0]))
    if area < 16.0:
        return None

    dst = canonical_targets(size, margin)
    m = cv2.getAffineTransform(c.astype(np.float32), dst.astype(np.float32))

    img = np.asarray(image, dtype=np.float32)
    if img.max() <= 1.0 + 1e-6:
        img = img * 255.0
    # INTER_CUBIC: the rectification upscales heavily (a 3 px module becomes
    # ~40 px), and bilinear upscaling of a small module grid loses the sharp
    # transitions the decoder's run-length analysis depends on.
    out = cv2.warpAffine(img, m, (size, size), flags=cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=255.0)
    return np.clip(out, 0, 255).astype(np.uint8)


@dataclass
class DecodeResult:
    decoded: bool
    payload: bytes = b""
    reason: str = ""


def try_decode(image: np.ndarray, centers: np.ndarray,
               backends=None, size: int = CANON_SIZE,
               margin: int = CANON_MARGIN) -> DecodeResult:
    """Rectify by the predicted centres, then attempt a real decode."""
    from ..labeler.backends import available_backends

    rect = rectify(image, centers, size, margin)
    if rect is None:
        return DecodeResult(False, reason="degenerate_centers")

    backends = backends if backends is not None else available_backends()
    for b in backends:
        dets = b.detect(rect)
        if dets:
            return DecodeResult(True, dets[0].payload, b.name)
    return DecodeResult(False, reason="no_decode")


def decode_rate(images, predictions, backends=None, expected=None) -> dict:
    """Fraction of frames whose predicted centres support a decode.

    `expected`, if given, holds the expected payload per frame; a decode whose
    payload disagrees is counted as wrong rather than as a success, which
    catches the case where rectification happened to expose a *different* code
    in the scene.
    """
    from ..labeler.backends import available_backends

    backends = backends if backends is not None else available_backends()
    n = ok = mismatched = degenerate = 0
    for i, (img, pred) in enumerate(zip(images, predictions)):
        n += 1
        r = try_decode(img, pred, backends)
        if not r.decoded:
            degenerate += int(r.reason == "degenerate_centers")
            continue
        if expected is not None and expected[i] is not None \
                and r.payload != expected[i]:
            mismatched += 1
            continue
        ok += 1
    return {
        "frames": n,
        "decode_rate": ok / max(1, n),
        "decoded": ok,
        "payload_mismatch": mismatched,
        "degenerate_centers": degenerate,
    }


def sensitivity_curve(images, true_centers, noise_px, backends=None,
                      seed: int = 0, expected=None) -> list[dict]:
    """Decode rate as a function of centre error.

    This is the experiment that justifies -- or refutes -- the 2 px recall
    bar.  Perturb known-good centres by a controlled amount and watch where
    decoding falls over; the knee is the accuracy the detector actually has to
    hit, and it is a property of your optics and code sizes, not a constant.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for s in noise_px:
        preds = []
        for c in true_centers:
            c = np.asarray(c, dtype=np.float64)
            preds.append(c + rng.normal(0.0, float(s), size=c.shape)
                         if s > 0 else c)
        row = {"noise_px": float(s)}
        row.update(decode_rate(images, preds, backends, expected))
        rows.append(row)
    return rows
