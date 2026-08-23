"""Decoder backends for the labeling engine.

The decoder is the *labeling engine*, not the competition.  A clean
Reed-Solomon decode proves the sampling grid was geometrically correct, which
proves the capstone centres that produced it were correct -- so a successful
decode is a self-verifying label.  This module wraps each available decoder
behind one interface so the rest of the pipeline never cares which one ran.

Backends
--------
opencv    : cv2.QRCodeDetector, always available with opencv-python.
zxingcpp  : higher decode rate on hard frames; also reports the ECC level.
quirc     : optional native helper (see ../../labeler_native/README.md).
            Used when the `qr_label_quirc` binary is on PATH or pointed at by
            $PDP_QUIRC_BIN.  Absent by default; the pipeline degrades to the
            other two rather than failing.

Every backend returns image-space quads in the order TL, TR, BR, BL *as the
decoder understands them*; orientation is re-derived from image evidence in
`geometry.canonicalize_quad`, so a backend that disagrees about winding or
start corner cannot corrupt a label.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..geometry import version_from_grid


@dataclass
class Detection:
    """One decoded symbol, as reported by a backend."""
    quad: np.ndarray            # (4,2) float image-space corners
    payload: bytes
    version: int
    ecc_level: str              # "L" | "M" | "Q" | "H" | "?" 
    backend: str

    @property
    def payload_sha1(self) -> str:
        return hashlib.sha1(self.payload).hexdigest()


def _as_u8(gray: np.ndarray) -> np.ndarray:
    g = np.asarray(gray)
    if g.dtype == np.uint8:
        return g
    return np.clip(np.asarray(g, dtype=np.float64) * 255.0, 0, 255).astype(np.uint8)


class Backend:
    name = "base"

    def available(self) -> bool:
        return False

    def detect(self, gray: np.ndarray) -> list[Detection]:
        raise NotImplementedError


class OpenCVBackend(Backend):
    name = "opencv"

    def __init__(self) -> None:
        self._det = None

    def available(self) -> bool:
        try:
            import cv2  # noqa: F401
        except ImportError:
            return False
        return True

    def detect(self, gray: np.ndarray) -> list[Detection]:
        import cv2

        if self._det is None:
            self._det = cv2.QRCodeDetector()
        img = _as_u8(gray)
        try:
            ok, infos, pts, straight = self._det.detectAndDecodeMulti(img)
        except cv2.error:
            return []
        if not ok or pts is None:
            return []

        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 4, 2)
        straight = np.asarray(straight) if straight is not None else None
        out: list[Detection] = []
        for i, text in enumerate(infos):
            if not text:
                continue  # detected but not decoded -> not a label
            # straight_qrcode is the rectified symbol at 1 px per module, so
            # its side length *is* the grid size.
            version = 0
            if straight is not None and straight.ndim == 3 and i < straight.shape[0]:
                try:
                    version = version_from_grid(int(straight.shape[1]))
                except ValueError:
                    version = 0
            if version == 0:
                continue
            # cv2 reports the extreme dark pixel index rather than the module
            # edge, i.e. the quad is ~1 px small on the far side.  Expand it
            # about its own centroid to recover the true symbol boundary.
            q = pts[i]
            q = _expand_quad(q, 0.5)
            out.append(Detection(q, text.encode("utf-8", "surrogateescape"),
                                 version, "?", self.name))
        return out


def _expand_quad(quad: np.ndarray, px: float) -> np.ndarray:
    """Push each corner `px` pixels outward along the diagonal from centroid."""
    c = quad.mean(axis=0)
    d = quad - c
    n = np.linalg.norm(d, axis=1, keepdims=True)
    n = np.where(n < 1e-9, 1.0, n)
    return quad + d / n * px


class ZXingBackend(Backend):
    name = "zxingcpp"

    def available(self) -> bool:
        try:
            import zxingcpp  # noqa: F401
        except ImportError:
            return False
        return True

    def detect(self, gray: np.ndarray) -> list[Detection]:
        import zxingcpp

        img = _as_u8(gray)
        try:
            results = zxingcpp.read_barcodes(
                img, formats=zxingcpp.BarcodeFormat.QRCode
            )
        except Exception:  # noqa: BLE001 - backend robustness
            return []

        out: list[Detection] = []
        for r in results:
            if not r.valid or not r.bytes:
                continue
            extra = dict(getattr(r, "extra", {}) or {})
            try:
                version = int(extra.get("Version", 0))
            except (TypeError, ValueError):
                version = 0
            if not 1 <= version <= 40:
                continue
            p = r.position
            quad = np.array(
                [[p.top_left.x, p.top_left.y],
                 [p.top_right.x, p.top_right.y],
                 [p.bottom_right.x, p.bottom_right.y],
                 [p.bottom_left.x, p.bottom_left.y]],
                dtype=np.float64,
            )
            quad = _expand_quad(quad, 0.5)
            ecc = str(extra.get("ECLevel", getattr(r, "ec_level", "?")) or "?")
            out.append(Detection(quad, bytes(r.bytes), version, ecc, self.name))
        return out


class QuircBackend(Backend):
    """Optional native quirc helper.

    Expects a binary that reads a PGM on stdin (or a path argv) and writes one
    JSON object per decoded symbol to stdout, with keys `quad` (4x2),
    `payload_hex`, `version`, `ecc`.  See labeler_native/README.md for the
    patch that exposes quirc's internal `quirc_capstone` data.
    """

    name = "quirc"

    def __init__(self, binary: str | None = None) -> None:
        self.binary = binary or os.environ.get("PDP_QUIRC_BIN") or "qr_label_quirc"

    def available(self) -> bool:
        return shutil.which(self.binary) is not None

    def detect(self, gray: np.ndarray) -> list[Detection]:
        if not self.available():
            return []
        img = _as_u8(gray)
        header = f"P5\n{img.shape[1]} {img.shape[0]}\n255\n".encode()
        try:
            proc = subprocess.run(
                [self.binary, "-"], input=header + img.tobytes(),
                capture_output=True, timeout=30, check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return []
        out: list[Detection] = []
        for line in proc.stdout.decode("utf-8", "replace").splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                d = json.loads(line)
                quad = np.asarray(d["quad"], dtype=np.float64).reshape(4, 2)
                out.append(Detection(quad, bytes.fromhex(d["payload_hex"]),
                                     int(d["version"]), str(d.get("ecc", "?")),
                                     self.name))
            except Exception:  # noqa: BLE001
                continue
        return out


_REGISTRY: dict[str, type[Backend]] = {
    "opencv": OpenCVBackend,
    "zxingcpp": ZXingBackend,
    "quirc": QuircBackend,
}


def get_backend(name: str) -> Backend:
    if name not in _REGISTRY:
        raise KeyError(f"unknown backend {name!r}; have {sorted(_REGISTRY)}")
    return _REGISTRY[name]()


def available_backends(names: Sequence[str] | None = None) -> list[Backend]:
    names = list(_REGISTRY) if names is None else list(names)
    return [b for b in (get_backend(n) for n in names) if b.available()]
