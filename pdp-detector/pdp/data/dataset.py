"""Target encoding and the training dataset.

Encoding convention (must stay locked to `model.decode`):

    cell coordinate  c = p / stride          for an input-pixel position p
    positive cell    k = round(c)            the cell the argmax will land on
    offset target    o = c - k               in [-0.5, 0.5]
    decode           p_hat = (k + o_hat) * stride

Using `round` rather than `floor` is deliberate.  The Gaussian splat is
centred at the continuous `c`, so its maximum over integer cells is at
`round(c)`; training the offset at `floor(c)` would put the regression target
on a cell the decoder frequently does not select, and the error shows up as a
bimodal offset distribution that no amount of training fixes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np


@dataclass
class TargetEncoder:
    stride: int = 4
    out_h: int = 30
    out_w: int = 30
    sigma: float = 1.0
    offset_radius: int = 0     # 0 = supervise offsets on the peak cell only
    n_corners: int = 0         # 4 to also encode the capstone block corners
    corner_scale: float = 4.0  # corner targets are divided by this many cells

    @classmethod
    def for_model(cls, cfg, sigma: float = 1.0) -> "TargetEncoder":
        """Derive the encoding from a model config.

        The encoder and the decoder have to agree on stride and grid size, and
        nothing checks that at runtime -- a stride-8 model trained against a
        stride-4 encoder simply learns targets wrong by a factor of two and
        still reports a perfectly plausible loss.  Deriving both from one
        config is the only thing that stays correct when a preset changes the
        downscale.
        """
        fh, fw = cfg.feature_hw
        return cls(stride=cfg.downscale, out_h=fh, out_w=fw, sigma=sigma,
                   n_corners=4 if getattr(cfg, "predict_corners", False) else 0)

    def encode(self, centers: np.ndarray, corners: np.ndarray | None = None
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """centers (K,2) in input pixels -> (heatmap, offsets, offset_mask).

        heatmap     (1, H, W) float32, Gaussian peaks at 1.0
        offsets     (2 + 2*n_corners, H, W) float32
        offset_mask (1, H, W) float32, 1 where the offset loss applies

        `corners` is (K, 4, 2) in input pixels, required when `n_corners` is
        set.  Corner targets are stored relative to the capstone CENTRE, not
        to the cell: the corner head then learns the block's shape only, does
        not have to re-learn the centre's sub-cell position, and an error in
        the centre does not double-count into all four corners.
        """
        nc = int(self.n_corners)
        hm = np.zeros((1, self.out_h, self.out_w), dtype=np.float32)
        off = np.zeros((2 + 2 * nc, self.out_h, self.out_w), dtype=np.float32)
        mask = np.zeros((1, self.out_h, self.out_w), dtype=np.float32)
        if nc and corners is not None:
            corners = np.asarray(corners, dtype=np.float64).reshape(-1, nc, 2)

        ys, xs = np.mgrid[0:self.out_h, 0:self.out_w].astype(np.float32)
        two_s2 = 2.0 * self.sigma * self.sigma

        for ci, (cx, cy) in enumerate(
                np.asarray(centers, dtype=np.float64).reshape(-1, 2)):
            fx, fy = cx / self.stride, cy / self.stride
            kx, ky = int(round(fx)), int(round(fy))
            if not (0 <= kx < self.out_w and 0 <= ky < self.out_h):
                continue  # centre outside the frame: no supervision available

            # The splat is centred on the integer positive cell, NOT on the
            # continuous position.  Penalty-reduced focal loss identifies
            # positives by an exact target of 1.0, and a splat centred at `fx`
            # peaks at exp(-d^2/2s^2) < 1 for every integer cell -- which
            # leaves the heatmap with no positives at all and a loss that only
            # ever pushes toward background.  Sub-cell position is the offset
            # head's job; the heatmap's job is only to say which cell.
            #
            # Peaks accumulate by max, not sum: two nearby capstones must not
            # build a single brighter blob between them.
            g = np.exp(-(((xs - kx) ** 2 + (ys - ky) ** 2) / two_s2))
            np.maximum(hm[0], g, out=hm[0])

            r = max(0, int(self.offset_radius))
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    x, y = kx + dx, ky + dy
                    if 0 <= x < self.out_w and 0 <= y < self.out_h:
                        off[0, y, x] = fx - x
                        off[1, y, x] = fy - y
                        if nc and corners is not None and ci < len(corners):
                            # Divide by a nominal radius so corner targets land
                            # in roughly the same numeric range as the centre
                            # offset.  Down-weighting the loss instead starves
                            # the head into predicting a fraction of the true
                            # radius; rescaling the target leaves the gradient
                            # intact.  decode.CORNER_SCALE must match.
                            rel = ((corners[ci] - np.array([cx, cy]))
                                   / (self.stride * self.corner_scale))
                            off[2:2 + 2 * nc, y, x] = rel.reshape(-1)
                        mask[0, y, x] = 1.0
        return hm, off, mask


@dataclass
class SampleSpec:
    """One training item before augmentation."""
    kind: str                       # "real" | "synthetic" | "negative"
    image: np.ndarray | None = None       # (H,W) float [0,1], for real/negative
    homography: np.ndarray | None = None  # module -> image, for real
    version: int = 0
    centers: np.ndarray | None = None     # (3,2) fallback if no homography
    weight: float = 1.0
    group: str = ""
    code_id: str = ""               # split hygiene; empty for generated data
    session: str = ""


class PDPDataset:
    """Produces (image, heatmap, offsets, mask) tensors.

    Deliberately not a `torch.utils.data.Dataset` subclass at import time so
    the encoding logic stays importable and testable without torch; `as_torch`
    wraps it when torch is present.
    """

    def __init__(self, specs: Sequence[SampleSpec], encoder: TargetEncoder,
                 out_w: int = 120, out_h: int = 120,
                 augment: bool = True, severity: float = 1.0,
                 seed: int = 0,
                 synth_factory: Callable | None = None,
                 degrade_cfg=None, augment_cfg=None,
                 epoch_len: int | None = None):
        self.specs = list(specs)
        self.encoder = encoder
        self.out_w, self.out_h = out_w, out_h
        self.augment = augment
        self.severity = float(severity)
        self.seed = int(seed)
        self.synth_factory = synth_factory
        self.degrade_cfg = degrade_cfg
        self.augment_cfg = augment_cfg
        self.epoch_len = epoch_len or len(self.specs)
        self._last_corners: np.ndarray | None = None

        # Precompute a cumulative distribution once.  `rng.choice(n, p=...)`
        # rebuilds the CDF on every call, which is O(n) per sample -- and the
        # plan calls for a 50-100k synthetic corpus, so that cost lands on
        # every item the dataloader produces.
        w = np.array([max(0.0, s.weight) for s in self.specs], dtype=np.float64)
        total = w.sum()
        self._cdf = np.cumsum(w) / total if total > 0 else None

    def __len__(self) -> int:
        return self.epoch_len

    def set_severity(self, severity: float) -> None:
        self.severity = float(np.clip(severity, 0.0, 1.0))

    def _rng(self, idx: int) -> np.random.Generator:
        # Per-item seeding: reproducible, and safe across dataloader workers.
        return np.random.default_rng((self.seed * 1_000_003 + idx) & 0xFFFFFFFF)

    def _pick(self, rng: np.random.Generator) -> SampleSpec:
        if self._cdf is None:
            return self.specs[int(rng.integers(0, len(self.specs)))]
        i = int(np.searchsorted(self._cdf, rng.random(), side="right"))
        return self.specs[min(i, len(self.specs) - 1)]

    def corners_from_pose(self, homography, version) -> np.ndarray | None:
        """Capstone block corners in image pixels, from the sample's pose.

        Exact by construction -- the same homography that placed the code
        places its corners -- so the corner head trains against ground truth
        with no estimation step in between.
        """
        if self.encoder.n_corners != 4 or homography is None or not version:
            return None
        from ..geometry import apply_h, capstone_corners_module

        mods = capstone_corners_module(int(version))
        return apply_h(np.asarray(homography),
                       mods.reshape(-1, 2)).reshape(3, 4, 2)

    def build(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (image (H,W) float, centers (K,2)) after augmentation."""
        from ..datagen.augment import random_rewarp, resize_with_labels
        from ..datagen.degrade import degrade

        rng = self._rng(idx)
        spec = self._pick(rng)

        corners = None
        if spec.kind == "synthetic" and self.synth_factory is not None:
            s = self.synth_factory(rng, self.out_w, self.out_h)
            img, centers, module_px = s.image, s.centers, s.module_px
            corners = self.corners_from_pose(s.homography, s.version)
        elif spec.kind == "negative":
            img = np.asarray(spec.image, dtype=np.float64)
            if img.shape != (self.out_h, self.out_w):
                img, _ = resize_with_labels(img, np.zeros((0, 2)),
                                            self.out_w, self.out_h)
            centers = np.zeros((0, 2), dtype=np.float64)
            module_px = 3.0
        else:
            img = np.asarray(spec.image, dtype=np.float64)
            if self.augment and spec.homography is not None and spec.version:
                img, centers, h, _ = random_rewarp(
                    img, spec.homography, spec.version, rng,
                    self.out_w, self.out_h, self.augment_cfg)
                from ..geometry import module_px_size

                module_px = module_px_size(h, spec.version)
                corners = self.corners_from_pose(h, spec.version)
            else:
                centers = np.asarray(spec.centers, dtype=np.float64).reshape(-1, 2)
                img, centers = resize_with_labels(img, centers,
                                                  self.out_w, self.out_h)
                module_px = 3.0

        if self.augment and self.severity > 0.0:
            # Degradation runs at production resolution, after the geometry is
            # final, so every blur radius and noise sigma is in target pixels.
            img = degrade(img, rng, self.degrade_cfg, self.severity,
                          centers if len(centers) else None, module_px)
        self._last_corners = corners
        return img, centers

    def __getitem__(self, idx: int):
        img, centers = self.build(idx)
        hm, off, mask = self.encoder.encode(centers, self._last_corners)
        x = np.asarray(img, dtype=np.float32)[None, ...]
        return x, hm, off, mask


def as_torch(ds: PDPDataset):
    """Wrap a PDPDataset as a torch Dataset yielding tensors."""
    import torch
    from torch.utils.data import Dataset

    class _T(Dataset):
        def __len__(self):
            return len(ds)

        def __getitem__(self, i):
            x, hm, off, mask = ds[i]
            return (torch.from_numpy(x), torch.from_numpy(hm),
                    torch.from_numpy(off), torch.from_numpy(mask))

    return _T()
