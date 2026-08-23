"""Photometric degradations (plan phase 3).

These leave the labels untouched -- geometry is handled by the renderer and
the augmenter -- so everything here is a pure image -> image function.

Two rules the plan is emphatic about, and both are load-bearing:

* **Downsample first, then degrade.**  Blur radii, motion lengths and noise
  sigmas are all expressed in *target-resolution* pixels.  Degrading at source
  resolution and then downsampling silently divides every radius by the
  scale factor, so a 4 px defocus becomes a 1 px defocus and the model never
  sees the regime where the 1:1:3:1:1 run-length signature smears out --
  which is precisely the regime the classical detector fails in.
* **Ordering follows the physical chain.**  Print/damage defects live on the
  object, optics (defocus, motion, glare, vignetting) come next, then the
  sensor's response curve, and photon/read noise and ADC quantisation land
  last.  Applying noise before blur would let the blur average the noise away
  and produce frames far cleaner than anything the sensor can deliver.

Every operator takes an explicit magnitude so the curriculum in phase 5 can
ramp them; `DegradeConfig.at(severity)` produces the ramped parameter set.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


def _cv2():
    import cv2

    return cv2


# --------------------------------------------------------------------------
# Optics
# --------------------------------------------------------------------------


def disc_kernel(radius: float, supersample: int = 4) -> np.ndarray:
    """Normalised disc PSF -- the correct model for defocus, not a Gaussian.

    A defocused circular aperture produces a flat disc, whose frequency
    response has real zero crossings and contrast *inversions*.  A Gaussian
    has neither, and a detector trained only on Gaussian blur will not be
    ready for the polarity flips that real defocus produces.
    """
    if radius <= 0.0:
        return np.ones((1, 1), dtype=np.float32)
    r = int(np.ceil(radius))
    size = 2 * r + 1
    ss = max(1, supersample)
    off = (np.arange(ss) + 0.5) / ss - 0.5
    acc = np.zeros((size, size), dtype=np.float64)
    ys, xs = np.meshgrid(np.arange(size) - r, np.arange(size) - r, indexing="ij")
    for dy in off:
        for dx in off:
            acc += ((xs + dx) ** 2 + (ys + dy) ** 2) <= radius * radius
    acc /= ss * ss
    total = acc.sum()
    if total <= 0:
        return np.ones((1, 1), dtype=np.float32)
    return (acc / total).astype(np.float32)


def defocus(img: np.ndarray, radius: float) -> np.ndarray:
    if radius <= 0.0:
        return img
    cv2 = _cv2()
    k = disc_kernel(radius)
    return cv2.filter2D(img.astype(np.float32), -1, k,
                        borderType=cv2.BORDER_REPLICATE).astype(np.float64)


def motion_kernel(length: float, angle_deg: float) -> np.ndarray:
    """Line PSF for linear motion during exposure, anti-aliased."""
    if length <= 1e-3:
        return np.ones((1, 1), dtype=np.float32)
    r = int(np.ceil(length / 2.0)) + 1
    size = 2 * r + 1
    acc = np.zeros((size, size), dtype=np.float64)
    a = np.deg2rad(angle_deg)
    dx, dy = np.cos(a), np.sin(a)
    n = max(8, int(length * 8))
    for t in np.linspace(-length / 2.0, length / 2.0, n):
        x, y = r + t * dx, r + t * dy
        x0, y0 = int(np.floor(x)), int(np.floor(y))
        fx, fy = x - x0, y - y0
        for yy, wy in ((y0, 1 - fy), (y0 + 1, fy)):
            for xx, wx in ((x0, 1 - fx), (x0 + 1, fx)):
                if 0 <= yy < size and 0 <= xx < size:
                    acc[yy, xx] += wx * wy
    total = acc.sum()
    if total <= 0:
        return np.ones((1, 1), dtype=np.float32)
    return (acc / total).astype(np.float32)


def motion_blur(img: np.ndarray, length: float, angle_deg: float) -> np.ndarray:
    if length <= 1e-3:
        return img
    cv2 = _cv2()
    k = motion_kernel(length, angle_deg)
    return cv2.filter2D(img.astype(np.float32), -1, k,
                        borderType=cv2.BORDER_REPLICATE).astype(np.float64)


def specular(img: np.ndarray, rng: np.random.Generator, n_blobs: int,
             max_amp: float, sigma_range: tuple[float, float],
             targets: np.ndarray | None = None,
             target_prob: float = 0.6) -> np.ndarray:
    """Additive clipped Gaussian glare blobs.

    `targets` (typically the three PDP centres) are deliberately favoured:
    glare that lands on empty background is a free sample, glare that sits on
    a capstone is the failure case worth training for.
    """
    if n_blobs <= 0:
        return img
    h, w = img.shape
    out = img.copy()
    ys, xs = np.meshgrid(np.arange(h, dtype=np.float64),
                         np.arange(w, dtype=np.float64), indexing="ij")
    for _ in range(n_blobs):
        if targets is not None and len(targets) and rng.random() < target_prob:
            t = np.asarray(targets)[rng.integers(0, len(targets))]
            cx = float(t[0] + rng.normal(0.0, 2.0))
            cy = float(t[1] + rng.normal(0.0, 2.0))
        else:
            cx, cy = float(rng.uniform(0, w - 1)), float(rng.uniform(0, h - 1))
        sig = float(rng.uniform(*sigma_range))
        amp = float(rng.uniform(0.25, 1.0) * max_amp)
        # Slightly anisotropic: real specular highlights are rarely circular.
        ar = float(rng.uniform(0.6, 1.6))
        th = float(rng.uniform(0, np.pi))
        dx, dy = xs - cx, ys - cy
        rx = dx * np.cos(th) + dy * np.sin(th)
        ry = -dx * np.sin(th) + dy * np.cos(th)
        out = out + amp * np.exp(-0.5 * ((rx / sig) ** 2 + (ry / (sig * ar)) ** 2))
    return np.clip(out, 0.0, 1.0)


def vignette(img: np.ndarray, strength: float) -> np.ndarray:
    if strength <= 0.0:
        return img
    h, w = img.shape
    ys, xs = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
    r2 = xs * xs + ys * ys
    return np.clip(img * (1.0 - strength * r2 / 2.0), 0.0, 1.0)


# --------------------------------------------------------------------------
# Sensor response
# --------------------------------------------------------------------------


def contrast_crush(img: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Compress the dynamic range into [lo, hi]."""
    mn, mx = float(img.min()), float(img.max())
    if mx - mn < 1e-6:
        return np.full_like(img, (lo + hi) / 2.0)
    return lo + (img - mn) / (mx - mn) * (hi - lo)


def quantize(img: np.ndarray, levels: int) -> np.ndarray:
    """ADC quantisation to `levels` distinct codes."""
    if levels <= 1 or levels >= 256:
        return img
    return np.round(img * (levels - 1)) / (levels - 1)


def apply_gamma(img: np.ndarray, gamma: float) -> np.ndarray:
    if abs(gamma - 1.0) < 1e-6:
        return img
    return np.clip(img, 0.0, 1.0) ** gamma


def poisson_gaussian_noise(img: np.ndarray, rng: np.random.Generator,
                           full_well: float = 3000.0,
                           read_noise_e: float = 4.0) -> np.ndarray:
    """Photon shot noise + Gaussian read noise, in electrons.

    Parameterised by the sensor's real full-well capacity and read noise
    rather than an abstract sigma, so the noise is *signal dependent*: dark
    modules get proportionally noisier than bright ones, which is what
    actually eats the 1:1:3:1:1 contrast at short exposures.  Match
    `full_well` and `read_noise_e` to the measured gain curve.
    """
    if full_well <= 0:
        return img
    electrons = np.clip(img, 0.0, 1.0) * full_well
    noisy = rng.poisson(np.maximum(electrons, 0.0)).astype(np.float64)
    if read_noise_e > 0:
        noisy = noisy + rng.normal(0.0, read_noise_e, size=noisy.shape)
    return np.clip(noisy / full_well, 0.0, 1.0)


# --------------------------------------------------------------------------
# Physical damage
# --------------------------------------------------------------------------


def module_morphology(img: np.ndarray, amount: float, rng: np.random.Generator,
                      module_px: float = 3.0) -> np.ndarray:
    """Ink spread / dot loss, as grayscale erosion or dilation.

    Kernel size is tied to the module size: a defect that does not scale with
    the module is a defect that only exists at one distance.
    """
    if amount <= 0.0:
        return img
    cv2 = _cv2()
    k = max(1, int(round(amount * max(1.0, module_px) * 0.5)) * 2 + 1)
    if k <= 1:
        return img
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    f = img.astype(np.float32)
    # Erode darkens (ink spread), dilate brightens (dot loss); both happen.
    out = cv2.erode(f, kern) if rng.random() < 0.5 else cv2.dilate(f, kern)
    return out.astype(np.float64)


def occlude(img: np.ndarray, rng: np.random.Generator, n: int,
            max_frac: float) -> np.ndarray:
    """Opaque patches: labels, tape, shadows, physical obstructions."""
    if n <= 0:
        return img
    h, w = img.shape
    out = img.copy()
    for _ in range(n):
        pw = max(2, int(rng.uniform(0.03, max_frac) * w))
        ph = max(2, int(rng.uniform(0.03, max_frac) * h))
        x0 = int(rng.integers(0, max(1, w - pw)))
        y0 = int(rng.integers(0, max(1, h - ph)))
        val = float(rng.uniform(0.0, 1.0))
        alpha = float(rng.uniform(0.5, 1.0))
        out[y0:y0 + ph, x0:x0 + pw] = (
            alpha * val + (1 - alpha) * out[y0:y0 + ph, x0:x0 + pw]
        )
    return out


def scratch(img: np.ndarray, rng: np.random.Generator, n: int,
            max_width_modules: float = 0.9, module_px: float = 3.0,
            targets: np.ndarray | None = None, target_prob: float = 0.7,
            soften: bool = True) -> np.ndarray:
    """Scratch / scuff damage: thin curved strokes that cross the symbol.

    Distinct from `occlude`, and the distinction is the whole point.  An
    occlusion patch removes a *region*; a scratch removes a thin *line* that
    can pass straight through a capstone's dark ring while leaving most of it
    intact.  The decoder's Reed-Solomon stage shrugs that off -- error
    correction is exactly what it is for -- so the frame still decodes and
    still produces a label, but the ring's centroid has been pulled toward
    whichever side kept its ink.

    That combination is the dangerous one for Phase 1: a confident,
    self-verified, *biased* label.  It is why the refinement cross-checks the
    dark ring against the inner 3x3 square and gates on the disagreement,
    rather than trusting a decode.

    Scratches are bright by default (material removed, pale substrate showing)
    but may be dark (marker, grease, embedded grit); `targets` biases them to
    cross the capstones, which is where they do damage rather than where they
    are most likely.
    """
    if n <= 0:
        return img
    import cv2

    h, w = img.shape
    out = np.asarray(img, dtype=np.float64).copy()
    width_px = max(1.0, max_width_modules * max(1.0, module_px))

    for _ in range(n):
        if targets is not None and len(targets) and rng.random() < target_prob:
            t = np.asarray(targets)[rng.integers(0, len(targets))]
            # Aim the stroke *through* the capstone rather than at it: a
            # scratch that stops on the centre is a dot, not a scratch.
            ang = rng.uniform(0, np.pi)
            length = rng.uniform(3.0, 9.0) * max(1.0, module_px)
            d = np.array([np.cos(ang), np.sin(ang)]) * length / 2.0
            jitter = rng.normal(0.0, 0.8 * max(1.0, module_px), size=2)
            p0 = np.array(t, dtype=np.float64) + jitter - d
            p1 = np.array(t, dtype=np.float64) + jitter + d
        else:
            p0 = np.array([rng.uniform(0, w - 1), rng.uniform(0, h - 1)])
            ang = rng.uniform(0, 2 * np.pi)
            length = rng.uniform(0.15, 0.8) * max(h, w)
            p1 = p0 + np.array([np.cos(ang), np.sin(ang)]) * length

        # A few control points with lateral wobble: real scratches are not
        # straight, and a perfectly straight line is trivially separable from
        # code structure in a way a real one is not.
        k = int(rng.integers(3, 6))
        ts = np.linspace(0.0, 1.0, k)
        pts = p0[None, :] * (1 - ts[:, None]) + p1[None, :] * ts[:, None]
        normal = p1 - p0
        nrm = np.linalg.norm(normal)
        if nrm > 1e-6:
            normal = np.array([-normal[1], normal[0]]) / nrm
            wobble = rng.normal(0.0, 0.6 * width_px, size=k)
            wobble[0] = wobble[-1] = 0.0
            pts = pts + normal[None, :] * wobble[:, None]

        thickness = max(1, int(round(rng.uniform(0.35, 1.0) * width_px)))
        mask = np.zeros((h, w), np.float32)
        cv2.polylines(mask, [np.round(pts).astype(np.int32)], False, 1.0,
                      thickness, cv2.LINE_AA)
        if soften:
            # Scratches have ragged, partially-transparent edges; a hard
            # binary stroke reads as a drawn line and is far easier to
            # discount than the real thing.
            mask = cv2.GaussianBlur(mask, (0, 0), max(0.4, thickness * 0.25))

        bright = rng.random() < 0.75
        value = float(rng.uniform(0.80, 1.0) if bright else rng.uniform(0.0, 0.2))
        alpha = float(rng.uniform(0.55, 1.0))
        m = np.clip(mask.astype(np.float64) * alpha, 0.0, 1.0)
        out = out * (1.0 - m) + value * m

    return np.clip(out, 0.0, 1.0)


def torn_edge(img: np.ndarray, rng: np.random.Generator, depth_frac: float,
              value: float = 1.0) -> np.ndarray:
    """A ragged tear eating in from one edge of the frame."""
    if depth_frac <= 0.0:
        return img
    h, w = img.shape
    out = img.copy()
    side = int(rng.integers(0, 4))
    n = 12
    ctrl = rng.uniform(0.2, 1.0, size=n) * depth_frac
    # Smooth the control points so the tear is ragged, not a comb.
    ctrl = np.convolve(np.r_[ctrl[0], ctrl, ctrl[-1]], np.ones(3) / 3.0, "same")[1:-1]
    long_side = w if side in (0, 1) else h
    prof = np.interp(np.arange(long_side), np.linspace(0, long_side - 1, n), ctrl)
    for i in range(long_side):
        d = int(prof[i] * (h if side in (0, 1) else w))
        if d <= 0:
            continue
        if side == 0:
            out[:d, i] = value
        elif side == 1:
            out[h - d:, i] = value
        elif side == 2:
            out[i, :d] = value
        else:
            out[i, w - d:] = value
    return out


# --------------------------------------------------------------------------
# Config + driver
# --------------------------------------------------------------------------


@dataclass
class DegradeConfig:
    """Maximum magnitudes.  `at(s)` scales them for the curriculum."""
    defocus_max: float = 4.0
    motion_max: float = 7.0
    specular_blobs: int = 3
    specular_amp: float = 0.9
    specular_sigma: tuple[float, float] = (2.0, 12.0)
    vignette_max: float = 0.6
    contrast_min_range: float = 0.12       # tightest surviving [lo,hi] span
    quantize_levels: int = 15
    gamma_range: tuple[float, float] = (0.55, 1.8)
    full_well: float = 3000.0
    read_noise_e: float = 4.0
    morph_max: float = 1.2
    occlude_max: int = 2
    occlude_frac: float = 0.22
    tear_max: float = 0.18
    scratch_max: int = 3
    scratch_width_modules: float = 0.9
    scratch_target_prob: float = 0.7

    # Probabilities that each effect fires at all, at full severity.
    p_defocus: float = 0.8
    p_motion: float = 0.35
    p_specular: float = 0.35
    p_vignette: float = 0.5
    p_contrast: float = 0.6
    p_quantize: float = 0.3
    p_gamma: float = 0.5
    p_noise: float = 0.9
    p_morph: float = 0.25
    p_occlude: float = 0.15
    p_tear: float = 0.08
    p_scratch: float = 0.20

    def at(self, severity: float) -> "DegradeConfig":
        """Scale magnitudes and firing probabilities to `severity` in [0,1]."""
        s = float(np.clip(severity, 0.0, 1.0))
        return replace(
            self,
            defocus_max=self.defocus_max * s,
            motion_max=self.motion_max * s,
            specular_amp=self.specular_amp * s,
            vignette_max=self.vignette_max * s,
            contrast_min_range=1.0 - (1.0 - self.contrast_min_range) * s,
            quantize_levels=int(round(255 - (255 - self.quantize_levels) * s)),
            gamma_range=(1.0 - (1.0 - self.gamma_range[0]) * s,
                         1.0 + (self.gamma_range[1] - 1.0) * s),
            morph_max=self.morph_max * s,
            occlude_max=int(round(self.occlude_max * s)),
            tear_max=self.tear_max * s,
            scratch_max=int(round(self.scratch_max * s)),
            scratch_width_modules=self.scratch_width_modules * s,
            # Noise never switches off entirely -- a truly noiseless frame does
            # not exist, and training on one teaches a false contrast prior.
            full_well=self.full_well / max(1e-3, s * 0.9 + 0.1),
            p_defocus=self.p_defocus * s, p_motion=self.p_motion * s,
            p_specular=self.p_specular * s, p_vignette=self.p_vignette * s,
            p_contrast=self.p_contrast * s, p_quantize=self.p_quantize * s,
            p_gamma=self.p_gamma * s, p_morph=self.p_morph * s,
            p_occlude=self.p_occlude * s, p_tear=self.p_tear * s,
            p_scratch=self.p_scratch * s,
        )


def degrade(img: np.ndarray, rng: np.random.Generator,
            cfg: DegradeConfig | None = None, severity: float = 1.0,
            pdp_centers: np.ndarray | None = None,
            module_px: float = 3.0) -> np.ndarray:
    """Apply the degradation chain in physical order."""
    cfg = (cfg or DegradeConfig()).at(severity)
    out = np.asarray(img, dtype=np.float64)

    # 1. On the object.
    if rng.random() < cfg.p_morph:
        out = module_morphology(out, rng.uniform(0, cfg.morph_max), rng, module_px)
    if cfg.scratch_max > 0 and rng.random() < cfg.p_scratch:
        out = scratch(out, rng, int(rng.integers(1, cfg.scratch_max + 1)),
                      cfg.scratch_width_modules, module_px, pdp_centers,
                      cfg.scratch_target_prob)
    if rng.random() < cfg.p_tear:
        out = torn_edge(out, rng, rng.uniform(0, cfg.tear_max))
    if cfg.occlude_max > 0 and rng.random() < cfg.p_occlude:
        out = occlude(out, rng, int(rng.integers(1, cfg.occlude_max + 1)),
                      cfg.occlude_frac)

    # 2. Optics.
    if rng.random() < cfg.p_defocus:
        out = defocus(out, rng.uniform(0.0, cfg.defocus_max))
    if rng.random() < cfg.p_motion:
        out = motion_blur(out, rng.uniform(0.0, cfg.motion_max),
                          rng.uniform(0.0, 180.0))
    if rng.random() < cfg.p_specular:
        out = specular(out, rng, int(rng.integers(1, cfg.specular_blobs + 1)),
                       cfg.specular_amp, cfg.specular_sigma, pdp_centers)
    if rng.random() < cfg.p_vignette:
        out = vignette(out, rng.uniform(0.0, cfg.vignette_max))

    # 3. Sensor response.
    if rng.random() < cfg.p_contrast:
        span = rng.uniform(cfg.contrast_min_range, 1.0)
        lo = rng.uniform(0.0, 1.0 - span)
        out = contrast_crush(out, lo, lo + span)
    if rng.random() < cfg.p_gamma:
        out = apply_gamma(out, rng.uniform(*cfg.gamma_range))

    # 4. Photons and the ADC, always last.
    if rng.random() < cfg.p_noise:
        out = poisson_gaussian_noise(out, rng, cfg.full_well, cfg.read_noise_e)
    if rng.random() < cfg.p_quantize:
        out = quantize(out, cfg.quantize_levels)

    return np.clip(out, 0.0, 1.0)
