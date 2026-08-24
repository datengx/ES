"""Synthetic QR rendering with labels exact by construction (plan 2.2 B).

The whole point of the synthetic branch is that the PDP positions are known
*before* anything is drawn, so there is no label noise floor at all -- which
in turn gives uniform coverage of version, tilt and scale that real capture
will never hand you.

Rendering is a single inverse warp straight to the production resolution
rather than render-high-then-downsample.  One warp means one resampling, and
supersampled area integration is what a sensor physically does, so a module
that lands on 1.7 px gets the partial coverage it should instead of a
nearest-neighbour staircase that no camera would ever produce.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..geometry import (
    apply_h,
    code_quad_module,
    grid_size,
    homography_from_points,
    invert_h,
    pdp_centers_module,
)

QUIET_ZONE_MODULES = 4.0


def qr_matrix(payload: str | bytes, error: str = "m",
              version: int | None = None) -> tuple[np.ndarray, int, str]:
    """Encode a payload to a boolean module matrix (True = dark).

    Returns (matrix, version, ecc_level).
    """
    import segno

    kwargs: dict = {"error": error}
    if version is not None:
        kwargs["version"] = version
    qr = segno.make_qr(payload, **kwargs)
    n = qr.symbol_size(scale=1, border=0)[0]
    mat = np.array(
        [row for row in qr.matrix_iter(scale=1, border=0)], dtype=np.uint8
    ).astype(bool)
    if mat.shape != (n, n):
        raise RuntimeError(f"unexpected segno matrix {mat.shape} for size {n}")
    return mat, (n - 17) // 4, str(qr.error).upper()


# --------------------------------------------------------------------------
# Pose
# --------------------------------------------------------------------------


@dataclass
class PoseParams:
    module_px: float          # module size in output pixels, at the centre
    tilt_deg: float           # out-of-plane rotation
    tilt_axis_deg: float      # which way it tips
    roll_deg: float           # in-plane rotation
    cx: float                 # symbol centre in output pixels
    cy: float
    focal_px: float


def _rot3(axis_deg: float, tilt_deg: float, roll_deg: float) -> np.ndarray:
    a = np.deg2rad(axis_deg)
    t = np.deg2rad(tilt_deg)
    r = np.deg2rad(roll_deg)
    axis = np.array([np.cos(a), np.sin(a), 0.0])
    k = np.array([[0.0, -axis[2], axis[1]],
                  [axis[2], 0.0, -axis[0]],
                  [-axis[1], axis[0], 0.0]])
    # Rodrigues for the out-of-plane tip, then a plain in-plane roll.
    r_tilt = np.eye(3) + np.sin(t) * k + (1 - np.cos(t)) * (k @ k)
    cr, sr = np.cos(r), np.sin(r)
    r_roll = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]])
    return r_roll @ r_tilt


def pose_homography(version: int, p: PoseParams) -> np.ndarray:
    """Module-space -> output-pixel homography for a pinhole view of the plane.

    The symbol is placed on the z=0 plane with one world unit per module, tipped
    and rolled, then projected.  A planar scene under a pinhole camera maps
    exactly by a homography, so fitting to the four corners is not an
    approximation -- it is the closed form.
    """
    n = float(grid_size(version))
    quad_mod = code_quad_module(version)

    rot = _rot3(p.tilt_axis_deg, p.tilt_deg, p.roll_deg)
    z0 = p.focal_px / max(p.module_px, 1e-6)

    world = np.stack(
        [quad_mod[:, 0] - n / 2.0, quad_mod[:, 1] - n / 2.0, np.zeros(4)], axis=1
    )
    cam = world @ rot.T + np.array([0.0, 0.0, z0])
    z = np.maximum(cam[:, 2], 1e-3)
    proj = np.stack([p.focal_px * cam[:, 0] / z, p.focal_px * cam[:, 1] / z], axis=1)

    # Re-centre so the symbol centre lands exactly on (cx, cy).
    centre_cam = np.array([0.0, 0.0, z0])
    centre_proj = np.array([p.focal_px * centre_cam[0] / centre_cam[2],
                            p.focal_px * centre_cam[1] / centre_cam[2]])
    proj = proj - centre_proj + np.array([p.cx, p.cy])

    return homography_from_points(quad_mod, proj)


def random_pose(rng: np.random.Generator, out_w: int, out_h: int,
                module_px_range: tuple[float, float] = (1.5, 8.0),
                max_tilt_deg: float = 60.0,
                margin_frac: float = 0.06) -> PoseParams:
    """Sample a pose covering the plan's stated ranges.

    Scale is sampled log-uniformly: perceptually the step from 1.5 to 2 px per
    module is enormous and the step from 7 to 8 px is nothing, so uniform
    sampling would spend most of the corpus on the easy end.
    """
    lo, hi = module_px_range
    module_px = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    # Tilt is sampled with a sqrt bias toward larger angles: small tilts are
    # nearly free for any detector, the interesting failures live near the max.
    tilt = float(max_tilt_deg * np.sqrt(rng.uniform(0.0, 1.0)))
    mx, my = out_w * margin_frac, out_h * margin_frac
    return PoseParams(
        module_px=module_px,
        tilt_deg=tilt,
        tilt_axis_deg=float(rng.uniform(0.0, 360.0)),
        roll_deg=float(rng.uniform(0.0, 360.0)),
        cx=float(rng.uniform(mx, out_w - 1 - mx)),
        cy=float(rng.uniform(my, out_h - 1 - my)),
        focal_px=float(rng.uniform(1.2, 3.0) * max(out_w, out_h)),
    )


# --------------------------------------------------------------------------
# Rasterisation
# --------------------------------------------------------------------------


def render_symbol(matrix: np.ndarray, h: np.ndarray, out_w: int, out_h: int,
                  supersample: int = 4, fg: float = 0.08, bg: float = 0.92,
                  quiet_zone: float = QUIET_ZONE_MODULES
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Rasterise a module matrix through `h` into an (out_h, out_w) image.

    Returns (image, alpha) both float in [0,1].  `alpha` is coverage of the
    symbol plus its quiet zone, for compositing onto a scene background.
    """
    n = matrix.shape[0]
    h_inv = invert_h(h)
    ss = max(1, supersample)

    # Sub-pixel sample offsets, pixel-centre convention.
    off = (np.arange(ss) + 0.5) / ss - 0.5
    oy, ox = np.meshgrid(off, off, indexing="ij")

    ys, xs = np.meshgrid(np.arange(out_h, dtype=np.float64),
                         np.arange(out_w, dtype=np.float64), indexing="ij")

    acc = np.zeros((out_h, out_w), dtype=np.float64)
    cov = np.zeros((out_h, out_w), dtype=np.float64)

    for j in range(ss):
        for i in range(ss):
            pts = np.stack([xs + ox[j, i], ys + oy[j, i]], axis=-1)
            mod = apply_h(h_inv, pts)
            u, v = mod[..., 0], mod[..., 1]

            inside = (u >= 0) & (u < n) & (v >= 0) & (v < n)
            quiet = (u >= -quiet_zone) & (u < n + quiet_zone) & \
                    (v >= -quiet_zone) & (v < n + quiet_zone)

            ui = np.clip(u.astype(np.int64), 0, n - 1)
            vi = np.clip(v.astype(np.int64), 0, n - 1)
            dark = matrix[vi, ui] & inside

            acc += np.where(dark, fg, bg) * quiet
            cov += quiet.astype(np.float64)

    total = ss * ss
    alpha = cov / total
    img = np.divide(acc, np.maximum(cov, 1e-9))
    img = np.where(alpha > 0, img, bg)
    return np.clip(img, 0.0, 1.0), np.clip(alpha, 0.0, 1.0)


def composite(symbol: np.ndarray, alpha: np.ndarray,
              background: np.ndarray | None) -> np.ndarray:
    if background is None:
        return symbol
    bgd = np.asarray(background, dtype=np.float64)
    if bgd.shape != symbol.shape:
        raise ValueError(f"background {bgd.shape} != symbol {symbol.shape}")
    return np.clip(alpha * symbol + (1.0 - alpha) * bgd, 0.0, 1.0)


# --------------------------------------------------------------------------
# One-shot sample
# --------------------------------------------------------------------------


@dataclass
class SyntheticSample:
    image: np.ndarray            # (H,W) float [0,1]
    centers: np.ndarray          # (3,2) TL,TR,BL in output pixels -- exact
    homography: np.ndarray       # module -> output pixel
    version: int
    ecc_level: str
    payload: str
    module_px: float
    pose: PoseParams
    alpha: np.ndarray = field(repr=False, default=None)

    def in_frame(self, w: int, h: int, margin: float = 0.0) -> bool:
        c = self.centers
        return bool(
            np.all(c[:, 0] >= -margin) and np.all(c[:, 0] <= w - 1 + margin)
            and np.all(c[:, 1] >= -margin) and np.all(c[:, 1] <= h - 1 + margin)
        )


def make_sample(rng: np.random.Generator, out_w: int = 120, out_h: int = 120,
                payload: str | None = None, error: str | None = None,
                version: int | None = None,
                version_range: tuple[int, int] | None = None,
                background: np.ndarray | None = None,
                module_px_range: tuple[float, float] = (1.5, 8.0),
                max_tilt_deg: float = 60.0,
                supersample: int = 4,
                contrast: tuple[float, float] | None = None,
                require_full_symbol: bool = False,
                edge_margin_px: float = 2.0,
                min_centers_in_frame: int = 3) -> SyntheticSample:
    """Render one fully synthetic labelled frame."""
    if payload is None:
        length = int(rng.integers(6, 48))
        alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-./ "
        payload = "".join(rng.choice(list(alphabet), size=length))
    if error is None:
        error = str(rng.choice(list("lmqh")))

    # Version drives grid size and therefore module size at a fixed frame, so
    # leaving it to fall out of the payload length would concentrate the
    # corpus on v1-v4.  Sampling it directly is what buys the uniform version
    # coverage that real capture never gives you.
    if version is None and version_range is not None:
        version = int(rng.integers(version_range[0], version_range[1] + 1))

    try:
        matrix, ver, ecc = qr_matrix(payload, error=error, version=version)
    except Exception:
        # Payload too long for the requested version (or too short to be
        # encodable at all): fall back to letting segno choose.
        matrix, ver, ecc = qr_matrix(payload, error=error, version=None)

    # `edge_margin_px` / `min_centers_in_frame` control how close to the frame
    # boundary a capstone may sit.  The defaults keep all three centres at
    # least 2 px inside, which is right for a clean corpus -- but it means the
    # model never sees a centre in the outermost 2 px, and measured, that gap
    # is sharp: recall on a capstone whose centre sits exactly on the boundary
    # collapses to 0.17 while a centre half a module inside still scores 0.76.
    # Pass edge_margin_px=0 and min_centers_in_frame=2 to include clipped
    # capstones; the target encoder already skips centres it cannot represent,
    # so partial supervision needs nothing else.
    #
    # A version-V code is 17+4V modules wide, so the requested module size and
    # the frame size are not independent: at 8 px per module a v3 code is
    # 232 px across and cannot fit in a 120 px frame at all.  Cap the scale by
    # what the PDP triangle (N-7 modules across) can actually occupy, then
    # resample the placement until all three centres land inside the frame.
    # The code *body* is still allowed to run off the edge -- that is a real
    # and important close-up case -- but a centre we cannot supervise is not.
    lo, hi = module_px_range
    span_modules = max(1.0, grid_size(ver) - 7.0)
    fit_hi = 0.95 * min(out_w, out_h) / span_modules
    hi = min(hi, fit_hi)
    lo = min(lo, hi)

    if require_full_symbol:
        # Demanding the whole symbol be visible costs scale: the symbol is
        # N modules across against the PDP triangle's N-7, so the usable
        # module size shrinks accordingly.  Only worth asking for when the
        # frame must stay decodable (labeler validation, re-warp sources).
        hi = min(hi, 0.95 * min(out_w, out_h) / float(grid_size(ver)))
        lo = min(lo, hi)

    pose = None
    for _ in range(48):
        cand = random_pose(rng, out_w, out_h, (lo, hi), max_tilt_deg)
        h = pose_homography(ver, cand)
        c = apply_h(h, pdp_centers_module(ver))
        mg = float(edge_margin_px)
        in_frame = ((c[:, 0] >= mg) & (c[:, 0] <= out_w - 1 - mg)
                    & (c[:, 1] >= mg) & (c[:, 1] <= out_h - 1 - mg))
        ok = bool(in_frame.sum() >= min_centers_in_frame)
        if ok and require_full_symbol:
            q = apply_h(h, code_quad_module(ver))
            ok = ((q[:, 0] >= 1).all() and (q[:, 0] <= out_w - 2).all()
                  and (q[:, 1] >= 1).all() and (q[:, 1] <= out_h - 2).all())
        if ok:
            pose = cand
            break
    if pose is None:
        # Deterministic fallback: centre it, no tilt, at a size that must fit.
        pose = PoseParams(module_px=lo, tilt_deg=0.0, tilt_axis_deg=0.0,
                          roll_deg=float(rng.uniform(0, 360)),
                          cx=(out_w - 1) / 2.0, cy=(out_h - 1) / 2.0,
                          focal_px=2.0 * max(out_w, out_h))
    h = pose_homography(ver, pose)

    if contrast is None:
        # Real print/label contrast is rarely a clean 0/1; start it plausible
        # and let the degradation stage crush it further.
        bg = float(rng.uniform(0.72, 0.98))
        fg = float(rng.uniform(0.02, min(0.30, bg - 0.25)))
    else:
        fg, bg = contrast

    img, alpha = render_symbol(matrix, h, out_w, out_h, supersample, fg, bg)
    img = composite(img, alpha, background)

    centers = apply_h(h, pdp_centers_module(ver))
    from ..geometry import module_px_size

    return SyntheticSample(
        image=img, centers=centers, homography=h, version=ver, ecc_level=ecc,
        payload=payload, module_px=float(module_px_size(h, ver)), pose=pose,
        alpha=alpha,
    )
