"""Frames where a capstone is clipped by the image boundary.

This case is *deliberately excluded* everywhere else in the pipeline, for
reasons that are right when building a corpus and irrelevant at inference:

* `render.make_sample` requires all three PDP centres inside the frame,
  because a centre outside the frame has no cell in the heatmap and cannot be
  supervised.
* `labeler.refine` rejects a capstone whose 7x7 block runs off the frame,
  because the sampler edge-clamps and would otherwise invent a plausible ring.

Neither says anything about what the deployed detector will be handed, which
is whatever the camera saw.  A code at the edge of the field of view is an
ordinary occurrence, so it needs its own test set -- built to keep the
distinction that matters:

    centre inside the frame, ring clipped   -> supervisable, should work
    centre outside the frame                -> not representable in a heatmap
                                               over the frame; a miss here is
                                               a limitation, not a bug

`edge_distance_modules` is the distance from the capstone centre to the
nearest image edge, in modules.  3.5 is the outer edge of the 7x7 block:

    >= 3.5    fully visible
    0 .. 3.5  ring progressively clipped, centre still inside
    < 0       centre outside the frame
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry import apply_h, grid_size, pdp_centers_module
from .render import PoseParams, pose_homography, qr_matrix, render_symbol

EDGES = ("left", "right", "top", "bottom")


def _translate(h: np.ndarray, dx: float, dy: float) -> np.ndarray:
    t = np.eye(3)
    t[0, 2], t[1, 2] = dx, dy
    return t @ h


@dataclass
class EdgeSample:
    image: np.ndarray            # (H,W) float [0,1]
    centers: np.ndarray          # (3,2) exact; may fall outside the frame
    homography: np.ndarray
    version: int
    module_px: float
    capstone: int                # which capstone was pushed to the edge, 0=TL
    edge: str
    edge_distance_modules: float
    others_margin_px: float = 0.0   # <0 means another capstone also left frame

    def inside(self, w: int, h: int) -> np.ndarray:
        c = self.centers
        return ((c[:, 0] >= 0) & (c[:, 0] <= w - 1)
                & (c[:, 1] >= 0) & (c[:, 1] <= h - 1))


def make_edge_sample(rng: np.random.Generator, edge_distance_modules: float,
                     out_w: int = 120, out_h: int = 120,
                     capstone: int | None = None, edge: str | None = None,
                     version: int | None = None,
                     module_px: float | None = None,
                     max_tilt_deg: float = 25.0,
                     payload: str | None = None,
                     supersample: int = 4,
                     require_others_inside: bool = True,
                     max_attempts: int = 160) -> EdgeSample:
    """Render a frame with one capstone at a chosen distance from one edge.

    With `require_others_inside`, the roll is resampled until the other two
    capstones sit comfortably inside the frame.  Without it the whole symbol
    tends to drift off the edge along with the target, and a miss then cannot
    be attributed -- "the clipped capstone was missed" and "most of the code
    was outside the frame" are different findings.
    """
    if payload is None:
        payload = "".join(rng.choice(list("ABCDEFGHJKLMNPQRSTUVWXYZ23456789"),
                                     size=int(rng.integers(8, 24))))
    if version is None:
        version = int(rng.integers(1, 5))
    if module_px is None:
        module_px = float(rng.uniform(2.5, 5.0))
    if capstone is None:
        capstone = int(rng.integers(0, 3))
    if edge is None:
        edge = str(rng.choice(list(EDGES)))

    try:
        matrix, ver, _ = qr_matrix(payload, error="m", version=version)
    except Exception:                                   # noqa: BLE001
        matrix, ver, _ = qr_matrix(payload, error="m", version=None)

    mods = pdp_centers_module(ver)
    others = [i for i in range(3) if i != capstone]
    best_h, best_local, best_score = None, module_px, -np.inf

    for _ in range(max(1, max_attempts)):
        pose = PoseParams(
            module_px=module_px,
            tilt_deg=float(max_tilt_deg * np.sqrt(rng.uniform(0.0, 1.0))),
            tilt_axis_deg=float(rng.uniform(0, 360)),
            roll_deg=float(rng.uniform(0, 360)),
            cx=(out_w - 1) / 2.0, cy=(out_h - 1) / 2.0,
            focal_px=float(rng.uniform(1.5, 3.0) * max(out_w, out_h)),
        )
        h = pose_homography(ver, pose)

        # Translate so the chosen capstone sits `edge_distance_modules` from
        # the chosen edge.  The scale used is the *local* module size at that
        # capstone rather than the nominal one, so tilt does not skew the
        # requested distance.
        c = apply_h(h, mods)[capstone]
        neighbour = apply_h(h, mods[(capstone + 1) % 3][None, :])[0]
        local_px = float(np.linalg.norm(neighbour - c)
                         / max(1.0, grid_size(ver) - 7.0))
        d = edge_distance_modules * local_px

        dx = dy = 0.0
        if edge == "left":
            dx = d - c[0]
        elif edge == "right":
            dx = (out_w - 1 - d) - c[0]
        elif edge == "top":
            dy = d - c[1]
        else:
            dy = (out_h - 1 - d) - c[1]

        if edge in ("left", "right"):
            dy = float(rng.uniform(0.3, 0.7) * out_h) - c[1]
        else:
            dx = float(rng.uniform(0.3, 0.7) * out_w) - c[0]

        cand = _translate(h, dx, dy)
        if not require_others_inside:
            best_h, best_local = cand, local_px
            break

        oc = apply_h(cand, mods)[others]
        margin = float(np.min([oc[:, 0].min(), oc[:, 1].min(),
                               out_w - 1 - oc[:, 0].max(),
                               out_h - 1 - oc[:, 1].max()]))
        if margin > best_score:
            best_h, best_local, best_score = cand, local_px, margin
        # "Inside with a little slack" is the requirement, not "fully clear":
        # demanding the whole 7x7 block of both other capstones be unclipped
        # is unsatisfiable for many poses and would bias the test set toward
        # small, central codes.
        if margin >= 0.5 * local_px:
            break

    h, local_px = best_h, best_local

    bg = float(rng.uniform(0.75, 0.98))
    fg = float(rng.uniform(0.02, min(0.28, bg - 0.3)))
    img, _ = render_symbol(matrix, h, out_w, out_h, supersample, fg, bg)

    centers = apply_h(h, mods)
    oc = centers[others]
    others_margin = float(np.min([oc[:, 0].min(), oc[:, 1].min(),
                                  out_w - 1 - oc[:, 0].max(),
                                  out_h - 1 - oc[:, 1].max()]))

    return EdgeSample(
        image=img, centers=centers, homography=h, version=ver,
        module_px=local_px, capstone=capstone, edge=edge,
        edge_distance_modules=float(edge_distance_modules),
        others_margin_px=others_margin,
    )
