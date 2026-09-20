"""Corner refinement seeded by the detected centre.

The learned corner head failed twice (see docs/HANDOFF.md); this stage
replaces it.  The properties worth pinning are that it beats the trivial
baseline by a wide margin, that its quality gate actually gates, and that it
tolerates the centre error the detector really produces.
"""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from pdp.corner_refine import (  # noqa: E402
    estimate_module_px, order_corners_like, refine_corners,
)
from pdp.datagen.degrade import DegradeConfig, degrade  # noqa: E402
from pdp.datagen.render import make_sample  # noqa: E402
from pdp.geometry import apply_h, capstone_corners_module  # noqa: E402


def sample(rng, **kw):
    kw.setdefault("version_range", (1, 3))
    kw.setdefault("module_px_range", (3.0, 5.0))
    kw.setdefault("max_tilt_deg", 20)
    s = make_sample(rng, 120, 120, require_full_symbol=True,
                    contrast=(0.05, 0.95), **kw)
    gt = apply_h(s.homography,
                 capstone_corners_module(s.version).reshape(-1, 2)).reshape(3, 4, 2)
    return s, gt


def test_module_estimate_is_accurate_and_rotation_invariant():
    """Scale comes from the inner block's AREA, which is what the 1x1 learned
    head had no neighbourhood to measure."""
    rng = np.random.default_rng(0)
    errs = []
    for _ in range(25):
        s, _ = sample(rng, module_px_range=(2.5, 6.0), max_tilt_deg=15)
        for c in s.centers:
            m, _, _ = estimate_module_px(s.image, c)
            if m > 0:
                errs.append(abs(m - s.module_px) / s.module_px)
    assert len(errs) > 50
    assert np.percentile(errs, 50) < 0.06
    assert np.percentile(errs, 90) < 0.20


def test_corners_beat_the_all_on_centre_baseline_by_far():
    """The learned head never beat this baseline; this must, decisively."""
    rng = np.random.default_rng(1)
    err, base = [], []
    for _ in range(25):
        s, gt = sample(rng)
        for j, c in enumerate(s.centers):
            f = refine_corners(s.image, c)
            if not f.ok:
                continue
            q = order_corners_like(f.corners, gt[j])
            err.append(np.linalg.norm(q - gt[j], axis=1).max())
            base.append(np.linalg.norm(gt[j] - c[None, :], axis=1).mean())
    assert len(err) > 40
    assert np.percentile(err, 50) < 0.6
    # Baseline is ~3.5*sqrt(2) modules; we must be more than an order better.
    assert np.percentile(err, 50) < np.median(base) / 10.0


def test_it_tolerates_realistic_centre_error():
    """The refiner is seeded by the network's centre, not the true one."""
    rng = np.random.default_rng(2)
    for jitter in (0.0, 0.5, 1.0):
        errs = []
        for _ in range(18):
            s, gt = sample(rng)
            for j, c in enumerate(s.centers):
                seed = c + rng.normal(0.0, jitter, size=2)
                f = refine_corners(s.image, seed)
                if not f.ok:
                    continue
                q = order_corners_like(f.corners, gt[j])
                errs.append(np.linalg.norm(q - gt[j], axis=1).max())
        assert len(errs) > 20, f"jitter {jitter}: too few fits"
        assert np.percentile(errs, 50) < 1.0, f"jitter {jitter}"


def test_the_quality_gate_actually_gates():
    """A gate that returns the bad fit anyway is not a gate -- an earlier
    version did exactly that and left a 10 px p90."""
    rng = np.random.default_rng(3)
    s, _ = sample(rng)
    loose = refine_corners(s.image, s.centers[0], max_residual_modules=10.0)
    strict = refine_corners(s.image, s.centers[0], max_residual_modules=1e-9)
    assert loose.ok
    assert not strict.ok and strict.corners is None
    assert "high_residual" in strict.reason


def test_gating_shrinks_the_error_tail():
    rng = np.random.default_rng(4)
    kept, alle = [], []
    for _ in range(30):
        s, gt = sample(rng)
        img = degrade(s.image, rng, DegradeConfig(), 0.5, s.centers, s.module_px)
        for j, c in enumerate(s.centers):
            loose = refine_corners(img, c, max_residual_modules=10.0)
            if loose.corners is None:
                continue
            e = np.linalg.norm(order_corners_like(loose.corners, gt[j]) - gt[j],
                               axis=1).max()
            alle.append(e)
            if loose.residual_px <= 0.08 * loose.module_px:
                kept.append(e)
    assert len(kept) > 15 and len(alle) > 30
    assert np.percentile(kept, 90) < np.percentile(alle, 90)


def test_failures_are_reported_not_hidden():
    rng = np.random.default_rng(5)
    flat = np.full((120, 120), 0.8)
    f = refine_corners(flat, np.array([60.0, 60.0]))
    assert not f.ok and f.reason != "ok"

    noise = rng.random((120, 120))
    f2 = refine_corners(noise, np.array([60.0, 60.0]))
    assert not f2.ok or f2.residual_px > 0


def test_order_corners_like_picks_the_best_dihedral_permutation():
    rng = np.random.default_rng(6)
    for _ in range(50):
        th = rng.uniform(0, 2 * np.pi)
        r = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        ref = (np.array([[-1.0, -1], [1, -1], [1, 1], [-1, 1]]) * 10) @ r.T
        ref = ref + rng.uniform(20, 80, size=2)
        k = int(rng.integers(0, 4))
        scrambled = np.roll(ref[::-1] if rng.random() < 0.5 else ref, k, axis=0)
        assert np.allclose(order_corners_like(scrambled, ref), ref, atol=1e-9)
