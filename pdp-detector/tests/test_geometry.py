import numpy as np
import pytest

from pdp.geometry import (
    apply_h, canonicalize_quad, code_quad_module, grid_size,
    homography_from_points, homography_from_quad, invert_h, module_px_size,
    pdp_centers_module, version_from_grid,
)


def test_grid_size_roundtrip():
    for v in range(1, 41):
        assert version_from_grid(grid_size(v)) == v
    with pytest.raises(ValueError):
        grid_size(0)
    with pytest.raises(ValueError):
        version_from_grid(20)


def test_pdp_centers_are_corner_pinned():
    for v in (1, 5, 20, 40):
        c = pdp_centers_module(v)
        n = grid_size(v)
        assert np.allclose(c[0], [3.5, 3.5])
        assert np.allclose(c[1], [n - 3.5, 3.5])
        assert np.allclose(c[2], [3.5, n - 3.5])


def test_homography_exact_on_correspondences():
    rng = np.random.default_rng(0)
    for _ in range(50):
        src = rng.uniform(-10, 10, size=(4, 2))
        dst = rng.uniform(-100, 100, size=(4, 2))
        h = homography_from_points(src, dst)
        assert np.allclose(apply_h(h, src), dst, atol=1e-6)


def test_homography_inverse():
    rng = np.random.default_rng(1)
    src = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    dst = rng.uniform(0, 50, size=(4, 2))
    h = homography_from_points(src, dst)
    assert np.allclose(apply_h(invert_h(h), apply_h(h, src)), src, atol=1e-6)


def test_module_px_size_matches_construction():
    for scale in (2.0, 3.5, 11.0):
        v = 3
        quad = code_quad_module(v) * scale + np.array([7.0, 5.0])
        h = homography_from_quad(quad, v)
        assert module_px_size(h, v) == pytest.approx(scale, rel=1e-9)


def test_canonicalize_quad_recovers_rotation():
    """Orientation must come from image evidence, not the decoder's ordering."""
    from pdp.datagen.render import make_sample

    rng = np.random.default_rng(3)
    s = make_sample(rng, out_w=300, out_h=300, version=2,
                    module_px_range=(9, 9), max_tilt_deg=0.0,
                    contrast=(0.05, 0.95), require_full_symbol=True)
    true_quad = apply_h(s.homography, code_quad_module(s.version))
    for k in range(4):
        rolled = np.roll(true_quad, k, axis=0)
        got, score = canonicalize_quad(s.image, rolled, s.version)
        assert np.allclose(got, true_quad, atol=1e-6), f"roll {k}"
        assert score > 0.3
