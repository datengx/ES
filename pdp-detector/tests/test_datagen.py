import numpy as np
import pytest

from pdp.datagen.augment import (
    AugmentConfig, random_rewarp, resize_with_labels, warp_matrix,
)
from pdp.datagen.degrade import (
    DegradeConfig, degrade, disc_kernel, motion_kernel,
    poisson_gaussian_noise, quantize,
)
from pdp.datagen.negatives import KINDS, make_negative
from pdp.datagen.render import make_sample
from pdp.geometry import apply_h, pdp_centers_module


def test_synthetic_labels_are_in_frame_and_exact():
    rng = np.random.default_rng(0)
    for _ in range(150):
        s = make_sample(rng, version_range=(1, 10))
        assert s.image.shape == (120, 120)
        assert s.in_frame(120, 120)
        # Centres must be exactly what the homography says -- no estimation.
        expect = apply_h(s.homography, pdp_centers_module(s.version))
        assert np.allclose(s.centers, expect, atol=1e-12)


def test_version_sampling_covers_the_requested_range():
    rng = np.random.default_rng(1)
    seen = {make_sample(rng, version_range=(1, 10)).version for _ in range(300)}
    assert len(seen) >= 8, f"poor version coverage: {sorted(seen)}"


def test_module_size_is_bounded_by_the_frame():
    rng = np.random.default_rng(2)
    for _ in range(200):
        s = make_sample(rng, version_range=(1, 12))
        span = (s.version * 4 + 17 - 7) * s.module_px
        assert span <= 130, "PDP triangle cannot exceed the frame"


def test_kernels_are_normalised():
    for r in (0.5, 1.0, 2.0, 4.0):
        assert disc_kernel(r).sum() == pytest.approx(1.0, rel=1e-6)
    for L in (1.0, 3.0, 7.0):
        assert motion_kernel(L, 37.0).sum() == pytest.approx(1.0, rel=1e-6)
    assert disc_kernel(0.0).shape == (1, 1)


def test_degradation_ramps_with_severity():
    rng = np.random.default_rng(3)
    s = make_sample(rng, version_range=(2, 4))
    deltas = []
    for sev in (0.0, 0.5, 1.0):
        d = [np.abs(degrade(s.image, np.random.default_rng(k), DegradeConfig(),
                            sev, s.centers, s.module_px) - s.image).mean()
             for k in range(12)]
        deltas.append(float(np.mean(d)))
    assert deltas[0] < deltas[1] < deltas[2]


def test_degradation_stays_in_range():
    rng = np.random.default_rng(4)
    for _ in range(40):
        s = make_sample(rng, version_range=(1, 6))
        d = degrade(s.image, rng, DegradeConfig(), 1.0, s.centers, s.module_px)
        assert d.shape == s.image.shape
        assert d.min() >= 0.0 and d.max() <= 1.0
        assert np.isfinite(d).all()


def test_noise_is_signal_dependent():
    """Poisson shot noise must hit dark modules harder than bright ones."""
    rng = np.random.default_rng(5)
    dark = np.full((256, 256), 0.05)
    bright = np.full((256, 256), 0.95)
    nd = poisson_gaussian_noise(dark, rng, full_well=500.0, read_noise_e=0.0)
    nb = poisson_gaussian_noise(bright, rng, full_well=500.0, read_noise_e=0.0)
    assert (nd.std() / 0.05) > (nb.std() / 0.95)


def test_quantize_produces_the_requested_level_count():
    x = np.linspace(0, 1, 1000)
    assert len(np.unique(quantize(x, 15))) == 15


def test_rewarp_transports_labels_analytically():
    rng = np.random.default_rng(6)
    s = make_sample(rng, out_w=400, out_h=400, version=3,
                    module_px_range=(10, 10), max_tilt_deg=0.0,
                    require_full_symbol=True)
    for _ in range(20):
        img, centers, h, _ = random_rewarp(
            s.image, s.homography, s.version, rng, 120, 120,
            AugmentConfig(module_px_range=(2.5, 4.0), max_tilt_deg=40))
        assert img.shape == (120, 120)
        # Labels must equal the target pose applied to the known module coords.
        assert np.allclose(centers, apply_h(h, pdp_centers_module(s.version)))
        # And the warp of the source labels must land on the same points.
        w = warp_matrix(s.homography, h)
        assert np.allclose(apply_h(w, s.centers), centers, atol=1e-6)
        assert (centers >= 0).all() and (centers <= 119).all()


def test_rewarp_never_upscales_by_default():
    rng = np.random.default_rng(7)
    s = make_sample(rng, out_w=300, out_h=300, version=2,
                    module_px_range=(4, 4), max_tilt_deg=0.0,
                    require_full_symbol=True)
    from pdp.geometry import module_px_size

    for _ in range(30):
        _, _, h, _ = random_rewarp(s.image, s.homography, s.version, rng,
                                   120, 120, AugmentConfig())
        assert module_px_size(h, s.version) <= s.module_px + 1e-6


def test_resize_uses_the_pixel_centre_convention():
    img = np.zeros((240, 240))
    pts = np.array([[119.5, 119.5]])          # exact centre of a 240px image
    out, c = resize_with_labels(img, pts, 120, 120)
    assert out.shape == (120, 120)
    assert np.allclose(c, [[59.5, 59.5]])     # exact centre of a 120px image


@pytest.mark.parametrize("kind", KINDS)
def test_negatives_are_valid_images(kind):
    rng = np.random.default_rng(8)
    for _ in range(5):
        img, k = make_negative(rng, 120, 120, kind=kind)
        assert k == kind
        assert img.shape == (120, 120)
        assert 0.0 <= img.min() and img.max() <= 1.0
        assert np.isfinite(img).all()
        assert img.std() > 1e-3, "a negative with no structure tests nothing"
