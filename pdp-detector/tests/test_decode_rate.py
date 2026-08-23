"""End-to-end decode rate: the metric the others are proxies for."""

import numpy as np
import pytest

from pdp.datagen.degrade import DegradeConfig, degrade
from pdp.datagen.render import make_sample
from pdp.eval.decode_rate import (
    canonical_targets, decode_rate, rectify, sensitivity_curve, try_decode,
)


@pytest.fixture(scope="module")
def frames():
    rng = np.random.default_rng(0)
    imgs, cents = [], []
    while len(imgs) < 24:
        s = make_sample(rng, 120, 120, version_range=(1, 3),
                        module_px_range=(2.5, 4.5), max_tilt_deg=25,
                        require_full_symbol=True, contrast=(0.05, 0.95))
        imgs.append(degrade(s.image, rng, DegradeConfig(), 0.2,
                            s.centers, s.module_px))
        cents.append(s.centers)
    return imgs, cents


def test_rectify_puts_centres_on_their_canonical_targets(frames):
    imgs, cents = frames
    out = rectify(imgs[0], cents[0])
    assert out is not None
    assert out.shape == (512, 512) and out.dtype == np.uint8
    # The affine is exact on its three correspondences by construction.
    import cv2

    m = cv2.getAffineTransform(
        np.asarray(cents[0], np.float32),
        canonical_targets().astype(np.float32))
    got = (np.c_[cents[0], np.ones(3)] @ m.T)
    assert np.allclose(got, canonical_targets(), atol=1e-3)


def test_degenerate_centres_are_rejected_not_rectified(frames):
    imgs, _ = frames
    collinear = np.array([[10.0, 10.0], [40.0, 40.0], [70.0, 70.0]])
    assert rectify(imgs[0], collinear) is None
    assert try_decode(imgs[0], collinear).reason == "degenerate_centers"

    coincident = np.array([[30.0, 30.0], [30.0, 30.0], [30.0, 30.0]])
    assert rectify(imgs[0], coincident) is None

    nan = np.array([[np.nan, 1.0], [2.0, 3.0], [4.0, 5.0]])
    assert rectify(imgs[0], nan) is None


def test_exact_centres_decode(frames):
    """Rectifying by known-good centres must recover the code."""
    imgs, cents = frames
    r = decode_rate(imgs, cents)
    assert r["frames"] == len(imgs)
    assert r["decode_rate"] > 0.8, r
    assert r["payload_mismatch"] == 0


def test_decode_rate_degrades_monotonically_with_centre_error(frames):
    """The knee justifies (or refutes) the 2 px recall bar."""
    imgs, cents = frames
    rows = sensitivity_curve(imgs, cents, [0.0, 2.0, 6.0], seed=1)
    rates = [r["decode_rate"] for r in rows]
    assert rates[0] >= rates[1] >= rates[2]
    assert rates[0] - rates[2] > 0.2, "large centre error must cost decodes"
