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


# ------------------------------------------------- boundary-clipped capstones

def test_edge_sample_places_the_target_at_the_requested_distance():
    from pdp.datagen.edge_cases import make_edge_sample

    rng = np.random.default_rng(0)
    for d in (3.5, 1.5, 0.5, 0.0):
        for edge in ("left", "right", "top", "bottom"):
            s = make_edge_sample(rng, d, capstone=0, edge=edge, version=2,
                                 module_px=4.0, max_tilt_deg=10)
            cx, cy = s.centers[0]
            got = {"left": cx, "right": 119 - cx,
                   "top": cy, "bottom": 119 - cy}[edge]
            assert abs(got / s.module_px - d) < 0.2, (
                f"{edge} d={d}: got {got / s.module_px:.2f} modules")


def test_edge_sample_keeps_the_other_capstones_in_frame():
    """Otherwise a miss cannot be attributed to the clipped capstone."""
    from pdp.datagen.edge_cases import make_edge_sample

    rng = np.random.default_rng(1)
    ok = 0
    for _ in range(60):
        s = make_edge_sample(rng, 0.5, max_tilt_deg=20)
        inside = s.inside(120, 120)
        others = [i for i in range(3) if i != s.capstone]
        assert (s.others_margin_px > 0) == all(inside[i] for i in others)
        ok += int(all(inside[i] for i in others))
    # Not every pose admits a placement with the other two clear, so the
    # generator reports `others_margin_px` and the evaluation filters on it
    # rather than pretending the constraint always holds.
    assert ok >= 51, f"only {ok}/60 kept the other capstones in frame"


def test_edge_sample_labels_are_exact():
    from pdp.datagen.edge_cases import make_edge_sample
    from pdp.geometry import apply_h, pdp_centers_module

    rng = np.random.default_rng(2)
    for _ in range(20):
        s = make_edge_sample(rng, 1.0)
        expect = apply_h(s.homography, pdp_centers_module(s.version))
        assert np.allclose(s.centers, expect, atol=1e-12)


def test_relaxed_margin_moves_centres_to_the_boundary():
    """What the default generator excludes is a centre near the edge.

    It does *not* exclude a clipped 7x7 ring -- `edge_margin_px` constrains
    only the centre, and a ring is 3.5 modules across, so clipped rings occur
    routinely at the default setting.  The gap the relaxed generator fills is
    specifically centres in the outermost couple of pixels, which is where the
    trained model was measured to fail sharply.
    """
    rng = np.random.default_rng(3)
    strict_min, relaxed_min = [], []
    for _ in range(120):
        for kw, sink in (({}, strict_min),
                         (dict(edge_margin_px=0.0, min_centers_in_frame=3),
                          relaxed_min)):
            s = make_sample(rng, version_range=(1, 4),
                            module_px_range=(2.5, 5.0), **kw)
            c = s.centers
            sink.append(float(np.min([c[:, 0].min(), c[:, 1].min(),
                                      119 - c[:, 0].max(),
                                      119 - c[:, 1].max()])))
            # Every centre must stay representable in the heatmap.
            assert (c >= 0).all() and (c <= 119).all()

    assert min(strict_min) >= 2.0 - 1e-6, "default must keep centres >=2 px in"
    assert min(relaxed_min) < 1.0, "relaxed must reach the boundary"


def test_synth_factory_edge_branch_places_centres_at_the_boundary():
    """Relaxing make_sample's rejection is not enough to cover the edge case.

    The pose sampler centres codes in the frame, so a capstone centre lands in
    the outermost pixel only by accident: a fine-tune on the relaxed generator
    moved measured recall at a centre-on-the-boundary from 0.17 to only 0.24.
    The edge branch places capstones there explicitly instead.
    """
    from functools import partial

    from pdp.train.cli import synth_factory

    rng = np.random.default_rng(0)
    edge = partial(synth_factory, edge_frac=1.0)
    plain = partial(synth_factory, edge_frac=0.0)

    def min_border_modules(s):
        """Distance to the nearest border in MODULES -- the unit the placement
        is sampled in.  Measuring it in pixels conflates edge distance with
        module size and makes the threshold meaningless."""
        c = s.centers
        px = float(np.min([c[:, 0].min(), c[:, 1].min(),
                           119 - c[:, 0].max(), 119 - c[:, 1].max()]))
        return px / max(1e-6, s.module_px)

    e = [edge(rng, 120, 120) for _ in range(120)]
    p = [plain(rng, 120, 120) for _ in range(120)]

    # Every centre must stay representable, or that capstone silently trains
    # as background.
    for s in e:
        assert (s.centers >= 0).all() and (s.centers <= 119).all()

    e_min = np.array([min_border_modules(s) for s in e])
    p_min = np.array([min_border_modules(s) for s in p])

    # The hard end -- within half a module of the boundary -- must be well
    # represented, not merely reachable.
    assert np.mean(e_min < 0.5) > 0.25, (
        f"edge branch put only {np.mean(e_min < 0.5):.2f} of centres within "
        f"half a module of the boundary")
    assert np.mean(e_min < 1.5) > 0.5
    assert np.mean(p_min < 0.5) < 0.05
