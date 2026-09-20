import io

import numpy as np
import pytest

segno = pytest.importorskip("segno")
PIL = pytest.importorskip("PIL")

from PIL import Image  # noqa: E402

from pdp.geometry import pdp_centers_module  # noqa: E402
from pdp.labeler.pipeline import (  # noqa: E402
    LabelConfig, downscale_record, label_image,
)
from pdp.labeler.refine import otsu_threshold, refine_capstone  # noqa: E402

BORDER = 4


def render(payload, scale, error="m"):
    qr = segno.make_qr(payload, error=error)
    buf = io.BytesIO()
    qr.save(buf, kind="png", scale=scale, border=BORDER)
    buf.seek(0)
    img = np.array(Image.open(buf).convert("L"))
    n = qr.symbol_size(scale=1, border=0)[0]
    ver = (n - 17) // 4
    # Pixel-centre convention: module centre m maps to (m + border)*scale - 0.5
    gt = (pdp_centers_module(ver) + BORDER) * scale - 0.5
    return img, gt, ver


@pytest.mark.parametrize("scale", [3, 4, 6, 10])
@pytest.mark.parametrize("error", ["l", "m", "q", "h"])
def test_labeler_subpixel_accuracy(scale, error):
    """The label noise floor caps everything downstream; hold it near zero."""
    img, gt, _ = render(f"PDP-{scale}-{error}-abcdefghijklmnop", scale, error)
    res = label_image(img, LabelConfig())[0]
    assert res.record is not None, res.reason
    d = np.linalg.norm(np.asarray(res.record.centers()) - gt, axis=1)
    assert d.max() < 0.15, f"centre error {d.max():.3f} px"


def test_roles_are_canonical_not_detection_order():
    img, gt, _ = render("ROLE-CHECK-0123456789", 8)
    rec = label_image(img, LabelConfig())[0].record
    assert rec is not None
    assert [c.role for c in rec.capstones] == ["TL", "TR", "BL"]
    tl, tr, bl = (np.array(rec.by_role(r).center) for r in ("TL", "TR", "BL"))
    assert tr[0] > tl[0] and abs(tr[1] - tl[1]) < 2.0     # TR is to the right
    assert bl[1] > tl[1] and abs(bl[0] - tl[0]) < 2.0     # BL is below


def test_refinement_converges_from_a_bad_homography():
    """A single centroid pass is a contraction; the solve must iterate."""
    img, gt, ver = render("CONVERGE-TEST-abcdef", 10)
    from pdp.geometry import code_quad_module, homography_from_quad

    quad = code_quad_module(ver) * 10 + BORDER * 10 - 0.5
    h_true = homography_from_quad(quad, ver)

    prev = None
    for shift in (0.0, 1.0, 2.0, 4.0):
        h = h_true.copy()
        h[0, 2] += shift
        h[1, 2] += shift
        got = np.array([refine_capstone(img / 255.0, h, m)[0]
                        for m in pdp_centers_module(ver)])
        err = np.linalg.norm(got - gt, axis=1).max()
        assert err < 0.15, f"shift {shift}: error {err:.3f} px"
        if prev is not None:
            # Converged: the answer must not depend on where it started.
            assert np.allclose(got, prev, atol=1e-2)
        prev = got


def test_clipped_capstone_is_rejected_not_silently_biased():
    img, _, ver = render("CLIP-TEST-abcdefgh", 10)
    from pdp.geometry import code_quad_module, homography_from_quad

    quad = code_quad_module(ver) * 10 + BORDER * 10 - 0.5
    h = homography_from_quad(quad, ver)
    bl_mod = pdp_centers_module(ver)[2]

    _, res_ok, _ = refine_capstone(img / 255.0, h, bl_mod)
    assert np.isfinite(res_ok)

    # Crop away the bottom so BL's dark ring runs off the frame.
    bl_px = int((bl_mod[1] + BORDER) * 10)
    cropped = img[:bl_px + 8, :]
    _, res_bad, _ = refine_capstone(cropped / 255.0, h, bl_mod)
    assert not np.isfinite(res_bad), "clipped capstone must be rejected"


def test_decode_gate_rejects_undecodable_frames():
    rng = np.random.default_rng(0)
    noise = rng.random((120, 120))
    results = label_image(noise, LabelConfig())
    assert all(r.record is None for r in results)


def test_downscale_record_is_exact():
    """Transport uses the pixel-centre convention, not a naive x*s."""
    from pdp.data.io import apply_matrix, scale_matrix

    img, gt, _ = render("DOWNSCALE-abcdef", 12)
    rec = label_image(img, LabelConfig())[0].record
    assert rec is not None
    small = downscale_record(rec, rec.src_w // 4, rec.src_h // 4)

    m = scale_matrix(rec.src_w, rec.src_h, rec.src_w // 4, rec.src_h // 4)
    expect = apply_matrix(m, np.asarray(rec.centers()))
    assert np.allclose(np.asarray(small.centers()), expect, atol=1e-9)
    assert small.module_px == pytest.approx(rec.module_px * 0.25)

    # Naive scaling would be off by 0.5*(s-1) = 0.375 px here, which alone
    # exceeds the 0.3 px label-noise budget.
    naive = np.asarray(rec.centers()) * 0.25
    assert np.abs(expect - naive).max() > 0.3


def test_downscaled_record_matches_an_independent_label():
    """Transported labels must agree with labelling the resized image."""
    import cv2

    img, _, _ = render("DOWNSCALE-CROSSCHECK-0123456789", 16)
    rec = label_image(img, LabelConfig())[0].record
    assert rec is not None

    out = img.shape[0] // 4
    small_img = cv2.resize(img, (out, out), interpolation=cv2.INTER_AREA)
    direct = label_image(small_img, LabelConfig())[0].record
    if direct is None:
        pytest.skip("resized image did not decode")

    transported = np.asarray(downscale_record(rec, out, out).centers())
    d = np.linalg.norm(transported - np.asarray(direct.centers()), axis=1)
    assert d.max() < 0.35, f"transported vs independent: {d.max():.3f} px"


def test_otsu_on_bimodal_data():
    v = np.concatenate([np.full(500, 0.1), np.full(500, 0.9)])
    assert 0.2 < otsu_threshold(v) < 0.8
    assert otsu_threshold(np.full(100, 0.5)) == pytest.approx(0.5)


def test_require_agreement_refuses_to_run_with_one_backend():
    """Silently skipping the check would mislabel a corpus as high-purity."""
    from pdp.labeler.backends import ZXingBackend

    img, _, _ = render("AGREEMENT-abcdef", 8)
    cfg = LabelConfig(require_agreement=True)
    with pytest.raises(RuntimeError, match="two working backends"):
        label_image(img, cfg, backends=[ZXingBackend()])


def test_agreement_between_two_backends_marks_the_record():
    from pdp.labeler.backends import OpenCVBackend, ZXingBackend

    img, gt, _ = render("AGREEMENT-CHECK-0123456789", 8)
    cfg = LabelConfig(require_agreement=True, agreement_px=0.5)
    res = label_image(img, cfg, backends=[ZXingBackend(), OpenCVBackend()])[0]
    assert res.record is not None, res.reason
    assert res.record.extra.get("agreed_with")
    d = np.linalg.norm(np.asarray(res.record.centers()) - gt, axis=1)
    assert d.max() < 0.15
