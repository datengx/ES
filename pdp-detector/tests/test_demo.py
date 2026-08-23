"""Demo figure rendering and payload verification."""

import hashlib

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from pdp.datagen.render import make_sample  # noqa: E402
from pdp.labeler.demo import (  # noqa: E402
    annotate, caption, make_inset, panel, record_notes,
)
from pdp.labeler.pipeline import LabelConfig, label_image  # noqa: E402
from pdp.labeler.verify_payloads import candidate_hashes  # noqa: E402


@pytest.fixture(scope="module")
def labelled():
    rng = np.random.default_rng(3)
    for _ in range(20):
        s = make_sample(rng, 320, 320, version_range=(2, 4),
                        module_px_range=(7, 9), max_tilt_deg=15,
                        require_full_symbol=True, contrast=(0.05, 0.95))
        res = label_image(s.image, LabelConfig())[0]
        if res.record is not None:
            return (s.image * 255).astype(np.uint8), res.record
    pytest.skip("no synthetic frame decoded")


def test_annotate_returns_a_colour_image_at_scale(labelled):
    img, rec = labelled
    out = annotate(img, [rec], scale=2.0)
    assert out.shape[:2] == (img.shape[0] * 2, img.shape[1] * 2)
    assert out.ndim == 3 and out.shape[2] == 3
    # Something must actually have been drawn.
    assert (out[..., 0] != out[..., 1]).any()


def test_annotation_is_subpixel_not_rounded(labelled):
    """A figure claiming sub-pixel accuracy must not round its own marks."""
    img, rec = labelled
    cap = rec.capstones[0]
    shifted = type(cap)(role=cap.role,
                        center=[cap.center[0] + 0.2, cap.center[1]],
                        corners=cap.corners,
                        refine_residual=cap.refine_residual)
    a = annotate(img, [rec], scale=8.0)
    rec2 = type(rec)(**{**rec.__dict__, "capstones": [shifted] + rec.capstones[1:]})
    b = annotate(img, [rec2], scale=8.0)
    # A 0.2 px shift at 8x display must change the rendering.
    assert not np.array_equal(a, b)


def test_inset_has_a_fixed_size_regardless_of_module_scale(labelled):
    img, rec = labelled
    small = make_inset(img, rec.capstones[0], out_size=200, module_px=3.0)
    large = make_inset(img, rec.capstones[0], out_size=200, module_px=12.0)
    for t in (small, large):
        assert max(t.shape[:2]) == pytest.approx(200, abs=12)


def test_inset_handles_a_capstone_at_the_frame_edge(labelled):
    img, rec = labelled
    cap = rec.capstones[0]
    edge = type(cap)(role=cap.role, center=[1.0, 1.0], corners=cap.corners,
                     refine_residual=0.0)
    out = make_inset(img, edge, out_size=160, module_px=8.0)
    assert out.size > 0 and out.ndim == 3


def test_caption_never_clips_its_text():
    for n in (1, 2, 3, 4):
        for h in (0, 22, 26, 60):
            bar = caption(400, [f"line {i}" for i in range(n)], height=h)
            assert bar.shape[0] == (h or (16 + 20 * n + 6))
            if h >= 22:
                assert (bar > 60).any(), "text must be visible in the bar"


def test_panel_assembles_without_error(labelled):
    img, rec = labelled
    out = panel(img, [rec], "title", record_notes(rec), scale=1.5,
                n_insets=3, width=940)
    assert out.shape[1] == 940
    assert out.shape[0] > img.shape[0]


def test_payload_candidate_hashes_accept_reencodings():
    text = "héllo QR"
    expected = text.encode("utf-8")
    cands = candidate_hashes(expected)
    assert hashlib.sha1(expected).hexdigest() in cands
    # The same text in latin-1 is a correct decode reported differently.
    assert hashlib.sha1(text.encode("iso-8859-1")).hexdigest() in cands
    # Genuinely different content must not match.
    assert hashlib.sha1(b"something else").hexdigest() not in cands
