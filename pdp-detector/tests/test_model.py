import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pdp.data.dataset import TargetEncoder  # noqa: E402
from pdp.model.decode import decode_numpy, nms, order_roles  # noqa: E402
from pdp.model.loss import PDPLoss, focal_loss, offset_loss  # noqa: E402
from pdp.model.macs import analyze  # noqa: E402
from pdp.model.pdpnet import HEAD_BIAS_INIT, PDPNetConfig, PRESETS, build  # noqa: E402


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_shapes_and_param_count(preset):
    m = build(preset).eval()
    y = m(torch.zeros(2, 1, 120, 120))
    fh, fw = m.cfg.feature_hw
    assert y.shape == (2, m.cfg.head_channels, fh, fw)
    cost = analyze(m.cfg)
    deployed = sum(p.numel() for n, p in m.named_parameters()
                   if "body" not in n or "0.weight" in n.replace("body.", ""))
    # Analytic count must match the conv+head weights the exporter writes.
    conv = sum(mm.weight.numel() for mm in m.modules()
               if isinstance(mm, torch.nn.Conv2d))
    conv += m.head.bias.numel()
    assert cost.total_params == conv
    assert deployed > 0


def test_head_bias_prevents_background_collapse():
    m = build("spec")
    assert m.head.bias[0].item() == pytest.approx(HEAD_BIAS_INIT)
    p = torch.sigmoid(m.head.bias[0]).item()
    assert 0.05 < p < 0.2, "initial heatmap prior should be low, not 0.5"
    assert m.head.bias[1].item() == 0.0 and m.head.bias[2].item() == 0.0


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_encoder_and_decoder_agree_on_stride(preset):
    """A stride-8 model trained against a stride-4 encoder learns targets that
    are wrong by a factor of two and still reports a plausible loss.  Nothing
    checks this at runtime, so pin it here."""
    from pdp.data.dataset import TargetEncoder
    from pdp.model.decode import decode_numpy

    cfg = PDPNetConfig(**PRESETS[preset])
    enc = TargetEncoder.for_model(cfg)
    assert (enc.stride, enc.out_h, enc.out_w) == (cfg.downscale,) + cfg.feature_hw

    rng = np.random.default_rng(0)
    worst, n = 0.0, 0
    for _ in range(400):
        c = rng.uniform(12, 107, size=(3, 2))
        if min(np.linalg.norm(c[i] - c[j])
               for i in range(3) for j in range(i + 1, 3)) < 4 * cfg.downscale:
            continue
        n += 1
        hm, off, _ = enc.encode(c)
        p = np.clip(hm, 1e-6, 1 - 1e-6)
        out = np.concatenate([np.log(p / (1 - p)), off], 0)
        pts, _ = decode_numpy(out, 3, cfg.downscale)
        worst = max(worst, float(np.abs(np.array(sorted(pts.tolist()))
                                        - np.array(sorted(c.tolist()))).max()))
    assert n > 50
    assert worst < 1e-3, f"{preset}: round-trip error {worst}"


def test_single_core_presets_fit_the_budget():
    """One A53 core at 1.6 GHz gives 6.4-9.6 MMAC in 5 ms; the plan's 25 MMAC
    is a four-core figure."""
    for preset, limit in (("a53", 6.5), ("a53s8", 8.0)):
        c = analyze(PDPNetConfig(**PRESETS[preset]))
        assert c.total_macs / 1e6 <= limit
        assert c.rf_input_px >= 120


def test_pixel_unshuffle_is_free_and_lossless():
    cost = analyze(PDPNetConfig())
    # The 4x reduction contributes no layer and therefore no MACs.
    assert all(l.h == 30 and l.w == 30 for l in cost.layers)
    x = torch.randn(1, 1, 120, 120)
    y = torch.nn.functional.pixel_unshuffle(x, 4)
    assert y.shape == (1, 16, 30, 30)
    assert torch.equal(torch.nn.functional.pixel_shuffle(y, 4), x)


def test_dilation_is_free_but_changes_receptive_field():
    spec = analyze(PDPNetConfig(**PRESETS["spec"]))
    rf120 = analyze(PDPNetConfig(**PRESETS["rf120"]))
    assert spec.total_macs == rf120.total_macs
    assert spec.total_params == rf120.total_params
    assert rf120.rf_input_px > spec.rf_input_px
    assert rf120.rf_input_px >= 120, "rf120 preset must cover the frame"


def test_tiny_preset_meets_the_stated_budget():
    c = analyze(PDPNetConfig(**PRESETS["tiny"]))
    assert c.total_macs / 1e6 <= 25.0
    assert c.total_flops / 1e6 <= 50.0
    assert c.rf_input_px >= 120


def test_spec_preset_costs_what_it_costs():
    """Guard the two numbers that differ from the plan's prose."""
    c = analyze(PDPNetConfig(**PRESETS["spec"]))
    assert c.total_macs == 43_675_200
    assert c.rf_input_px == 60


def test_encode_decode_roundtrip_is_exact():
    enc = TargetEncoder()
    rng = np.random.default_rng(0)
    worst = 0.0
    n = 0
    for _ in range(400):
        c = rng.uniform(8, 111, size=(3, 2))
        if min(np.linalg.norm(c[i] - c[j])
               for i in range(3) for j in range(i + 1, 3)) < 24:
            continue
        n += 1
        hm, off, _ = enc.encode(c)
        p = np.clip(hm, 1e-6, 1 - 1e-6)
        out = np.concatenate([np.log(p / (1 - p)), off], 0)
        pts, _ = decode_numpy(out, 3, 4)
        got = np.array(sorted(pts.tolist()))
        exp = np.array(sorted(c.tolist()))
        worst = max(worst, float(np.abs(got - exp).max()))
    assert n > 100
    assert worst < 1e-3, f"decode must invert encode; worst {worst}"


def test_heatmap_peak_is_exactly_one():
    """Focal loss identifies positives by target == 1.0 exactly."""
    enc = TargetEncoder()
    for _ in range(50):
        c = np.random.default_rng().uniform(10, 110, size=(1, 2))
        hm, _, mask = enc.encode(c)
        assert hm.max() == 1.0
        assert mask.sum() == 1


def test_offsets_are_within_half_a_cell():
    enc = TargetEncoder()
    rng = np.random.default_rng(2)
    for _ in range(200):
        c = rng.uniform(6, 113, size=(3, 2))
        _, off, mask = enc.encode(c)
        m = mask[0] > 0
        assert np.abs(off[0][m]).max() <= 0.5 + 1e-6
        assert np.abs(off[1][m]).max() <= 0.5 + 1e-6


def test_nms_keeps_only_local_maxima():
    h = torch.zeros(1, 1, 10, 10)
    h[0, 0, 5, 5] = 1.0
    h[0, 0, 5, 6] = 0.8      # adjacent, must be suppressed
    h[0, 0, 1, 1] = 0.6      # separate peak, must survive
    out = nms(h)[0, 0]
    assert out[5, 5] == 1.0
    assert out[5, 6] == 0.0
    assert out[1, 1] == 0.6


def test_focal_loss_rewards_the_right_answer():
    enc = TargetEncoder()
    hm, _, _ = enc.encode(np.array([[40.0, 50.0], [80.0, 50.0], [40.0, 90.0]]))
    t = torch.from_numpy(hm)[None]
    perfect = focal_loss(torch.logit(t.clamp(1e-4, 1 - 1e-4)), t)
    background = focal_loss(torch.full_like(t, -10.0), t)
    assert perfect < 0.5 < background


def test_focal_loss_handles_pure_negative_frames():
    t = torch.zeros(1, 1, 30, 30)
    loss = focal_loss(torch.zeros_like(t), t)
    assert torch.isfinite(loss) and loss > 0


def test_offset_loss_only_counts_masked_cells():
    pred = torch.ones(1, 2, 30, 30)
    tgt = torch.zeros(1, 2, 30, 30)
    mask = torch.zeros(1, 1, 30, 30)
    assert offset_loss(pred, tgt, mask).item() == 0.0
    mask[0, 0, 5, 5] = 1.0
    assert offset_loss(pred, tgt, mask).item() == pytest.approx(1.0)


def test_order_roles_under_rotation_and_permutation():
    rng = np.random.default_rng(5)
    for _ in range(200):
        th = rng.uniform(0, 2 * np.pi)
        s = rng.uniform(20, 40)
        r = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        base = np.array([[0, 0], [s, 0], [0, s]], float)   # TL, TR, BL
        pts = base @ r.T + rng.uniform(20, 80, size=2)
        got = order_roles(pts[rng.permutation(3)])
        assert np.allclose(got, pts, atol=1e-6)


def test_one_training_step_reduces_loss():
    torch.manual_seed(0)
    m = build("tiny")
    enc = TargetEncoder()
    c = np.array([[40.0, 50.0], [80.0, 50.0], [40.0, 90.0]])
    hm, off, mask = enc.encode(c)
    x = torch.rand(2, 1, 120, 120)
    hm = torch.from_numpy(hm)[None].repeat(2, 1, 1, 1)
    off = torch.from_numpy(off)[None].repeat(2, 1, 1, 1)
    mask = torch.from_numpy(mask)[None].repeat(2, 1, 1, 1)

    crit = PDPLoss()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    first, last = None, None
    for _ in range(30):
        loss, _ = crit(m(x), hm, off, mask)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else float(loss.detach())
        last = float(loss.detach())
    assert last < first * 0.5, f"{first} -> {last}"


# ------------------------------------------------------------ corner head

def test_corner_head_adds_eight_channels_and_little_cost():
    """Three centres give 6 equations for a homography's 8 DOF, so centre-only
    output cannot recover perspective at any accuracy.  The corner channels
    are a 1x1 conv at feature resolution -- they must stay nearly free."""
    for base, withc in (("a53", "a53c"), ("rf120", "rf120c")):
        b = analyze(PDPNetConfig(**PRESETS[base]))
        c = analyze(PDPNetConfig(**PRESETS[withc]))
        assert PDPNetConfig(**PRESETS[base]).head_channels == 3
        assert PDPNetConfig(**PRESETS[withc]).head_channels == 11
        assert c.total_macs > b.total_macs
        assert (c.total_macs - b.total_macs) / b.total_macs < 0.02


def test_corner_encode_decode_roundtrip_is_exact():
    """Corners must survive encode -> decode as faithfully as centres."""
    from pdp.data.dataset import TargetEncoder
    from pdp.model.decode import decode_with_corners

    cfg = PDPNetConfig(**PRESETS["rf120c"])
    enc = TargetEncoder.for_model(cfg)
    assert enc.n_corners == 4

    rng = np.random.default_rng(0)
    worst_c = worst_q = 0.0
    n = 0
    for _ in range(300):
        c = rng.uniform(20, 99, size=(3, 2))
        if min(np.linalg.norm(c[i] - c[j])
               for i in range(3) for j in range(i + 1, 3)) < 28:
            continue
        n += 1
        half = rng.uniform(4.0, 12.0)
        q = c[:, None, :] + np.array([[-half, -half], [half, -half],
                                      [half, half], [-half, half]])[None]
        hm, off, _ = enc.encode(c, q)
        p = np.clip(hm, 1e-6, 1 - 1e-6)
        out = torch.from_numpy(
            np.concatenate([np.log(p / (1 - p)), off], 0).astype(np.float32))[None]
        pts, cors, _ = decode_with_corners(out, k=3, stride=cfg.downscale)

        gp = np.array(sorted(pts[0].numpy().tolist()))
        ep = np.array(sorted(c.tolist()))
        worst_c = max(worst_c, float(np.abs(gp - ep).max()))

        got_q = cors[0].numpy()
        for j in range(3):
            k = int(np.argmin(np.linalg.norm(c - pts[0].numpy()[j], axis=1)))
            worst_q = max(worst_q, float(np.abs(np.sort(got_q[j], axis=0)
                                                - np.sort(q[k], axis=0)).max()))
    assert n > 50
    assert worst_c < 1e-3, f"centre round-trip {worst_c}"
    assert worst_q < 1e-2, f"corner round-trip {worst_q}"


def test_corner_loss_is_reported_separately():
    from pdp.data.dataset import TargetEncoder
    from pdp.model.loss import PDPLoss

    enc = TargetEncoder.for_model(PDPNetConfig(**PRESETS["rf120c"]))
    c = np.array([[40.0, 50.0], [80.0, 50.0], [40.0, 90.0]])
    q = c[:, None, :] + np.array([[-14, -14], [14, -14], [14, 14], [-14, 14]])[None]
    hm, off, mask = enc.encode(c, q)

    def t(a):
        return torch.from_numpy(a)[None]

    _, parts = PDPLoss()(build("rf120c")(torch.rand(1, 1, 120, 120)),
                         t(hm), t(off), t(mask))
    assert "loss_cor" in parts and np.isfinite(parts["loss_cor"])
    assert parts["loss_cor"] > 0

    hm2, off2, mask2 = TargetEncoder.for_model(
        PDPNetConfig(**PRESETS["rf120"])).encode(c)
    _, parts2 = PDPLoss()(build("rf120")(torch.rand(1, 1, 120, 120)),
                          t(hm2), t(off2), t(mask2))
    assert "loss_cor" not in parts2


def test_decode_with_corners_rejects_a_centre_only_model():
    from pdp.model.decode import decode_with_corners

    with pytest.raises(ValueError, match="no corner head"):
        decode_with_corners(torch.zeros(1, 3, 30, 30))


# ------------------------------------------------- variable-count detection

def test_decode_detections_returns_a_variable_count():
    """The heatmap was never limited to three capstones -- `decode`'s
    hardcoded k was.  Occlusion and multi-symbol frames both need this."""
    from pdp.data.dataset import TargetEncoder
    from pdp.model.decode import decode_detections

    enc = TargetEncoder()
    for n_caps in (0, 1, 2, 3, 5):
        c = np.array([[20.0 + 24 * i, 20.0 + 20 * (i % 3)] for i in range(n_caps)]
                     ).reshape(-1, 2)
        hm, off, _ = enc.encode(c)
        p = np.clip(hm, 1e-6, 1 - 1e-6)
        out = torch.from_numpy(
            np.concatenate([np.log(p / (1 - p)), off], 0).astype(np.float32))[None]
        got = decode_detections(out, threshold=0.6, max_detections=12)[0]
        assert len(got) == n_caps, f"{n_caps} capstones -> {len(got)} detections"
        if n_caps:
            exp = np.array(sorted(c.tolist()))
            assert np.abs(np.array(sorted(got.points.tolist())) - exp).max() < 1e-2


def test_decode_detections_handles_more_than_three():
    """A frame with four symbols has twelve capstones; k=3 would find three."""
    from pdp.data.dataset import TargetEncoder
    from pdp.model.decode import decode, decode_detections

    enc = TargetEncoder()
    c = np.array([[16.0 + 28 * (i % 4), 16.0 + 28 * (i // 4)] for i in range(12)])
    hm, off, _ = enc.encode(c)
    p = np.clip(hm, 1e-6, 1 - 1e-6)
    out = torch.from_numpy(
        np.concatenate([np.log(p / (1 - p)), off], 0).astype(np.float32))[None]

    assert len(decode_detections(out, threshold=0.6, max_detections=12)[0]) == 12
    # The fixed-k primitive still finds only three, by construction.
    pts, _ = decode(out, k=3)
    assert pts.shape[1] == 3


def test_decode_detections_carries_corners_when_present():
    from pdp.data.dataset import TargetEncoder
    from pdp.model.decode import decode_detections

    cfg = PDPNetConfig(**PRESETS["rf120c"])
    enc = TargetEncoder.for_model(cfg)
    c = np.array([[40.0, 50.0], [88.0, 50.0]])
    q = c[:, None, :] + np.array([[-12, -12], [12, -12], [12, 12], [-12, 12]])[None]
    hm, off, _ = enc.encode(c, q)
    p = np.clip(hm, 1e-6, 1 - 1e-6)
    out = torch.from_numpy(
        np.concatenate([np.log(p / (1 - p)), off], 0).astype(np.float32))[None]

    got = decode_detections(out, threshold=0.6)[0]
    assert len(got) == 2
    assert got.corners is not None and got.corners.shape == (2, 4, 2)
    # Two capstones give 8 corners -- enough to over-determine a homography,
    # where two centres give only 4 equations for 8 DOF.
    assert got.corners.reshape(-1, 2).shape[0] == 8


def test_decode_detections_reports_nothing_on_an_empty_heatmap():
    from pdp.model.decode import decode_detections

    out = torch.full((2, 3, 30, 30), -10.0)
    for d in decode_detections(out, threshold=0.6):
        assert len(d) == 0 and d.points.shape == (0, 2)
