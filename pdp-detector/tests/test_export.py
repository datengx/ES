"""Export tests, including the C runtime parity gate.

The C tests skip cleanly when there is no compiler, so the suite still runs on
a training box; on CI with a toolchain they are the contract that the deployed
kernel and PyTorch agree.
"""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pdp.export.fold_bn import fold_conv_bn, fold_model, verify_folding  # noqa: E402
from pdp.export.quantize import (  # noqa: E402
    collect_calibration, quantize_weights_per_channel, simulate_int8,
)
from pdp.export.weights_blob import export_blob, load_tensor, save_tensor  # noqa: E402
from pdp.model.pdpnet import build  # noqa: E402

RUNTIME = Path(__file__).resolve().parents[1] / "runtime"


def trained_ish(preset="tiny"):
    """A model with non-trivial BatchNorm running stats."""
    m = build(preset)
    m.train()
    for _ in range(4):
        m(torch.randn(8, 1, 120, 120))
    return m.eval()


def test_bn_folding_preserves_output():
    m = trained_ish()
    d = verify_folding(m, fold_model(m))
    assert d < 1e-4


def test_bn_folding_removes_all_batchnorm():
    f = fold_model(trained_ish())
    assert not any(isinstance(x, torch.nn.BatchNorm2d) for x in f.modules())
    assert f.body[0][0].bias is not None


def test_fold_conv_bn_matches_manual_math():
    conv = torch.nn.Conv2d(3, 4, 3, padding=1, bias=False)
    bn = torch.nn.BatchNorm2d(4)
    bn.running_mean.normal_()
    bn.running_var.uniform_(0.5, 2.0)
    bn.weight.data.uniform_(0.5, 1.5)
    bn.bias.data.normal_()
    conv.eval(); bn.eval()
    fused = fold_conv_bn(conv, bn).eval()
    x = torch.randn(2, 3, 12, 12)
    with torch.no_grad():
        assert torch.allclose(bn(conv(x)), fused(x), atol=1e-5)


def test_blob_is_self_describing(tmp_path):
    f = fold_model(trained_ish())
    info = export_blob(f, tmp_path / "m.bin")
    data = (tmp_path / "m.bin").read_bytes()
    assert data[:4] == b"PDPN"
    assert info["layers"] == len(f.cfg.channels) + 1
    assert info["bytes"] == len(data)


def test_tensor_roundtrip(tmp_path):
    a = np.random.rand(3, 4, 5).astype(np.float32)
    save_tensor(a, tmp_path / "t.f32")
    assert np.array_equal(load_tensor(tmp_path / "t.f32", a.shape), a)


def test_per_channel_weight_quantization():
    w = torch.randn(8, 4, 3, 3)
    w[0] *= 100.0           # one channel with a wildly different scale
    q, s = quantize_weights_per_channel(w)
    assert q.dtype == np.int8 and q.shape == w.shape
    assert s.shape == (8,)
    deq = q.astype(np.float64) * s.reshape(-1, 1, 1, 1)
    err = np.abs(deq - w.numpy())

    # Quantisation error is bounded in absolute terms by half a step, per
    # channel.  (Relative error is the wrong metric: a weight near zero has
    # unbounded relative error by construction and it does not matter.)
    assert (err.reshape(8, -1).max(axis=1) <= s / 2 * 1.001).all()

    # The point of per-channel scaling: channel 0 is 100x larger, and must not
    # drag the others' resolution down with it.  Each channel's step size
    # tracks its own magnitude, so every channel keeps ~7 bits of signal.
    chan_max = np.abs(w.numpy()).reshape(8, -1).max(axis=1)
    assert np.allclose(s, chan_max / 127.0)
    snr = chan_max / (s / 2)
    assert snr.min() > 200.0


def test_int8_simulation_runs():
    f = fold_model(trained_ish())
    frames = np.random.rand(32, 120, 120).astype(np.float32)
    stats = collect_calibration(f, frames)
    assert stats.absmax
    r = simulate_int8(f, frames, stats)
    assert all(np.isfinite(v) for v in r.values())


# ---------------------------------------------------------------- C runtime

def have_cc():
    return shutil.which("cc") or shutil.which("gcc")


@pytest.fixture
def parity_binary():
    """Host binary, rebuilt on demand.

    Function-scoped rather than module-scoped on purpose: the cross-target
    test cleans the build directory out from under the host binary, so a
    cached path from an earlier test can point at a file that no longer
    exists.
    """
    if not have_cc():
        pytest.skip("no C compiler")
    binary = RUNTIME / "pdpnet_parity"
    if not binary.exists():
        subprocess.run(["make", "-C", str(RUNTIME), "clean"],
                       capture_output=True, check=False)
    r = subprocess.run(["make", "-C", str(RUNTIME)], capture_output=True,
                       text=True, check=False)
    if r.returncode != 0 or not binary.exists():
        pytest.skip(f"runtime build failed:\n{r.stdout}\n{r.stderr}")
    return binary


@pytest.mark.parametrize("preset", ["spec", "rf120", "tiny"])
def test_c_runtime_matches_pytorch(parity_binary, tmp_path, preset):
    """Step 1 of deployment: reference C verified against PyTorch."""
    f = fold_model(trained_ish(preset))
    blob = tmp_path / "m.bin"
    export_blob(f, blob)

    n = 64
    rng = np.random.default_rng(0)
    x = rng.random((n, 1, 120, 120), dtype=np.float32)
    save_tensor(x, tmp_path / "in.f32")

    r = subprocess.run([str(parity_binary), str(blob), str(tmp_path / "in.f32"),
                        str(tmp_path / "out.f32"), str(n)],
                       capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr

    with torch.no_grad():
        ref = f(torch.from_numpy(x)).numpy()
    got = load_tensor(tmp_path / "out.f32", ref.shape)
    assert np.abs(ref - got).max() < 2e-4


def test_c_runtime_rejects_a_corrupt_blob(parity_binary, tmp_path):
    bad = tmp_path / "bad.bin"
    bad.write_bytes(b"NOPE" + b"\x00" * 64)
    r = subprocess.run([str(parity_binary), str(bad), str(bad), str(bad)],
                       capture_output=True, text=True, check=False)
    assert r.returncode != 0
    assert "magic" in r.stderr.lower()


def test_c_runtime_rejects_inconsistent_shapes(parity_binary, tmp_path):
    """A blob is a file: it can be stale, truncated, or from another build."""
    import struct

    f = fold_model(trained_ish("tiny"))
    good = tmp_path / "good.bin"
    export_blob(f, good)
    data = bytearray(good.read_bytes())

    # feat_h no longer equals input_h / downscale.
    bad = bytearray(data)
    struct.pack_into("<I", bad, 4 + 5 * 4, 31)      # feat_h field
    p = tmp_path / "bad_shape.bin"
    p.write_bytes(bytes(bad))
    r = subprocess.run([str(parity_binary), str(p), str(p), str(p)],
                       capture_output=True, text=True, check=False)
    assert r.returncode != 0 and "shape" in r.stderr.lower()

    # Truncated mid-weights.
    p2 = tmp_path / "trunc.bin"
    p2.write_bytes(bytes(data[: len(data) // 2]))
    r2 = subprocess.run([str(parity_binary), str(p2), str(p2), str(p2)],
                        capture_output=True, text=True, check=False)
    assert r2.returncode != 0
    assert "truncated" in r2.stderr.lower() or "shape" in r2.stderr.lower()


# ------------------------------------------------------- cross-target (NEON)

def have_aarch64():
    return (shutil.which("aarch64-linux-gnu-gcc")
            and shutil.which("qemu-aarch64-static")
            and Path("/usr/aarch64-linux-gnu").is_dir())


@pytest.mark.skipif(not have_aarch64(),
                    reason="no aarch64 cross toolchain / qemu-user")
def test_neon_kernels_match_pytorch(tmp_path):
    """The host build never compiles the NEON path, so host parity proves
    nothing about the kernels that actually ship.  Cross-compile for
    Cortex-A53 and run under emulation: this checks correctness of the NEON
    code, not its speed (emulated timings are meaningless)."""
    r = subprocess.run(["make", "-C", str(RUNTIME), "aarch64"],
                       capture_output=True, text=True, check=False)
    if r.returncode != 0:
        pytest.skip(f"cross build failed:\n{r.stdout}\n{r.stderr}")

    binary = RUNTIME / "pdpnet_parity_aarch64"
    assert binary.exists()

    f = fold_model(trained_ish("tiny"))
    blob = tmp_path / "m.bin"
    export_blob(f, blob)

    n = 32
    x = np.random.default_rng(0).random((n, 1, 120, 120), dtype=np.float32)
    save_tensor(x, tmp_path / "in.f32")

    run = subprocess.run(
        ["qemu-aarch64-static", "-L", "/usr/aarch64-linux-gnu", str(binary),
         str(blob), str(tmp_path / "in.f32"), str(tmp_path / "out.f32"), str(n)],
        capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr

    with torch.no_grad():
        ref = f(torch.from_numpy(x)).numpy()
    got = load_tensor(tmp_path / "out.f32", ref.shape)
    assert np.abs(ref - got).max() < 2e-4

    # Rebuild the host binary the other tests depend on.  A plain `make` is
    # not enough: the cross build leaves aarch64 object files that are newer
    # than their sources, so make would happily link them with the host
    # compiler.  Clean first.
    subprocess.run(["make", "-C", str(RUNTIME), "clean"],
                   capture_output=True, check=False)
    subprocess.run(["make", "-C", str(RUNTIME)], capture_output=True, check=False)


@pytest.mark.parametrize("threads", [1, 2, 4])
def test_threading_does_not_change_results(parity_binary, tmp_path, threads):
    """Work is split by output channel; the split must not alter the answer."""
    f = fold_model(trained_ish("tiny"))
    blob = tmp_path / "m.bin"
    export_blob(f, blob)

    n = 24
    x = np.random.default_rng(1).random((n, 1, 120, 120), dtype=np.float32)
    save_tensor(x, tmp_path / "in.f32")
    out = tmp_path / f"out{threads}.f32"

    r = subprocess.run([str(parity_binary), str(blob), str(tmp_path / "in.f32"),
                        str(out), str(n), str(threads)],
                       capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr

    with torch.no_grad():
        ref = f(torch.from_numpy(x)).numpy()
    got = load_tensor(out, ref.shape)
    assert np.abs(ref - got).max() < 2e-4


def test_thread_pool_does_not_deadlock(parity_binary, tmp_path):
    """Launch the threaded runtime repeatedly and require every run to finish.

    A concurrency test that runs once proves nothing.  The dispatch race this
    guards against -- workers latching a shared generation counter at start-up
    and missing the first job -- hung roughly one launch in five, and passed a
    single-run test cleanly.  The race lives in thread start-up, so it needs
    many *process* launches to surface, not many iterations inside one.
    """
    f = fold_model(trained_ish("tiny"))
    blob = tmp_path / "m.bin"
    export_blob(f, blob)

    x = np.random.default_rng(2).random((2, 1, 120, 120), dtype=np.float32)
    save_tensor(x, tmp_path / "in.f32")

    launches, hung = 40, []
    for i in range(launches):
        try:
            r = subprocess.run(
                [str(parity_binary), str(blob), str(tmp_path / "in.f32"),
                 str(tmp_path / f"out{i}.f32"), "2", "4"],
                capture_output=True, timeout=20, check=False)
            if r.returncode != 0:
                hung.append(f"launch {i}: rc={r.returncode}")
        except subprocess.TimeoutExpired:
            hung.append(f"launch {i}: TIMED OUT (deadlock)")

    assert not hung, (f"{len(hung)}/{launches} threaded launches failed:\n  "
                      + "\n  ".join(hung[:10]))
