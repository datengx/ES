"""ONNX export of the folded model.

ONNX is optional: the deployment path is the C blob, and a missing ONNX
toolchain must not be able to block an export that has already passed the
parity gate.
"""

from __future__ import annotations

from pathlib import Path

import torch


class OnnxUnavailable(RuntimeError):
    pass


def export_onnx(folded: torch.nn.Module, path: str | Path,
                batch: int = 1, opset: int = 17, dynamic_batch: bool = True
                ) -> str:
    cfg = folded.cfg
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(batch, cfg.in_channels, *cfg.input_hw)
    dynamic = {"input": {0: "batch"}, "output": {0: "batch"}} \
        if dynamic_batch else None
    try:
        torch.onnx.export(
            folded.eval(), dummy, str(path),
            input_names=["input"], output_names=["output"],
            opset_version=opset, dynamic_axes=dynamic,
            do_constant_folding=True,
        )
    except ImportError as exc:
        raise OnnxUnavailable(
            f"ONNX export needs extra packages ({exc}). "
            f"Install with: pip install onnx onnxscript"
        ) from exc
    return str(path)


def verify_onnx(folded: torch.nn.Module, path: str | Path,
                n: int = 32, tol: float = 1e-4) -> float:
    """Run onnxruntime against PyTorch; returns the max absolute difference."""
    import numpy as np

    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise OnnxUnavailable("pip install onnxruntime to verify") from exc

    cfg = folded.cfg
    x = np.random.default_rng(0).random(
        (n, cfg.in_channels, *cfg.input_hw)).astype(np.float32)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"input": x})[0]
    with torch.no_grad():
        ref = folded(torch.from_numpy(x)).numpy()
    d = float(np.abs(ref - got).max())
    if d > tol:
        raise AssertionError(f"ONNX differs from PyTorch by {d:.3e} > {tol:.0e}")
    return d
