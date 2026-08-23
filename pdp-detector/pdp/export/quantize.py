"""Int8 post-training quantisation: per-channel weights, per-tensor activations.

Read the expectation before spending time here.  ARMv8.0 -- which is what a
Cortex-A53 is -- has no SDOT instruction.  Int8 convolution therefore lowers to
SMULL/SMLAL widening chains plus requantisation, and the realistic speedup is
about 2x, not the 4x the datatype suggests.  Get the FP32 kernels right first;
quantise only if FP32 misses the budget on real silicon under sustained load.

Calibration uses ~1000 frames drawn from the *deployment* distribution.  Using
clean or synthetic frames sets activation ranges too narrow, and the resulting
clipping shows up as exactly the sort of small systematic centre shift the
offset head cannot recover from.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn


@dataclass
class QuantParams:
    weight_scale: np.ndarray            # per output channel
    input_scale: float
    output_scale: float
    name: str = ""


@dataclass
class CalibrationStats:
    """Running activation ranges, collected with forward hooks."""
    mins: dict = field(default_factory=dict)
    maxs: dict = field(default_factory=dict)
    absmax: dict = field(default_factory=dict)
    hist: dict = field(default_factory=dict)

    def observe(self, name: str, t: torch.Tensor) -> None:
        a = t.detach().abs().max().item()
        self.mins[name] = min(self.mins.get(name, float("inf")),
                              t.detach().min().item())
        self.maxs[name] = max(self.maxs.get(name, float("-inf")),
                              t.detach().max().item())
        self.absmax[name] = max(self.absmax.get(name, 0.0), a)
        self.hist.setdefault(name, []).append(a)

    def scale(self, name: str, percentile: float = 99.99) -> float:
        """Activation scale from a high percentile, not the absolute max.

        One specular highlight in one calibration frame is enough to double
        the range and cost a full bit of resolution on every other frame.
        """
        vals = np.array(self.hist.get(name, [self.absmax.get(name, 1.0)]))
        a = float(np.percentile(vals, percentile))
        return max(a, 1e-8) / 127.0


def quantize_weights_per_channel(w: torch.Tensor
                                 ) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-output-channel int8 weights.

    Per-channel rather than per-tensor because output channels in a folded
    conv carry the BatchNorm scale, and those scales routinely span two orders
    of magnitude -- a single tensor-wide scale would flush the small channels
    to zero.
    """
    a = w.detach().cpu().numpy().astype(np.float64)
    flat = a.reshape(a.shape[0], -1)
    scale = np.maximum(np.abs(flat).max(axis=1), 1e-12) / 127.0
    q = np.clip(np.round(flat / scale[:, None]), -127, 127).astype(np.int8)
    return q.reshape(a.shape), scale


def collect_calibration(model: nn.Module, frames: np.ndarray,
                        batch: int = 32) -> CalibrationStats:
    """Run `frames` through the model, recording per-layer activation ranges."""
    stats = CalibrationStats()
    handles = []

    def hook(name):
        def fn(_mod, inp, out):
            stats.observe(f"{name}.in", inp[0])
            stats.observe(f"{name}.out", out)
        return fn

    for name, m in model.named_modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(hook(name)))

    model.eval()
    with torch.no_grad():
        for i in range(0, len(frames), batch):
            x = torch.from_numpy(
                np.asarray(frames[i:i + batch], dtype=np.float32))
            if x.ndim == 3:
                x = x[:, None]
            model(x)

    for h in handles:
        h.remove()
    return stats


def quantization_report(model: nn.Module, stats: CalibrationStats) -> str:
    """Per-layer weight and activation ranges, plus a simulated error.

    Simulating the round-trip is the cheap way to find the layer that will
    lose accuracy before writing a single int8 kernel.
    """
    lines = [f"{'layer':<16}{'w_scale min':>14}{'w_scale max':>14}"
             f"{'act_absmax':>12}{'sim err':>10}"]
    for name, m in model.named_modules():
        if not isinstance(m, nn.Conv2d):
            continue
        q, s = quantize_weights_per_channel(m.weight)
        deq = torch.from_numpy(
            (q.astype(np.float64) * s.reshape(-1, *([1] * (q.ndim - 1))))
        ).float()
        err = (m.weight.detach() - deq).abs().max().item()
        a = stats.absmax.get(f"{name}.out", float("nan"))
        lines.append(f"{name:<16}{s.min():>14.3e}{s.max():>14.3e}"
                     f"{a:>12.4f}{err:>10.2e}")
    return "\n".join(lines)


def simulate_int8(model: nn.Module, frames: np.ndarray,
                  stats: CalibrationStats) -> dict:
    """Fake-quantise weights in place and measure the output delta.

    A cheap upper bound on what int8 costs in accuracy, without writing the
    kernels.  If this already moves centres by more than a fraction of a
    pixel, int8 is not worth pursuing on this model.
    """
    import copy

    ref_model = model.eval()
    with torch.no_grad():
        x = torch.from_numpy(np.asarray(frames[:64], dtype=np.float32))
        if x.ndim == 3:
            x = x[:, None]
        ref = ref_model(x)

    q_model = copy.deepcopy(ref_model)
    with torch.no_grad():
        for m in q_model.modules():
            if isinstance(m, nn.Conv2d):
                q, s = quantize_weights_per_channel(m.weight)
                shape = (-1,) + (1,) * (m.weight.dim() - 1)
                m.weight.copy_(torch.from_numpy(
                    q.astype(np.float64) * s.reshape(shape)).float())
        got = q_model(x)

    d = (ref - got).abs()
    return {
        "max_abs_delta": float(d.max()),
        "mean_abs_delta": float(d.mean()),
        "heatmap_max_delta": float(d[:, 0].max()),
        "offset_max_delta": float(d[:, 1:3].max()),
    }
