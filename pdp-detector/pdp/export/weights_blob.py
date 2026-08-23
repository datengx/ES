"""Serialise a BN-folded PDPNet to the flat blob the C runtime loads.

Format (little-endian throughout):

    magic          char[4]   "PDPN"
    format_version u32       = 1
    downscale      u32
    in_channels    u32
    input_h        u32
    input_w        u32
    feat_h         u32
    feat_w         u32
    n_layers       u32
    per layer:
        cin        u32
        cout       u32
        ksize      u32
        dilation   u32
        pad        u32
        relu       u32       1 = ReLU follows, 0 = raw output (the head)
        weight     f32[cout][cin][k][k]     NCHW, PyTorch order
        bias       f32[cout]

Deliberately flat and self-describing: the runtime allocates from the header
alone, so adding a layer or changing a width needs no C change, and a blob
built for a different architecture fails loudly at load instead of reading
past the end of a buffer.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

MAGIC = b"PDPN"
FORMAT_VERSION = 1


def collect_layers(folded: nn.Module) -> list[tuple[nn.Conv2d, bool]]:
    """Ordered (conv, has_relu) pairs from a folded PDPNet."""
    layers: list[tuple[nn.Conv2d, bool]] = []
    for block in folded.body:
        convs = [m for m in block.modules() if isinstance(m, nn.Conv2d)]
        if len(convs) != 1:
            raise ValueError(f"expected one Conv2d per block, got {len(convs)}")
        has_relu = any(isinstance(m, nn.ReLU) for m in block.modules())
        layers.append((convs[0], has_relu))
    layers.append((folded.head, False))
    return layers


def export_blob(folded: nn.Module, path: str | Path) -> dict:
    cfg = folded.cfg
    layers = collect_layers(folded)
    fh, fw = cfg.feature_hw

    buf = bytearray()
    buf += MAGIC
    buf += struct.pack("<8I", FORMAT_VERSION, cfg.downscale, cfg.in_channels,
                       cfg.input_hw[0], cfg.input_hw[1], fh, fw, len(layers))

    for conv, relu in layers:
        k = conv.kernel_size[0]
        if conv.kernel_size[0] != conv.kernel_size[1]:
            raise ValueError("only square kernels are supported")
        if conv.stride != (1, 1):
            raise ValueError("only stride-1 convolutions are supported")
        if conv.groups != 1:
            raise ValueError("only dense (groups=1) convolutions are supported")
        buf += struct.pack("<6I", conv.in_channels, conv.out_channels, k,
                           conv.dilation[0], conv.padding[0], int(relu))
        w = conv.weight.detach().cpu().numpy().astype("<f4", copy=False)
        b = (conv.bias.detach().cpu().numpy() if conv.bias is not None
             else np.zeros(conv.out_channels, dtype=np.float32))
        buf += np.ascontiguousarray(w).tobytes()
        buf += np.ascontiguousarray(b.astype("<f4", copy=False)).tobytes()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))
    return {
        "path": str(path), "bytes": len(buf), "layers": len(layers),
        "params": int(sum(c.weight.numel() + (c.bias.numel() if c.bias is not None else 0)
                          for c, _ in layers)),
    }


def save_tensor(arr: np.ndarray, path: str | Path) -> None:
    """Raw little-endian f32 dump, for the parity harness."""
    a = np.ascontiguousarray(np.asarray(arr, dtype="<f4"))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(a.tobytes())


def load_tensor(path: str | Path, shape: tuple[int, ...]) -> np.ndarray:
    a = np.frombuffer(Path(path).read_bytes(), dtype="<f4")
    return a.reshape(shape).astype(np.float32)
