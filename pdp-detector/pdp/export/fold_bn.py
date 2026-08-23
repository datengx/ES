"""Fold BatchNorm into the preceding convolution.

Free at inference and it matters at this size: each BN is a per-channel scale
and shift over a 30x30x48 tensor, which on an A53 is another full pass over
the activation -- pure memory traffic on a design that is already memory
bound, for arithmetic that can be baked into weights that are loaded anyway.

    y = gamma * (conv(x) - mu) / sqrt(var + eps) + beta
      = conv'(x) + b',   with   s = gamma / sqrt(var + eps)
        W' = W * s[:, None, None, None]
        b' = beta - mu * s          (conv had no bias)
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn


def fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    if bn.running_mean is None or bn.running_var is None:
        raise ValueError("BatchNorm has no running stats; call .eval() on a "
                         "trained model, not a freshly constructed one")
    fused = nn.Conv2d(
        conv.in_channels, conv.out_channels, conv.kernel_size,
        stride=conv.stride, padding=conv.padding, dilation=conv.dilation,
        groups=conv.groups, bias=True,
    )
    w = conv.weight.detach().clone()
    gamma = bn.weight.detach() if bn.weight is not None \
        else torch.ones(conv.out_channels)
    beta = bn.bias.detach() if bn.bias is not None \
        else torch.zeros(conv.out_channels)
    s = gamma / torch.sqrt(bn.running_var.detach() + bn.eps)

    fused.weight.data = w * s.reshape(-1, 1, 1, 1)
    b = conv.bias.detach().clone() if conv.bias is not None \
        else torch.zeros(conv.out_channels)
    fused.bias.data = (b - bn.running_mean.detach()) * s + beta
    return fused


def fold_model(model: nn.Module) -> nn.Module:
    """Return a copy with every Conv2d+BatchNorm2d pair folded."""
    out = copy.deepcopy(model).eval()
    for parent in out.modules():
        if not isinstance(parent, nn.Sequential):
            continue
        children = list(parent.named_children())
        i = 0
        while i < len(children) - 1:
            (n0, m0), (n1, m1) = children[i], children[i + 1]
            if isinstance(m0, nn.Conv2d) and isinstance(m1, nn.BatchNorm2d):
                setattr(parent, n0, fold_conv_bn(m0, m1))
                setattr(parent, n1, nn.Identity())
                i += 2
            else:
                i += 1
    return out


def verify_folding(model: nn.Module, folded: nn.Module,
                   shape: tuple[int, ...] = (4, 1, 120, 120),
                   tol: float = 1e-4) -> float:
    """Max abs difference between the original and folded model."""
    model = model.eval()
    folded = folded.eval()
    with torch.no_grad():
        x = torch.randn(*shape)
        d = (model(x) - folded(x)).abs().max().item()
    if d > tol:
        raise AssertionError(f"BN folding changed the output by {d:.3e} > {tol:.0e}")
    return d
