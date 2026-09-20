"""PDPNet: heatmap + offset regressor for QR finder-pattern centres.

Design notes carried over from the plan, with the reasoning that makes each
choice non-obvious:

* **Space-to-depth, not strided conv,** for the 4x reduction.  `pixel_unshuffle`
  is a pure memory reshuffle: zero FLOPs, zero parameters, and lossless, where
  a stride-4 conv both costs MACs and throws away three quarters of the
  samples before the network has decided what matters.

* **Dense 3x3, not depthwise-separable.**  Counterintuitive, and correct for
  this target.  Depthwise conv performs roughly one MAC per byte of activation
  it touches, and the A53's 64-bit-wide NEON datapath with a 2-cycle FMLA runs
  out of memory bandwidth long before it runs out of arithmetic.  A dense
  32-channel 3x3 sustains a far higher fraction of peak than a separable block
  of the same nominal cost.

* **Dilation on the later blocks.**  Receptive field is load-bearing here: to
  *reject* a false finder pattern the network has to see the quiet zone and
  the code body, not just three concentric rings.  Dilation buys that for
  free -- it changes no shape, no parameter count and no MAC count.  Use
  `pdp.model.macs` to check what the configured ladder actually reaches;
  an undersized field is the main way this model ends up no better than the
  rule-based detector it is meant to back up.

* **Predict centres, not outer corners.**  A capstone centre is
  rotation-invariant and stays well defined under heavy blur; the outer
  corners do not.  Corners are recovered geometrically from the three centres
  afterwards, which the existing classical code already knows how to do.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

# Bias that makes the initial sigmoid output ~0.1, i.e. -log((1-p)/p) at
# p=0.1.  Without it the head starts at p=0.5 on ~900 cells of which 3 are
# positive, the background term dominates by two orders of magnitude, and the
# model collapses to all-background before the offset head learns anything.
HEAD_BIAS_INIT = -2.19


class ConvBNReLU(nn.Sequential):
    def __init__(self, cin: int, cout: int, k: int = 3, padding: int = 1,
                 dilation: int = 1):
        super().__init__(
            nn.Conv2d(cin, cout, k, padding=padding, dilation=dilation, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )


@dataclass
class PDPNetConfig:
    """Architecture knobs.  Defaults are the plan's literal specification."""
    downscale: int = 4
    channels: tuple[int, ...] = (32, 32, 48, 48)
    dilations: tuple[int, ...] = (1, 1, 2, 3)
    in_channels: int = 1
    input_hw: tuple[int, int] = (120, 120)
    # Predict each capstone's 4 outer block corners as offsets from its
    # centre, in addition to the centre itself.  Three centres give 6
    # equations for a homography's 8 DOF, so centre-only output can never
    # recover perspective -- measured, decode rate falls to 0.67 at 60 deg of
    # tilt even with exact centres, while a homography from 12 corners holds
    # at 1.00.  The extra channels are a 1x1 conv at 30x30: under 2% of MACs.
    predict_corners: bool = False

    def __post_init__(self) -> None:
        if len(self.channels) != len(self.dilations):
            raise ValueError("channels and dilations must be the same length")

    @property
    def head_channels(self) -> int:
        """[heatmap, dx, dy] plus 4 corners x (dx, dy) when enabled."""
        return 3 + (8 if self.predict_corners else 0)

    @property
    def stem_channels(self) -> int:
        return self.in_channels * self.downscale * self.downscale

    @property
    def feature_hw(self) -> tuple[int, int]:
        return (self.input_hw[0] // self.downscale,
                self.input_hw[1] // self.downscale)


# Named presets.  `spec` is exactly what the plan writes down; `rf120` differs
# only in the dilation ladder, costs identically many MACs and parameters, and
# is the one that actually reaches the ~120 px receptive field the plan asks
# for (see docs/model_budget.md).
# `a53` and `a53s8` target a SINGLE Cortex-A53 core.  One core at 1.6 GHz with
# 2 MAC/cycle gives ~8 MMAC in 5 ms at 50% of peak -- so the plan's 25 MMAC is
# a four-core budget, and none of the presets above fit on one core.  The two
# single-core presets spend that budget differently:
#   a53    keeps the 4x downscale, so the offset head still only has to cover
#          +-2 px, but the network is very narrow (7k parameters).
#   a53s8  keeps the channel width and buys the MACs back with an 8x
#          downscale.  Five times the parameters, but a 15x15 heatmap: the
#          offset head covers +-4 px, and two capstones of a small code can
#          land in neighbouring cells.
# Which wins is an empirical question -- train both.
PRESETS: dict[str, dict] = {
    "spec": {},
    "rf120": {"dilations": (1, 2, 4, 8)},
    "tiny": {"channels": (24, 24, 32, 32), "dilations": (1, 2, 4, 8)},
    "a53": {"channels": (12, 12, 16, 16), "dilations": (1, 2, 4, 8)},
    "a53s8": {"downscale": 8, "channels": (24, 24, 32, 32),
              "dilations": (1, 1, 2, 3)},
    # Same networks, with the corner head that makes perspective recoverable.
    "a53c": {"channels": (12, 12, 16, 16), "dilations": (1, 2, 4, 8),
             "predict_corners": True},
    "rf120c": {"dilations": (1, 2, 4, 8), "predict_corners": True},
}


class PDPNet(nn.Module):
    def __init__(self, cfg: PDPNetConfig | None = None, **overrides):
        super().__init__()
        if cfg is None:
            cfg = PDPNetConfig(**overrides)
        elif overrides:
            cfg = PDPNetConfig(**{**cfg.__dict__, **overrides})
        self.cfg = cfg

        layers: list[nn.Module] = []
        cin = cfg.stem_channels
        for cout, d in zip(cfg.channels, cfg.dilations):
            layers.append(ConvBNReLU(cin, cout, 3, padding=d, dilation=d))
            cin = cout
        self.body = nn.Sequential(*layers)
        self.head = nn.Conv2d(cin, cfg.head_channels, 1)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        # Heatmap channel only: the offset channels want a zero prior, which
        # is what "predict the centre of the cell" means.
        with torch.no_grad():
            self.head.bias[0].fill_(HEAD_BIAS_INIT)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(N,1,120,120) -> (N,3,30,30) raw logits/offsets."""
        x = F.pixel_unshuffle(x, self.cfg.downscale)
        return self.head(self.body(x))


def build(preset: str = "spec", **overrides) -> PDPNet:
    if preset not in PRESETS:
        raise KeyError(f"unknown preset {preset!r}; have {sorted(PRESETS)}")
    return PDPNet(PDPNetConfig(**{**PRESETS[preset], **overrides}))
