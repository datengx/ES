"""Analytic cost and receptive-field analysis.

Both numbers are computed from the config rather than measured, so they are
available before a single weight is allocated and cannot drift from what the
exported C runtime will do.
"""

from __future__ import annotations

from dataclasses import dataclass

from .pdpnet import PDPNetConfig


@dataclass
class LayerCost:
    name: str
    cin: int
    cout: int
    k: int
    dilation: int
    h: int
    w: int
    macs: int
    params: int
    rf_cells: int


@dataclass
class ModelCost:
    layers: list[LayerCost]
    total_macs: int
    total_params: int
    rf_cells: int
    downscale: int

    @property
    def total_flops(self) -> int:
        """One MAC = one multiply + one add."""
        return 2 * self.total_macs

    @property
    def rf_input_px(self) -> int:
        return self.rf_cells * self.downscale

    def table(self) -> str:
        rows = [f"{'layer':<10}{'cin':>5}{'cout':>6}{'dil':>5}"
                f"{'HxW':>10}{'MMAC':>10}{'params':>9}{'RF cells':>10}"]
        for l in self.layers:
            rows.append(
                f"{l.name:<10}{l.cin:>5}{l.cout:>6}{l.dilation:>5}"
                f"{f'{l.h}x{l.w}':>10}{l.macs / 1e6:>10.2f}{l.params:>9}"
                f"{l.rf_cells:>10}"
            )
        rows.append(
            f"{'TOTAL':<10}{'':>5}{'':>6}{'':>5}{'':>10}"
            f"{self.total_macs / 1e6:>10.2f}{self.total_params:>9}"
            f"{self.rf_cells:>10}"
        )
        return "\n".join(rows)


def analyze(cfg: PDPNetConfig | None = None) -> ModelCost:
    cfg = cfg or PDPNetConfig()
    fh, fw = cfg.feature_hw
    layers: list[LayerCost] = []

    cin = cfg.stem_channels
    rf = 1
    for i, (cout, d) in enumerate(zip(cfg.channels, cfg.dilations)):
        k = 3
        macs = cin * cout * k * k * fh * fw
        params = cin * cout * k * k          # bias-free: BN folds in later
        rf += (k - 1) * d
        layers.append(LayerCost(f"conv{i + 1}", cin, cout, k, d, fh, fw,
                                macs, params, rf))
        cin = cout

    head_macs = cin * cfg.head_channels * fh * fw
    head_params = cin * cfg.head_channels + cfg.head_channels
    layers.append(LayerCost("head", cin, cfg.head_channels, 1, 1, fh, fw,
                            head_macs, head_params, rf))

    # BatchNorm contributes 2 learnable parameters per channel while training;
    # they fold into the conv weights at export, so they are not counted in
    # the deployed parameter total.
    return ModelCost(
        layers=layers,
        total_macs=sum(l.macs for l in layers),
        total_params=sum(l.params for l in layers),
        rf_cells=rf,
        downscale=cfg.downscale,
    )


BUDGET_MMAC = 25.0
BUDGET_MFLOP = 50.0
TARGET_RF_PX = 120


def report(cfg: PDPNetConfig | None = None) -> str:
    cfg = cfg or PDPNetConfig()
    c = analyze(cfg)
    out = [c.table(), ""]
    out.append(f"input {cfg.input_hw[0]}x{cfg.input_hw[1]}  "
               f"feature {c.layers[0].h}x{c.layers[0].w}  "
               f"downscale {c.downscale}x (pixel_unshuffle, 0 MAC)")
    out.append(f"cost   {c.total_macs / 1e6:.2f} MMAC / "
               f"{c.total_flops / 1e6:.2f} MFLOP per frame")
    out.append(f"params {c.total_params} (deployed, BN folded)")
    out.append(f"RF     {c.rf_cells} cells = {c.rf_input_px} px at input scale")

    if c.total_macs / 1e6 > BUDGET_MMAC * 1.05:
        out.append("")
        out.append(f"!! OVER BUDGET: {c.total_macs / 1e6:.1f} MMAC against a "
                   f"{BUDGET_MMAC:.0f} MMAC target "
                   f"({c.total_macs / 1e6 / BUDGET_MMAC:.2f}x).")
        out.append("   Try preset 'tiny', or narrow the last two blocks.")
    if c.rf_input_px < TARGET_RF_PX:
        out.append("")
        out.append(f"!! RECEPTIVE FIELD SHORT: {c.rf_input_px} px against a "
                   f"{TARGET_RF_PX} px target.")
        out.append("   The network cannot see the whole frame, so it must "
                   "reject false finder patterns")
        out.append("   without ever seeing the quiet zone or code body. "
                   "Dilation is free -- preset")
        out.append("   'rf120' fixes this at identical MAC and parameter cost.")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    import argparse

    from .pdpnet import PRESETS

    ap = argparse.ArgumentParser(description="PDPNet cost / receptive field")
    ap.add_argument("--preset", default=None, choices=sorted(PRESETS),
                    help="analyse one preset (default: all)")
    args = ap.parse_args(argv)

    names = [args.preset] if args.preset else sorted(PRESETS)
    for i, name in enumerate(names):
        if i:
            print()
        print(f"===== preset: {name} =====")
        print(report(PDPNetConfig(**PRESETS[name])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
