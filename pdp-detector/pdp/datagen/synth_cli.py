"""`pdp-synth`: write a synthetic corpus to disk with exact labels.

    python -m pdp.datagen.synth_cli -n 50000 -o data/raw/synth \
        --labels data/labels/synth.jsonl --severity 0.7

Useful for pinning a fixed corpus for reproducible comparisons; ordinary
training generates synthetics on the fly instead, which is both faster and
strictly more diverse.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..geometry import PDP_ROLES
from ..labeler.refine import capstone_corners
from ..schema import Capstone, LabelRecord, write_jsonl
from .degrade import DegradeConfig, degrade
from .render import make_sample


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="pdp-synth", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", "--count", type=int, default=10000)
    ap.add_argument("-o", "--out", type=Path, required=True, help="image dir")
    ap.add_argument("--labels", type=Path, required=True, help="output JSONL")
    ap.add_argument("--size", default="120x120")
    ap.add_argument("--severity", type=float, default=0.7)
    ap.add_argument("--versions", default="1-10")
    ap.add_argument("--module-px", default="1.5-8.0")
    ap.add_argument("--max-tilt", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--session", default="synthetic")
    return ap


def _range(s: str, cast=float):
    a, _, b = s.partition("-")
    return cast(a), cast(b)


def main(argv: list[str] | None = None) -> int:
    import cv2

    from ..geometry import pdp_centers_module

    args = build_parser().parse_args(argv)
    w, _, h = args.size.lower().partition("x")
    out_w, out_h = int(w), int(h)
    vlo, vhi = _range(args.versions, int)
    mlo, mhi = _range(args.module_px, float)

    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    dcfg = DegradeConfig()
    records: list[LabelRecord] = []

    for i in range(args.count):
        s = make_sample(rng, out_w, out_h, version_range=(vlo, vhi),
                        module_px_range=(mlo, mhi), max_tilt_deg=args.max_tilt)
        img = degrade(s.image, rng, dcfg, args.severity, s.centers, s.module_px) \
            if args.severity > 0 else s.image

        rel = f"{i // 1000:04d}/{i:07d}.png"
        p = args.out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), np.clip(img * 255.0, 0, 255).astype(np.uint8))

        mods = pdp_centers_module(s.version)
        caps = [
            Capstone(role=r, center=[float(c[0]), float(c[1])],
                     corners=capstone_corners(s.homography, m, c).tolist(),
                     # Synthetic labels are exact by construction: the PDP
                     # positions are known before anything is rasterised, so
                     # there is no refinement and no residual to record.
                     refine_residual=0.0, refine_shift=0.0)
            for r, m, c in zip(PDP_ROLES, mods, s.centers)
        ]
        records.append(LabelRecord(
            image=rel, src_w=out_w, src_h=out_h, decoded=True,
            payload_sha1="", version=s.version, ecc_level=s.ecc_level,
            grid_size=17 + 4 * s.version, module_px=s.module_px,
            homography=np.asarray(s.homography).tolist(), capstones=caps,
            session=args.session, code_id=f"synth_{i}", labeler="synthetic",
        ))

        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{args.count}")

    n = write_jsonl(args.labels, records)
    print(f"wrote {n} records -> {args.labels}, images -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
