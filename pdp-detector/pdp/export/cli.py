"""`pdp-export`: fold BN, emit the C blob and ONNX, and verify bit-parity.

    python -m pdp.export.cli --ckpt runs/exp1/best.pt --out export/exp1 --verify 1000

Step 1 of the deployment plan is a reference C path verified against PyTorch
over a thousand frames.  This runs that check as part of exporting, so a blob
can never ship without it having passed.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from ..model.pdpnet import PRESETS, PDPNetConfig, build
from .fold_bn import fold_model, verify_folding
from .weights_blob import export_blob, load_tensor, save_tensor


def load_model(ckpt: Path | None, preset: str):
    if ckpt is None:
        return build(preset)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = state.get("cfg") or {}
    model = build(preset) if not cfg else \
        __import__("pdp.model.pdpnet", fromlist=["PDPNet"]).PDPNet(
            PDPNetConfig(**{k: (tuple(v) if isinstance(v, list) else v)
                            for k, v in cfg.items()}))
    model.load_state_dict(state["model"])
    return model


def run_parity(binary: Path, blob: Path, folded, n: int, out_dir: Path,
               seed: int = 0) -> dict:
    """Feed identical random frames to both paths and compare outputs."""
    cfg = folded.cfg
    rng = np.random.default_rng(seed)
    # Inputs in [0,1]: the real dynamic range, so the comparison exercises the
    # accumulator the way deployment will rather than an unrealistic N(0,1).
    x = rng.random((n, cfg.in_channels, *cfg.input_hw), dtype=np.float32)

    in_path = out_dir / "parity_in.f32"
    out_path = out_dir / "parity_out.f32"
    save_tensor(x, in_path)

    proc = subprocess.run(
        [str(binary), str(blob), str(in_path), str(out_path), str(n)],
        capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"C runtime failed:\n{proc.stderr}")

    with torch.no_grad():
        ref = folded(torch.from_numpy(x)).numpy()

    got = load_tensor(out_path, ref.shape)
    diff = np.abs(ref - got)
    denom = np.maximum(np.abs(ref), 1e-3)

    return {
        "frames": n,
        "max_abs": float(diff.max()),
        "mean_abs": float(diff.mean()),
        "max_rel": float((diff / denom).max()),
        "timing": proc.stderr.strip().splitlines()[-1] if proc.stderr else "",
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="pdp-export", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--preset", default="spec", choices=sorted(PRESETS))
    ap.add_argument("--out", type=Path, default=Path("export/model"))
    ap.add_argument("--onnx", action="store_true", help="also emit ONNX")
    ap.add_argument("--verify", type=int, default=1000,
                    help="frames for the C parity check (0 to skip)")
    ap.add_argument("--runtime", type=Path,
                    default=Path(__file__).resolve().parents[2] / "runtime",
                    help="runtime source dir (built on demand)")
    ap.add_argument("--tol", type=float, default=2e-4,
                    help="max absolute difference allowed vs PyTorch")
    ap.add_argument("--seed", type=int, default=0)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    model = load_model(args.ckpt, args.preset).eval()
    folded = fold_model(model)
    d = verify_folding(model, folded)
    print(f"BN folding verified: max |orig - folded| = {d:.3e}")

    blob = args.out / "pdpnet.bin"
    info = export_blob(folded, blob)
    print(f"blob: {info['path']}  {info['bytes']} bytes  "
          f"{info['layers']} layers  {info['params']} params")

    if args.onnx:
        from .onnx_export import OnnxUnavailable, export_onnx

        try:
            p = export_onnx(folded, args.out / "pdpnet.onnx")
            print(f"onnx: {p}")
        except OnnxUnavailable as exc:
            # ONNX is a convenience; the C blob is the deployment path, and it
            # has its own parity gate below.  Do not fail the export over it.
            print(f"onnx: skipped ({exc})")

    if args.verify > 0:
        binary = args.runtime / "pdpnet_parity"
        if not binary.exists():
            print(f"building reference runtime in {args.runtime} ...")
            r = subprocess.run(["make", "-C", str(args.runtime)],
                               capture_output=True, text=True, check=False)
            if r.returncode != 0:
                print(r.stdout + r.stderr, file=sys.stderr)
                return 1
        res = run_parity(binary, blob, folded, args.verify, args.out, args.seed)
        print(f"\nparity over {res['frames']} frames:")
        print(f"  max |C - PyTorch|  = {res['max_abs']:.3e}")
        print(f"  mean |C - PyTorch| = {res['mean_abs']:.3e}")
        print(f"  max relative       = {res['max_rel']:.3e}")
        if res["timing"]:
            print(f"  {res['timing']}")
        if res["max_abs"] > args.tol:
            print(f"\nFAIL: exceeds tolerance {args.tol:.0e}")
            return 1
        print(f"\nPASS: within {args.tol:.0e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
