"""`pdp-eval`: run the dual scoreboard against a checkpoint.

    python -m pdp.eval.cli --ckpt runs/exp1/best.pt \
        --labels data/labels/test.jsonl --root data/raw \
        --hard-labels data/labels/hard.jsonl --negatives 2000

Reports recall and precision separately on each corpus, plus the score-
threshold sweep that sets the operating point against the false-positive
budget.  Evaluate on held-out *real* failures: synthetic-augmented validation
flatters the model badly, because the augmenter and the model were tuned
against the same idea of what a hard frame looks like.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..datagen.negatives import KINDS, make_negative
from ..model.decode import decode
from ..model.pdpnet import PRESETS, build
from ..schema import read_jsonl

DEFAULT_TOL = 2.0


def load_model(ckpt: Path | None, preset: str):
    model = build(preset)
    if ckpt is not None:
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
    return model.eval()


@torch.no_grad()
def predict(model, images: list[np.ndarray], batch: int = 64
            ) -> tuple[list[np.ndarray], list[np.ndarray]]:
    pts_all, sc_all = [], []
    for i in range(0, len(images), batch):
        chunk = np.stack(images[i:i + batch]).astype(np.float32)[:, None]
        out = model(torch.from_numpy(chunk))
        pts, sc = decode(out, k=3, stride=model.cfg.downscale)
        pts_all.extend(pts.numpy())
        sc_all.extend(sc.numpy())
    return pts_all, sc_all


def load_corpus(labels: list[Path], root: Path, size: tuple[int, int]
                ) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Load frames at the model's input size with centres moved to match.

    The scale that matters is from the *record's* space to `size`, not from
    the file's.  A record written with `--downscale 120x120` already holds
    120 px coordinates even when the file on disk is 1280x960, so rescaling by
    the file's dimensions would shrink correct labels by a further 9x -- and
    every metric downstream would still compute, on nonsense.
    """
    from ..data.io import load_record_at

    imgs, gts = [], []
    for lp in labels:
        for rec in read_jsonl(lp):
            got = load_record_at(root, rec, size)
            if got is None:
                continue
            img, g = got
            imgs.append(img)
            gts.append(g)
    return imgs, gts


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="pdp-eval", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--preset", default="spec", choices=sorted(PRESETS))
    ap.add_argument("--labels", nargs="*", type=Path, default=[],
                    help="real-easy held-out corpus (precision scoreboard)")
    ap.add_argument("--hard-labels", nargs="*", type=Path, default=[],
                    help="real-hard corpus (recall scoreboard)")
    ap.add_argument("--root", type=Path, default=Path("data/raw"))
    ap.add_argument("--negatives", type=int, default=2000)
    ap.add_argument("--tol", type=float, default=DEFAULT_TOL)
    ap.add_argument("--threshold", type=float, default=0.6,
                    help="score above which a peak counts as a capstone.  "
                         "0.6 measured on occluded frames: recall 0.965 for "
                         "0.07 spurious detections per frame; 0.3 admits "
                         "0.55/frame, 0.7 starts costing real capstones "
                         "under noise.")
    ap.add_argument("--fp-budget", type=float, default=0.01)
    ap.add_argument("--size", default="120x120")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--decode-rate", action="store_true",
                    help="also measure end-to-end decode rate: rectify by the "
                         "predicted centres and attempt a real decode")
    ap.add_argument("--sensitivity", action="store_true",
                    help="decode rate vs injected centre error, on the "
                         "ground-truth centres -- calibrates the recall bar")
    return ap


def main(argv: list[str] | None = None) -> int:
    from .metrics import DetectionStats, false_positive_rate

    args = build_parser().parse_args(argv)
    w, _, h = args.size.lower().partition("x")
    size = (int(w), int(h))

    model = load_model(args.ckpt, args.preset)
    results: dict = {}

    for name, paths in (("real_easy", args.labels), ("real_hard", args.hard_labels)):
        if not paths:
            continue
        imgs, gts = load_corpus(paths, args.root, size)
        if not imgs:
            print(f"{name}: no images found")
            continue
        pts, scs = predict(model, imgs)
        stats = DetectionStats()
        for p, s, g in zip(pts, scs, gts):
            keep = s >= args.threshold
            stats.add(p[keep], g, args.tol)
        results[name] = stats.report(args.tol)
        print(f"\n=== {name} ({len(imgs)} frames) ===")
        for k, v in results[name].items():
            print(f"  {k:18s} {v:.4f}" if isinstance(v, float) else f"  {k:18s} {v}")

        if args.decode_rate:
            from .decode_rate import decode_rate

            preds = [p[s >= args.threshold][:3] for p, s in zip(pts, scs)]
            dr = decode_rate(imgs, preds)
            results[name]["end_to_end"] = dr
            print(f"  --- end-to-end decode (the number that matters) ---")
            for k, v in dr.items():
                print(f"  {k:18s} {v:.4f}" if isinstance(v, float)
                      else f"  {k:18s} {v}")

        if args.sensitivity:
            from .decode_rate import sensitivity_curve

            print("  --- decode rate vs centre error (on GT centres) ---")
            rows = sensitivity_curve(imgs, gts, [0.0, 0.5, 1.0, 2.0, 3.0, 5.0])
            for r in rows:
                print(f"    +/-{r['noise_px']:.1f} px -> "
                      f"decode_rate {r['decode_rate']:.3f}")
            results[name]["sensitivity"] = rows
            print("    (the knee is the accuracy this optics/code mix "
                  "actually demands)")

    if args.negatives:
        rng = np.random.default_rng(args.seed)
        negs, kinds = [], []
        for _ in range(args.negatives):
            img, kind = make_negative(rng, size[1], size[0])
            negs.append(img)
            kinds.append(kind)
        _, nsc = predict(model, negs)

        fp = false_positive_rate([np.zeros((3, 2))] * len(negs), nsc, args.threshold)
        results["negatives"] = {"fp_per_frame": fp, "frames": len(negs)}
        print(f"\n=== negatives ({len(negs)} frames) ===")
        print(f"  fp_per_frame @ thr={args.threshold:.2f}   {fp:.5f}"
              f"   budget {args.fp_budget:g}"
              f"   {'OK' if fp <= args.fp_budget else 'OVER BUDGET'}")

        # Per-kind breakdown: one structure class dominating the false
        # positives is actionable, an aggregate number is not.
        per_kind: dict[str, list[float]] = {}
        for k, s in zip(kinds, nsc):
            per_kind.setdefault(k, []).append(float((s >= args.threshold).sum()))
        print("  by structure class:")
        for k in sorted(per_kind, key=lambda k: -float(np.mean(per_kind[k]))):
            print(f"    {k:20s} {np.mean(per_kind[k]):.4f} det/frame")
        results["negatives"]["by_kind"] = {
            k: float(np.mean(v)) for k, v in per_kind.items()
        }

        # Threshold sweep against the FP budget.
        print("\n  threshold sweep (fp/frame):")
        for t in (0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9):
            f = false_positive_rate([np.zeros((3, 2))] * len(negs), nsc, t)
            mark = " <- meets budget" if f <= args.fp_budget else ""
            print(f"    thr={t:.2f}  {f:.5f}{mark}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json_out}")

    if not results:
        print("nothing to evaluate: pass --labels, --hard-labels or --negatives")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
