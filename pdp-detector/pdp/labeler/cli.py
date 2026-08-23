"""`qr_label`: image directory -> JSONL labels, with a rejection report.

    python -m pdp.labeler.cli data/raw/session_04 -o data/labels/session_04.jsonl \
        --session session_04 --downscale 120x120

The rejection histogram it prints at the end is not decoration.  It is the
first honest read on how hard your capture set is, and the `no_decode` bucket
is exactly the pool to hard-mine from in step 2 of the plan.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from ..schema import LabelRecord, write_jsonl
from .backends import available_backends
from .pipeline import LabelConfig, label_image, downscale_record

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".pgm", ".ppm", ".webp"}


def load_image(path: Path) -> np.ndarray:
    try:
        import cv2

        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            return img
    except ImportError:
        pass
    from PIL import Image

    return np.array(Image.open(path).convert("L"))


def iter_images(root: Path, recursive: bool = True):
    if root.is_file():
        yield root
        return
    it = root.rglob("*") if recursive else root.glob("*")
    for p in sorted(it):
        if p.is_file() and p.suffix.lower() in IMAGE_EXT:
            yield p


def parse_size(s: str) -> tuple[int, int]:
    w, _, h = s.lower().partition("x")
    return int(w), int(h)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="qr_label", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path, help="image file or directory")
    ap.add_argument("-o", "--out", type=Path, required=True, help="output JSONL")
    ap.add_argument("--root", type=Path, default=None,
                    help="path root recorded in the `image` field (default: input)")
    ap.add_argument("--session", default="", help="capture session id (split hygiene)")
    ap.add_argument("--code-id", default="",
                    help="physical code id; defaults to payload_sha1 when empty")
    ap.add_argument("--backends", default="zxingcpp,opencv,quirc")
    ap.add_argument("--require-agreement", action="store_true",
                    help="keep only frames two backends agree on (high-purity subset)")
    ap.add_argument("--agreement-px", type=float, default=0.5)
    ap.add_argument("--max-residual-modules", type=float, default=0.35,
                    help="structural gate: capstone self-consistency, in modules")
    ap.add_argument("--max-residual-px", type=float, default=0.30,
                    help="label-noise gate in FINAL pixels.  Only applied when "
                         "--downscale is given, i.e. when the record is "
                         "actually in production space; at capture resolution "
                         "an absolute pixel budget is meaningless (0.5 px at a "
                         "20 px module is excellent).  0 disables.")
    ap.add_argument("--min-orient-score", type=float, default=0.10)
    ap.add_argument("--refine-iters", type=int, default=2)
    ap.add_argument("--refine-tol", type=float, default=1e-3,
                    help="fixed-point convergence tolerance in px.  Loosening "
                         "to 1e-2 is ~1.7x faster and moves centres by up to "
                         "0.021 px; the default is precision-first because "
                         "labelling is offline and parallel.")
    ap.add_argument("--downscale", default="", metavar="WxH",
                    help="also transport labels to this production size")
    ap.add_argument("--rejects", type=Path, default=None,
                    help="write rejected image paths + reasons here (hard-mining pool)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--quiet", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = LabelConfig(
        max_residual_modules=args.max_residual_modules,
        min_orient_score=args.min_orient_score,
        refine_iters=args.refine_iters,
        refine_tol=args.refine_tol,
        backends=tuple(b.strip() for b in args.backends.split(",") if b.strip()),
        require_agreement=args.require_agreement,
        agreement_px=args.agreement_px,
    )
    backends = available_backends(cfg.backends)
    if not backends:
        print(f"error: no decoder backend available from {cfg.backends}", file=sys.stderr)
        return 2
    if cfg.require_agreement and len(backends) < 2:
        print(f"error: --require-agreement needs two working backends, but only "
              f"{[b.name for b in backends]} is available", file=sys.stderr)
        return 2
    if not args.quiet:
        print(f"backends: {', '.join(b.name for b in backends)}", file=sys.stderr)

    root = args.root or (args.input if args.input.is_dir() else args.input.parent)
    size = parse_size(args.downscale) if args.downscale else None

    records: list[LabelRecord] = []
    reasons: Counter[str] = Counter()
    rejects: list[tuple[str, str]] = []
    n_images = 0

    for path in iter_images(args.input):
        if args.limit and n_images >= args.limit:
            break
        n_images += 1
        try:
            img = load_image(path)
        except Exception as exc:  # noqa: BLE001
            reasons["read_error"] += 1
            rejects.append((str(path), f"read_error: {exc}"))
            continue

        try:
            rel = str(path.relative_to(root))
        except ValueError:
            rel = path.name
        results = label_image(img, cfg, image_path=rel, backends=backends)
        kept = 0
        for res in results:
            # Bucket by reason family so the histogram stays readable.
            reasons[res.reason.split("(")[0]] += 1
            if res.record is None:
                continue
            rec = res.record
            rec.session = args.session
            rec.code_id = args.code_id or rec.payload_sha1
            if size is not None:
                rec = downscale_record(rec, *size)
            # The module-space gate above measures capstone quality
            # independently of resolution.  This one is the label-noise budget
            # in the pixels the model is actually trained in -- so it only
            # means anything once the record has been transported to
            # production space.  Applied at capture resolution it rejects
            # excellent labels: 0.5 px at a 20 px module is 0.025 modules.
            if (size is not None and args.max_residual_px > 0
                    and rec.max_residual() > args.max_residual_px):
                reasons["residual_px"] += 1
                continue
            records.append(rec)
            kept += 1
        if kept == 0:
            why = "; ".join(r.reason for r in results) or "no_decode"
            rejects.append((str(path), why))

        if not args.quiet and n_images % 500 == 0:
            print(f"  {n_images} images, {len(records)} labels", file=sys.stderr)

    n = write_jsonl(args.out, records)

    if args.rejects:
        args.rejects.parent.mkdir(parents=True, exist_ok=True)
        with args.rejects.open("w", encoding="utf-8") as fh:
            for p, why in rejects:
                fh.write(json.dumps({"image": p, "reason": why}) + "\n")

    if not args.quiet:
        print(f"\n{n_images} images -> {n} labels ({n / max(1, n_images):.1%})",
              file=sys.stderr)
        print("rejection histogram:", file=sys.stderr)
        for why, cnt in reasons.most_common():
            print(f"  {why:24s} {cnt:7d}", file=sys.stderr)
        if records:
            res = np.array([r.max_residual() for r in records])
            mod = np.array([r.module_px for r in records])
            print(f"residual px  p50={np.percentile(res,50):.3f} "
                  f"p95={np.percentile(res,95):.3f} max={res.max():.3f}", file=sys.stderr)
            print(f"module px    p50={np.percentile(mod,50):.2f} "
                  f"min={mod.min():.2f} max={mod.max():.2f}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
