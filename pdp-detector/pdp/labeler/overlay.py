"""`qc_overlay`: draw labels back onto images for visual audit.

Plan 1.3: review ~200 overlays before trusting the pipeline.  This is not
optional -- a systematically shifted or role-swapped label set trains a model
that is confidently wrong, and no downstream metric will tell you why.

Each capstone gets its centre cross, its outer 7x7 outline, and its role
letter; the symbol quad is drawn from the homography so a bad orientation is
immediately obvious (the letters land in the wrong corners).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..geometry import apply_h, code_quad_module
from ..schema import LabelRecord, read_jsonl

ROLE_COLOR = {"TL": (0, 255, 0), "TR": (0, 128, 255), "BL": (255, 0, 255)}


def draw_record(img: np.ndarray, rec: LabelRecord, zoom: int = 4) -> np.ndarray:
    """Return a BGR overlay image, upscaled `zoom`x so sub-pixel marks show."""
    import cv2

    g = np.asarray(img)
    if g.ndim == 2:
        g = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    g = cv2.resize(g, (g.shape[1] * zoom, g.shape[0] * zoom),
                   interpolation=cv2.INTER_NEAREST)

    def pt(p):
        # Pixel-centre convention: (x,y) -> centre of that sample once zoomed.
        return (int(round((p[0] + 0.5) * zoom)), int(round((p[1] + 0.5) * zoom)))

    h = np.asarray(rec.homography)
    quad = apply_h(h, code_quad_module(rec.version))
    cv2.polylines(g, [np.array([pt(p) for p in quad], np.int32)], True,
                  (64, 64, 64), 1, cv2.LINE_AA)

    for cap in rec.capstones:
        col = ROLE_COLOR[cap.role]
        cv2.polylines(g, [np.array([pt(p) for p in cap.corners], np.int32)],
                      True, col, 1, cv2.LINE_AA)
        cx, cy = pt(cap.center)
        r = max(3, zoom)
        cv2.line(g, (cx - r, cy), (cx + r, cy), col, 1, cv2.LINE_AA)
        cv2.line(g, (cx, cy - r), (cx, cy + r), col, 1, cv2.LINE_AA)
        cv2.circle(g, (cx, cy), max(2, zoom // 2), col, 1, cv2.LINE_AA)
        cv2.putText(g, cap.role, (cx + r + 2, cy - r - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35 * zoom / 4, col, 1, cv2.LINE_AA)

    banner = (f"v{rec.version} {rec.ecc_level} mod={rec.module_px:.2f}px "
              f"resid={rec.max_residual():.3f} [{rec.labeler}]")
    cv2.putText(g, banner, (4, 4 + int(10 * zoom / 4)), cv2.FONT_HERSHEY_SIMPLEX,
                0.32 * zoom / 4, (0, 255, 255), 1, cv2.LINE_AA)
    return g


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="qc_overlay", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels", type=Path, help="JSONL produced by qr_label")
    ap.add_argument("--root", type=Path, required=True, help="image root")
    ap.add_argument("-o", "--out", type=Path, required=True, help="overlay output dir")
    ap.add_argument("--zoom", type=int, default=4)
    ap.add_argument("--limit", type=int, default=200,
                    help="how many overlays to render (default: the 200 to review)")
    ap.add_argument("--worst-first", action="store_true",
                    help="order by refine residual, worst first -- audit these")
    return ap


def main(argv: list[str] | None = None) -> int:
    import cv2

    args = build_parser().parse_args(argv)
    recs = list(read_jsonl(args.labels))
    if args.worst_first:
        recs.sort(key=lambda r: -r.max_residual())
    args.out.mkdir(parents=True, exist_ok=True)

    n = 0
    for rec in recs[: args.limit or None]:
        src = args.root / rec.image
        img = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"missing image: {src}")
            continue
        if (img.shape[1], img.shape[0]) != (rec.src_w, rec.src_h):
            img = cv2.resize(img, (rec.src_w, rec.src_h), interpolation=cv2.INTER_AREA)
        out = args.out / (Path(rec.image).with_suffix("").name + f"_{n:05d}.png")
        cv2.imwrite(str(out), draw_record(img, rec, args.zoom))
        n += 1
    print(f"wrote {n} overlays to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
