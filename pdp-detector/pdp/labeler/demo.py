"""`pdp-demo`: publication-quality annotated figures of detected PDPs.

`qc_overlay` exists to audit 200 frames quickly.  This renders a small number
of frames properly: the symbol quad, each capstone's outer 7x7 ring, the
sub-pixel centre, and magnified insets that make a 0.1 px centre placement
actually visible.

Sub-pixel marks are drawn with OpenCV's fixed-point `shift` parameter rather
than by rounding to integer pixels.  That matters for a figure whose entire
claim is sub-pixel accuracy -- rounding the marks to whole display pixels
would hide exactly the precision being demonstrated.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..geometry import apply_h, code_quad_module
from ..schema import LabelRecord, read_jsonl

SHIFT = 4                      # 1/16 px fixed-point for sub-pixel drawing
SH = 1 << SHIFT

# BGR.  Chosen to stay legible on both light paper and dark screens.
ROLE_COLOR = {"TL": (80, 220, 80), "TR": (60, 170, 255), "BL": (235, 90, 235)}
QUAD_COLOR = (255, 200, 60)
INSET_COLOR = (255, 255, 255)


def _p(xy, scale: float, off=(0.0, 0.0)):
    """Point -> fixed-point tuple at display scale, pixel-centre convention."""
    x = ((xy[0] + 0.5) * scale - 0.5) - off[0]
    y = ((xy[1] + 0.5) * scale - 0.5) - off[1]
    return (int(round(x * SH)), int(round(y * SH)))


def _poly(img, pts, scale, color, thickness=1, off=(0.0, 0.0), closed=True):
    import cv2

    a = np.array([_p(p, scale, off) for p in pts], dtype=np.int32)
    cv2.polylines(img, [a], closed, color, thickness, cv2.LINE_AA, shift=SHIFT)


def draw_capstone(img, cap, scale: float, off=(0.0, 0.0), cross_px: float = 7.0,
                  thickness: int = 1, label: bool = True):
    import cv2

    col = ROLE_COLOR[cap.role]
    _poly(img, cap.corners, scale, col, thickness, off)

    c = cap.center
    r = cross_px
    cv2.line(img, _p((c[0] - r / scale, c[1]), scale, off),
             _p((c[0] + r / scale, c[1]), scale, off),
             col, thickness, cv2.LINE_AA, shift=SHIFT)
    cv2.line(img, _p((c[0], c[1] - r / scale), scale, off),
             _p((c[0], c[1] + r / scale), scale, off),
             col, thickness, cv2.LINE_AA, shift=SHIFT)
    cv2.circle(img, _p(c, scale, off), int(round(r * 0.55 * SH)), col,
               thickness, cv2.LINE_AA, shift=SHIFT)

    if label:
        px, py = _p(c, scale, off)
        cv2.putText(img, cap.role, (px // SH + int(r) + 3, py // SH - int(r) - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, cap.role, (px // SH + int(r) + 3, py // SH - int(r) - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)


def annotate(gray: np.ndarray, records: list[LabelRecord], scale: float = 1.0,
             thickness: int = 1) -> np.ndarray:
    """Draw every record's quad and capstones onto an upscaled copy."""
    import cv2

    g = np.asarray(gray)
    if g.ndim == 2:
        g = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    h, w = g.shape[:2]
    disp = cv2.resize(g, (int(round(w * scale)), int(round(h * scale))),
                      interpolation=cv2.INTER_NEAREST if scale >= 2
                      else cv2.INTER_LINEAR)

    for rec in records:
        quad = apply_h(np.asarray(rec.homography), code_quad_module(rec.version))
        _poly(disp, quad, scale, QUAD_COLOR, thickness)
        for cap in rec.capstones:
            draw_capstone(disp, cap, scale, thickness=thickness)
    return disp


def make_inset(gray: np.ndarray, cap, out_size: int = 290,
               half_modules: float = 5.0, module_px: float = 4.0,
               thickness: int = 1) -> np.ndarray:
    """A magnified crop around one capstone, with the sub-pixel mark redrawn.

    The crop always covers the same *physical* extent -- 5 modules either side
    of the centre -- and is then scaled to a fixed output size.  Fixing the
    zoom instead would make the inset's size depend on how far away the code
    was photographed, which is exactly the variable a figure should hold
    constant when comparing frames.
    """
    import cv2

    half = max(6.0, half_modules * module_px)
    cx, cy = cap.center
    x0 = int(np.floor(cx - half))
    y0 = int(np.floor(cy - half))
    x1 = int(np.ceil(cx + half))
    y1 = int(np.ceil(cy + half))

    g = np.asarray(gray)
    if g.ndim == 2:
        g = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    pad_l, pad_t = max(0, -x0), max(0, -y0)
    pad_r, pad_b = max(0, x1 - g.shape[1]), max(0, y1 - g.shape[0])
    if pad_l or pad_t or pad_r or pad_b:
        g = cv2.copyMakeBorder(g, pad_t, pad_b, pad_l, pad_r,
                               cv2.BORDER_CONSTANT, value=(255, 255, 255))
        x0 += pad_l; x1 += pad_l; y0 += pad_t; y1 += pad_t

    crop = g[y0:y1, x0:x1]
    if crop.size == 0:
        return np.zeros((8, 8, 3), np.uint8)
    # `out_size` is authoritative, with no minimum-zoom floor: the inset's job
    # is to show every capstone at one consistent, legible size so they can be
    # compared, and a floor would silently make close-up captures render
    # larger than distant ones -- reintroducing exactly the variable the fixed
    # physical crop extent was chosen to remove.
    zoom = out_size / float(max(crop.shape[0], crop.shape[1]))
    big = cv2.resize(crop, (int(round(crop.shape[1] * zoom)),
                            int(round(crop.shape[0] * zoom))),
                     interpolation=cv2.INTER_NEAREST)

    # Redraw the mark in the inset's own coordinates.
    class _Shift:
        role = cap.role
        center = [cap.center[0] - x0, cap.center[1] - y0]
        corners = [[p[0] - x0, p[1] - y0] for p in cap.corners]

    draw_capstone(big, _Shift, zoom, cross_px=max(9.0, out_size * 0.045),
                  thickness=thickness, label=False)
    cv2.rectangle(big, (0, 0), (big.shape[1] - 1, big.shape[0] - 1),
                  ROLE_COLOR[cap.role], 2)
    return big


def caption(width: int, lines: list[str], height: int = 0,
            bg=(28, 28, 30)) -> np.ndarray:
    import cv2

    line_h = 20
    top = 16
    h = height or (top + line_h * len(lines) + 6)
    # Keep the baseline inside the bar even when the caller fixes the height,
    # otherwise a short bar silently clips its own text.
    step = min(line_h, max(10, (h - 8) // max(1, len(lines))))
    base = min(top, h - 5)
    bar = np.full((h, width, 3), bg, np.uint8)
    for i, t in enumerate(lines):
        y = base + step * i
        if y >= h:
            break
        cv2.putText(bar, t, (12, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48 if i == 0 else 0.42,
                    (255, 255, 255) if i == 0 else (185, 190, 195),
                    1, cv2.LINE_AA)
    return bar


def panel(gray: np.ndarray, records: list[LabelRecord], title: str,
          notes: list[str], scale: float = 1.0, n_insets: int = 3,
          inset_size: int = 290, width: int | None = None) -> np.ndarray:
    """One figure panel: annotated frame, insets underneath, caption on top."""
    import cv2

    main = annotate(gray, records, scale)

    # Round-robin across symbols rather than draining the first one: on a
    # multi-code frame the interesting comparison is between codes, not
    # between the three capstones of whichever code happened to be listed
    # first.
    insets = []
    for k in range(3):
        for rec in records:
            if k < len(rec.capstones):
                insets.append((rec, rec.capstones[k]))
    insets = insets[:n_insets]

    strip = None
    if insets:
        w_avail = (width or 940) - 10 * (len(insets) - 1)
        size = min(inset_size, max(120, w_avail // max(1, len(insets))))
        tiles = []
        for rec, cap in insets:
            t = make_inset(gray, cap, size, 5.0, rec.module_px)
            lab = caption(t.shape[1],
                          [f"{cap.role}  ({cap.center[0]:.2f}, {cap.center[1]:.2f})"
                           f"  res {cap.refine_residual:.3f}px"], height=26)
            tiles.append(np.vstack([t, lab]))
        hmax = max(t.shape[0] for t in tiles)
        tiles = [np.vstack([t, np.full((hmax - t.shape[0], t.shape[1], 3), 28, np.uint8)])
                 for t in tiles]
        gap = np.full((hmax, 10, 3), 28, np.uint8)
        row = tiles[0]
        for t in tiles[1:]:
            row = np.hstack([row, gap, t])
        strip = row

    w = width or max(main.shape[1], strip.shape[1] if strip is not None else 0)

    def pad_to(img, target_w):
        if img.shape[1] >= target_w:
            return img[:, :target_w]
        left = (target_w - img.shape[1]) // 2
        right = target_w - img.shape[1] - left
        return cv2.copyMakeBorder(img, 0, 0, left, right, cv2.BORDER_CONSTANT,
                                  value=(28, 28, 30))

    parts = [caption(w, [title] + notes), pad_to(main, w)]
    if strip is not None:
        parts.append(np.full((10, w, 3), 28, np.uint8))
        parts.append(pad_to(strip, w))
    parts.append(np.full((14, w, 3), 28, np.uint8))
    return np.vstack(parts)


def record_notes(rec: LabelRecord) -> list[str]:
    c = rec.capstones
    return [
        f"v{rec.version} ({rec.grid_size}x{rec.grid_size} modules)  "
        f"ECC {rec.ecc_level}  module {rec.module_px:.2f} px  "
        f"backend {rec.labeler}",
        "centres  " + "  ".join(
            f"{x.role}=({x.center[0]:.2f},{x.center[1]:.2f})" for x in c),
        "refine residual  " + "  ".join(
            f"{x.role}={x.refine_residual:.3f}px" for x in c),
    ]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="pdp-demo", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels", nargs="+", type=Path, help="JSONL label files")
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--images", nargs="*", default=[],
                    help="only these `image` values, in this order")
    ap.add_argument("--scale", type=float, default=0.0,
                    help="display upscale; 0 = auto-fit to --width")
    ap.add_argument("--width", type=int, default=940)
    ap.add_argument("--insets", type=int, default=3)
    ap.add_argument("--inset-size", type=int, default=290)
    return ap


def main(argv: list[str] | None = None) -> int:
    import cv2

    args = build_parser().parse_args(argv)
    by_image: dict[str, list[LabelRecord]] = {}
    for lp in args.labels:
        for rec in read_jsonl(lp):
            by_image.setdefault(rec.image, []).append(rec)

    order = args.images or sorted(by_image)
    panels = []
    for name in order:
        recs = by_image.get(name)
        if not recs:
            print(f"no labels for {name}")
            continue
        img = cv2.imread(str(args.root / name), cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"cannot read {name}")
            continue
        scale = args.scale or max(1.0, min(4.0, (args.width - 20) / img.shape[1]))
        title = f"{name}   {img.shape[1]}x{img.shape[0]}   " \
                f"{len(recs)} symbol(s), {3 * len(recs)} PDPs"
        panels.append(panel(img, recs, title, record_notes(recs[0]),
                            scale, args.insets, args.inset_size, args.width))

    if not panels:
        print("nothing to draw")
        return 2
    fig = np.vstack(panels)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), fig)
    print(f"wrote {args.out}  ({fig.shape[1]}x{fig.shape[0]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
