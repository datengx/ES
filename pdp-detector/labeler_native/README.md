# Native quirc labeler (optional)

The Python labeler in `pdp/labeler/` runs on **zxing-cpp** and **OpenCV**,
both pip-installable, and is what the pipeline uses by default. This directory
is for the third backend: a patched **quirc** that exposes its internal
capstone data.

The Python pipeline already discovers it automatically — if a binary named
`qr_label_quirc` is on `PATH`, or `$PDP_QUIRC_BIN` points at one, the `quirc`
backend activates. Nothing else needs to change.

## Why bother, given two backends already work

quirc's `struct quirc_capstone` carries `center` and `corners[4]` **per finder
pattern**, plus the perspective transform, computed as part of decoding. That
data exists internally and simply is not exposed through the public API.
Reading it out is strictly better than what the current backends allow:
zxing-cpp and OpenCV report only the symbol quad, from which the pipeline has
to re-derive capstone positions before refining them.

In practice the refinement converges to the same answer from either starting
point — `test_refinement_converges_from_a_bad_homography` pins that a 4 px
error in the initial homography changes the final centre by under 0.01 px — so
this is an optimisation and a cross-check, not a correctness requirement.

## Vendoring

quirc is not vendored here (roughly 2k lines of C, BSD-licensed). Fetch it and
build the shim:

```bash
git clone https://github.com/dlbeer/quirc.git vendor/quirc
```

## What to expose

In `quirc.h`, `quirc_capstone` and `quirc_grid` are declared in the private
header section. The smallest useful patch adds an accessor rather than moving
structures into the public API:

```c
/* quirc.h */
struct quirc_capstone_info {
    double center[2];
    double corners[4][2];
};

/* Fills `out` with up to `max` capstones belonging to decoded grid `index`.
 * Returns the number written, or -1 if `index` is out of range. */
int quirc_get_capstones(const struct quirc *q, int index,
                        struct quirc_capstone_info *out, int max);
```

Implement it in `quirc.c` against `q->capstones[q->grids[index].caps[i]]`,
copying `center` and `corners`. The grid's `caps[3]` array already holds the
capstone indices in quirc's own order — **do not trust that order for
roles**; the pipeline re-derives TL/TR/BL from image evidence in
`geometry.canonicalize_quad` regardless of what any backend reports.

## Shim contract

The binary reads a binary PGM (`P5`) on stdin when given `-` as its argument,
and writes **one JSON object per decoded symbol** to stdout:

```json
{"quad": [[x,y],[x,y],[x,y],[x,y]], "payload_hex": "48454c4c4f", "version": 3, "ecc": "M"}
```

- `quad` — the four symbol corners in image pixels, any consistent winding.
- `payload_hex` — the decoded payload bytes, hex encoded.
- `version` — 1..40.
- `ecc` — one of `L`, `M`, `Q`, `H`.

Non-JSON lines on stdout are ignored, so logging to stdout is harmless.
Anything that fails to parse is skipped rather than crashing the run
(`backends.QuircBackend.detect`).

**Emit a record only when Reed-Solomon decoding succeeded.** Decode success is
the self-verifying label check the whole approach rests on; a detected but
undecoded symbol must not produce a line.

## Using it

```bash
export PDP_QUIRC_BIN=/path/to/qr_label_quirc
python -m pdp.labeler.cli data/raw/session_04 -o data/labels/s04.jsonl \
    --backends quirc,zxingcpp,opencv
```

For the high-purity subset, require two independent backends to agree on every
capstone within half a pixel:

```bash
python -m pdp.labeler.cli data/raw/session_04 -o data/labels/s04_pure.jsonl \
    --backends quirc,zxingcpp --require-agreement --agreement-px 0.5
```
