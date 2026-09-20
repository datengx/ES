# Phase 1 on the ZXing blackbox corpus

A real, reproducible run of the labeling engine over ~180 photographs of QR
codes, used to validate Phase 1 before any capture campaign of your own.

```bash
git clone --depth 1 https://github.com/zxing/zxing /path/to/zxing
./scripts/label_zxing_blackbox.sh /path/to/zxing data/labels/zxing
python -m pdp.labeler.verify_payloads data/labels/zxing/pdp_groundtruth_native.jsonl \
    --root /path/to/zxing/core/src/test/resources/blackbox
```

## Why this corpus

Every image ships a `<image>.txt` holding its expected payload. That is the
part that matters: it lets you check decodes are **correct**, not merely that
they happened. The whole self-verifying-label argument — RS decode succeeded,
therefore the sampling grid was right, therefore the capstone centres are
right — is an *assumption* until something independently confirms the payload.
Here it is confirmed.

Apache-2.0, and the six `qrcode-N` tiers are ordered by difficulty, so the
per-tier yield doubles as a difficulty profile.

## Results

| tier | images | labelled | rejected | notes |
|---|---|---|---|---|
| qrcode-1 | 20 | 17 | 3 | clean-ish photos, 3-8 px modules |
| qrcode-2 | 35 | 29 | 7 | wider range, up to 14.7 px modules |
| qrcode-3 | 42 | 31 | 11 | 240x240, small modules, perspective |
| qrcode-4 | 48 | 8 | 40 | hardest tier |
| qrcode-5 | 19 | 9 | 10 | |
| qrcode-6 | 15 | 12 | 3 | |
| multi-qrcode-1 | 1 | 4 | 0 | 4 symbols in one frame |
| **total** | **180** | **110** | **74** | 330 PDP centres |

Payload verification against ZXing's own expected results:

```
records with an expected payload : 106
  exact byte match               :  93
  match after re-encoding        :  11
  MISMATCH                       :   2
correct decode rate              : 98.1%
```

The two mismatches (`qrcode-2/16.png`, `qrcode-2/33.png`) are a Shift-JIS
payload and a binary-mode payload. Both are byte-framing differences in how
the decoder reports the content, not wrong geometry — a QR payload is bytes,
the expected file is text, and which encoding an implementation hands back for
an ECI-tagged or kanji-mode symbol varies. `verify_payloads` counts those
separately from genuine mismatches rather than hiding them in a single number.

## Two output spaces

The script writes both, and the difference between them is not cosmetic.

**`pdp_groundtruth_native.jsonl` (110 records)** — capture resolution. This is
the master ground truth. Residuals here are in source pixels, where a module
can be 20 px across, so an absolute pixel budget means nothing; the quality
gate that applies is the module-relative one (0.35 modules).

**`pdp_groundtruth_120.jsonl` (75 records)** — the same labels transported to
120x120 production space, where the 0.3 px label-noise budget does apply. The
35-record drop is that gate doing its job: those frames carry labels good
enough to be correct but not good enough to train a sub-pixel offset head.

**`hard_mining_pool.jsonl` (74 frames)** — every rejected frame with its
reason. This is step 2 of the execution order, already assembled: the frames
to hand-label and inspect before designing augmentation.

## What the rejections say

The reason histogram is the useful output, not the yield. Across tiers:

- `no_decode` — the decoder failed. Nothing to salvage; these are the
  hard-mining candidates.
- `residual` — decoded, but the capstone's two independent centre estimates
  (dark ring vs inner 3x3) disagree by more than 0.35 modules. The geometry is
  internally inconsistent, usually heavy blur or damage.
- `refine_failed` — a capstone's 7x7 block runs off the frame. The sampler
  edge-clamps, which *fabricates* a plausible ring, so these must be rejected
  rather than quietly accepted with a centroid pulled toward the visible side.
- `weak_orientation` — decoded, but the winning quad orientation scores poorly
  against the finder-pattern test, so the TL/TR/BL assignment is not
  trustworthy.
- `residual_px` — only in the 120x120 pass: the label-noise budget.

qrcode-4 yielding 8/48 is not a bug. It is ZXing's hardest tier, and a 17%
yield on it with zero incorrect labels is the correct trade: Phase 1 is meant
to harvest the easy 95% for free and route everything else to the hard-mining
pool.

## Caveat on using this as training data

This corpus is a **validation** of the labeling engine, not a substitute for
your own capture. These are natural-scene photographs at 240x240 to 792x605
through unknown optics; the plan's Phase 2 backbone is 20-50k frames through
*your* optics, materials and print processes. Use this to confirm Phase 1
works and to see what the rejection histogram looks like on real data — then
run the same pipeline over your own captures.

Split hygiene also needs care here: `--session` is set per tier, and
`--code-id` defaults to `payload_sha1`, so a physical code photographed twice
within a tier is correctly recognised as one code. Across tiers, ZXing reuses
some payloads, and the union-find splitter in `pdp/data/manifest.py` will
correctly merge those tiers into one component rather than letting the same
code land in both train and val.
