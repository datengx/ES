# PDP Corner Detector

A neural detector for QR **Position Detection Patterns** (finder patterns /
"capstones") at 120x120 px input, sized for a Cortex-A53 @ 1.6 GHz
and intended as a fallback stage behind an existing classical rule-based
detector.

**Core idea:** an open-source QR decoder is the *labeling engine*, not the
competition. A clean Reed-Solomon decode is a self-verifying label check — if
RS decodes, the sampling grid geometry was correct, therefore the capstone
centres that produced it were correct. That yields exact, zero-human-cost
labels on the easy 95% of frames. The model is then trained to reproduce those
labels under degradations that break the classical detector.

> **Picking this up fresh?** Start with [docs/HANDOFF.md](docs/HANDOFF.md) —
> current state, what is and is not verified, and the next steps in order.
> `CLAUDE.md` carries the same context for an agent session.
>
> **The deployment target is a SINGLE Cortex-A53 core.** The plan's ~25 MMAC
> budget assumes four; on one core, 5 ms buys 6.4–9.6 MMAC. See the preset
> table below and [docs/model_budget.md](docs/model_budget.md).

## Status

Every phase of the plan is implemented and runs. What has been **verified in
this repository**, with the check that establishes it:

| Property | Measured | Where |
|---|---|---|
| Labeler centre accuracy vs known ground truth | **0.044 px** worst case over 20 scale/ECC configs | `tests/test_labeler.py` |
| Refinement converges from a bad homography | 4 px initial error → **<0.01 px** change in the answer | `test_refinement_converges_from_a_bad_homography` |
| Clipped capstones rejected, not silently biased | residual → `inf`, frame dropped | `test_clipped_capstone_is_rejected_not_silently_biased` |
| Augmentation label transport vs independent decode | **0.083 px** max disagreement | `test_rewarp_transports_labels_analytically` |
| Target encode → NMS decode round trip | **1e-7 px** (float32 exact) | `test_encode_decode_roundtrip_is_exact` |
| BatchNorm folding | **1.1e-5** max output change | `test_bn_folding_preserves_output` |
| C runtime vs PyTorch, 3 presets | **3.1e-06** max absolute | `test_c_runtime_matches_pytorch` |
| Split leakage detection | union-find over code/session components | `tests/test_data.py` |
| End-to-end decode from predicted centres | **97.5%** with exact centres at 120x120 | `tests/test_decode_rate.py` |
| Coordinate convention vs `cv2.resize` | agrees to **<0.12 px**; naive scaling off by >0.25 px | `test_scale_matrix_matches_cv2_resize` |
| End-to-end training convergence | cell recall 0.005 → 0.95 | see [Training](#5-training) |

119 tests, all passing. The C runtime builds warning-clean under
`-Wall -Wextra -Wpedantic`.

**Not verified here, because it needs data or hardware this repo does not
have:** anything about real captures, real failure modes, or actual A53 timing.
The augmentation magnitudes in `datagen/degrade.py` are placeholders — see
[Read this first](#read-this-first).

## Two findings about the specified architecture

Worth knowing before you train. Full analysis in
[docs/model_budget.md](docs/model_budget.md); reproduce with
`python -m pdp.model.macs`.

**1. The architecture costs 43.7 MMAC, not ~25 MMAC** — 1.75x the stated
budget (87.4 MFLOP against ~50). The parameter count, 48.5k, is close enough
to the stated ~60k that it does not signal the gap.

**2. Its receptive field is 60 px, not ~120 px.** For a stack of 3x3 convs,
`RF = 1 + 2*sum(dilations)` cells; dilations `(1,1,2,3)` give 15 cells = 60 px
at input scale. The plan calls the ~120 px field load-bearing — the network
must see the quiet zone and code body to *reject* a false finder pattern —
and identifies an undersized field as the primary way this model ends up no
better than the detector it backs up.

**Dilation is free**, so #2 costs nothing to fix:

| preset | MMAC | params | RF px | host 1-thread | est. 1-core A53 | fits 5 ms? |
|---|---|---|---|---|---|---|
| `spec` (default) | 43.68 | 48,531 | 60 | 9.5 ms | 27.3 ms | ✗ |
| `rf120` | 43.68 | 48,531 | 124 | 13.0 ms | 27.3 ms | ✗ |
| `tiny` | 22.38 | 24,867 | 124 | 6.4 ms | 14.0 ms | ✗ |
| **`a53`** | **6.39** | 7,107 | 124 | **1.8 ms** | **4.0 ms** | ✓ |
| **`a53s8`** | **7.93** | 35,235 | 120 | **2.7 ms** | **5.0 ms** | ~ |

**On a single A53 core the plan's ~25 MMAC budget is unreachable** — that
figure assumes four cores. One core at 1.6 GHz gives 6.4–9.6 MMAC in 5 ms, so
`a53` and `a53s8` exist for that case; they trade narrow-but-full-resolution
against wide-but-stride-8. Train both. Dilation is free in FLOPs but **not** in
wall clock (`spec` and `rf120` have identical MACs, rf120 measures 22% slower).

Host reference timings (Xeon 2.8 GHz), useful only for comparing presets — not
A53 numbers. The NEON path is cross-compiled and validated separately
(`make -C runtime aarch64`, run under qemu: max diff vs PyTorch 5.96e-06).

Dilation is free in FLOPs but **not** in wall clock: `spec` and `rf120` have
identical MACs, yet rf120 measures 22% slower because a dilation-8 kernel
reads rows 8 apart and loses the cache reuse adjacent output rows normally
get. `spec` remains the default so nothing changes underneath you, but
**`tiny` is the recommendation** — same 124 px field, half the MACs, half the
measured time. See [docs/model_budget.md](docs/model_budget.md) for the A53
projection.

## Read this first

Steps 1-3 of the execution order determine whether this works; everything
after is mechanical.

1. Phase 1 labeler + QC overlays — **review ~200 overlays before trusting it**
2. Hard-mine 500 real failures, hand-label, **and write down the failure
   taxonomy** ([docs/failure_taxonomy.md](docs/failure_taxonomy.md) is the
   template)
3. Design augmentation **from that taxonomy**

The degradation magnitudes shipped in `datagen/degrade.py` are a plausible
span, not a measurement. Designing augmentation from intuition instead of from
observed failures is the most likely way to get a model that validates well
and does nothing in the field.

## Install

```bash
pip install -r requirements.txt
make -C runtime            # reference C runtime
make test                  # 119 tests
```

Python 3.11+. `torch` is only needed for training/export; the labeler and
data generation run without it.

## Pipeline

### 1. Label

```bash
python -m pdp.labeler.cli data/raw/session_04 \
    -o data/labels/session_04.jsonl \
    --rejects data/labels/session_04.rejects.jsonl \
    --session session_04 --code-id code_A17 \
    --downscale 120x120
```

Gates on decode success only. Refines every capstone to sub-pixel by
fixed-point iteration on the dark ring's intensity-weighted centroid, records
the residual, and drops anything above threshold. Prints a rejection
histogram — the `no_decode` bucket **is** your hard-mining pool.

Label at native resolution and let `--downscale` transport labels to 120x120
analytically. The decoder needs modules resolved and cannot label at 120x120;
if that is your production capture size, run a separate higher-resolution
collection pass through the same optics purely for labeling.

### 2. Audit — not optional

```bash
python -m pdp.labeler.overlay data/labels/session_04.jsonl \
    --root data/raw -o qc/session_04 --limit 200 --worst-first
```

A systematically shifted or role-swapped label set trains a model that is
confidently wrong, and no downstream metric will tell you why.

### 3. Split

```bash
python -c "
from pdp.schema import load_records
from pdp.data.manifest import build_manifest, summarize
r = load_records(['data/labels/all.jsonl'])
m = build_manifest(r); print(summarize(r, m)); m.save('data/splits/manifest.json', r)"
```

Splits whole connected components of the code/session bipartite graph, not
frames and not codes. Raises rather than returning a leaky split. Why that is
the right unit: [docs/splitting.md](docs/splitting.md).

### 4. Synthesise (optional — training generates on the fly)

```bash
python -m pdp.datagen.synth_cli -n 50000 -o data/raw/synth \
    --labels data/labels/synth.jsonl --severity 0.7
```

### 5. Train

```bash
python -m pdp.train.cli --preset rf120 \
    --labels data/labels/*.jsonl --root data/raw \
    --hard-labels data/labels/hard.jsonl --hard-oversample 10 \
    --synthetic 60000 --negatives 5000 \
    --epochs 150 --batch-size 256 --workers 8 \
    --out runs/exp1
```

AdamW, lr 3e-3 cosine → 1e-5, curriculum: ~20 epochs near-clean then a linear
severity ramp. Heatmap AP and offset L1 are logged separately because they
fail independently.

A 60-epoch synthetic-only run on this machine (4 CPU cores, no GPU, 3000
samples/epoch) reached:

```
epoch=0    loss_hm=234.8   val_cell_recall=0.005   val_recall@2px=0.001
epoch=10   loss_hm=0.195   val_cell_recall=0.945   val_recall@2px=0.852
```

That establishes the stack trains and converges. It is **not** a performance
claim: the corpus is synthetic-only, tiny, and validated against the same
generator that produced it.

### 6. Evaluate — two scoreboards, kept apart

```bash
python -m pdp.eval.cli --ckpt runs/exp1/best.pt --preset rf120 \
    --labels data/labels/test.jsonl \
    --hard-labels data/labels/hard_test.jsonl \
    --root data/raw --negatives 5000 --json-out runs/exp1/eval.json
```

| Metric | Set | Bar |
|---|---|---|
| Recall @ 2 px | real-hard | vs classical's 0% |
| Centre RMSE | real-easy | ≤ classical's error |
| False positives / frame | negatives | < 0.01 |
| End-to-end decode rate | full pipeline | the only number that ultimately matters |

`--decode-rate` measures the last one directly: the three predicted centres
determine an affine map from module space, so the image is rectified through
its inverse and handed to a real decoder. If it decodes, the centres were good
enough to sample the grid — which is the actual question the other three
metrics only approximate.

`--sensitivity` perturbs *known-good* centres by a controlled amount and
reports where decoding falls over. On synthetic 120x120 frames with 2.5-4.5 px
modules and up to 25 degrees of tilt:

| centre error | decode rate |
|---|---|
| 0.0 px | 0.975 |
| 1.0 px | 0.975 |
| 2.0 px | 0.950 |
| 3.0 px | 0.875 |
| 5.0 px | 0.525 |

That is where the 2 px recall bar comes from, and it is a property of your
optics and code sizes rather than a constant — re-run it on real captures
before trusting the number. The metric is conservative at high tilt: three
points give an affine, not a homography, so residual perspective is charged
against the detector.

The negatives corpus is generated procedurally (`datagen/negatives.py`):
DataMatrix finders, checkerboards, concentric squares and rings, grilles,
dense text, 1-D barcodes, grid frames, logo blobs — everything chosen because
it produces the structure a finder-pattern detector fires on. Reported with a
per-class breakdown and a threshold sweep against the FP budget.

Evaluate on held-out **real** failures. Synthetic-augmented validation
flatters the model badly, because the augmenter and the model were tuned
against the same idea of what a hard frame looks like.

Gate releases on both halves:

```python
from pdp.eval.metrics import regression_check
ok, msg = regression_check(baseline, candidate, "recall@2px")
```

This fails a candidate whose recall improved but whose RMSE regressed — the
exact trade that finds codes classical misses while losing decodes elsewhere.

### 7. Export and deploy

```bash
python -m pdp.export.cli --ckpt runs/exp1/best.pt --preset rf120 \
    --out export/exp1 --onnx --verify 1000
```

Folds BatchNorm (verified), writes the flat C blob and ONNX, then runs 1000
frames through both PyTorch and the C runtime and fails the export if they
disagree beyond 2e-4. Cross-compile and benchmark under *sustained* load —
DVFS will back off 1.6 GHz. Details, including why direct convolution beats
im2col here and why int8 buys ~2x rather than 4x on ARMv8.0:
[docs/deployment.md](docs/deployment.md).

## Layout

```
pdp/
  geometry.py            module<->pixel, DLT homography, orientation recovery
  schema.py              JSONL label schema + validation
  labeler/               decode gate, sub-pixel refinement, CLIs
    backends.py            zxing-cpp / OpenCV / optional native quirc
    refine.py              fixed-point ring-centroid refinement
    pipeline.py            decode -> canonicalise -> refine -> record
    cli.py, overlay.py     qr_label, qc_overlay
  datagen/               renderer, degradations, augmentation, negatives
  data/                  target encoding, dataset, split manifests
  model/                 PDPNet, focal+L1 loss, decode, cost analysis
  train/                 curriculum, loop, CLI
  eval/                  metrics, CLI
  export/                BN folding, blob, ONNX, int8 analysis
runtime/                 reference C + NEON, parity harness
labeler_native/          how to patch quirc as a third backend
tests/                   119 tests
docs/
```

## Design decisions and why they are not obvious

**Pixel-centre coordinate convention throughout.** Integer coordinates land on
pixel centres, matching OpenCV's warp convention and PyTorch
`align_corners=True`. Getting this wrong costs a uniform 0.5 px in each axis —
a third of the entire precision budget — and it is invisible unless you test
against constructed ground truth.

Rescaling under that convention is `x -> (x + 0.5) * s - 0.5`, **not** `x * s`;
the two differ by `0.5 * (s - 1)`, which for a 4.4x downscale is 0.39 px — more
than the whole label-noise budget the refinement stage exists to protect.
`pdp/data/io.py` holds the one implementation, pinned directly against
`cv2.resize` with a sub-pixel step edge.

**A record's geometry lives in its own `src_w x src_h` space, and nothing
else.** Any consumer loading the image at a different size must transform one
to match the other. This is the kind of mistake that never raises: a record
written with `--downscale 120x120` already holds 120 px coordinates even when
the file on disk is 1280x960, so rescaling by the *file's* dimensions shrinks
correct labels by a further 9x and every metric downstream still computes, on
nonsense.

**Refinement is a fixed-point iteration, not a single centroid pass.** The
annulus mask is positioned by the homography, so a homography 2 px off yields
a mask 2 px off and a centroid that recovers only about half the error.
Re-centring the mask on the running estimate converges regardless of how rough
the decoder's quad was.

**The annulus has soft edges.** A hard in/out test discretises the ring onto
the pixel grid asymmetrically once the code is rotated, leaving a steady
~0.2 px bias on unlucky capstones.

**Clipping is detected, not clamped.** The sampler edge-clamps, which
*fabricates* a plausible ring where a capstone runs off the frame. The
refinement tracks how much of the ring's mass came from fabricated data and
rejects the capstone above 1%.

**Otsu returns the inter-class midpoint.** A capstone patch is strongly
bimodal, so every bin edge between the clusters is equally optimal and the
argmax lands at the top of the dark cluster — which collapses the darkness
weights to near zero.

**Roles come from image evidence, not detection order.** All four cyclic
rotations of the symbol quad are scored by how strongly the three PDP sites
look like finder patterns *and* how strongly the fourth corner does not. The
bottom-right corner's missing PDP is what makes orientation recoverable.

**The Gaussian splat is centred on the integer cell, not the continuous
position.** Penalty-reduced focal loss identifies positives by an exact target
of 1.0; a splat centred at the true sub-cell position peaks below 1 at every
integer cell, leaving the heatmap with no positives at all. Sub-cell position
is the offset head's job.

**Offsets are supervised at `round(c)`, not `floor(c)`.** The splat's maximum
over integer cells is at `round(c)`, which is the cell the decoder's argmax
selects; training at `floor(c)` puts the regression target on a cell the
decoder often does not pick.

**Degradation runs after downscaling, in physical order.** Blur radii and
noise sigmas are in *target-resolution* pixels; degrading at source resolution
then downsampling silently divides every radius by the scale factor, so the
model never sees the regime where the 1:1:3:1:1 signature smears out —
precisely the regime the classical detector fails in. Within the chain:
object defects, then optics, then sensor response, then photon/read noise and
ADC quantisation last. Noise before blur would let the blur average it away.

**Defocus is a disc PSF, not a Gaussian.** A defocused circular aperture
produces a flat disc whose frequency response has real zero crossings and
contrast *inversions*. A Gaussian has neither.

**Matching is greedy-by-distance, not per-GT argmin.** Argmin lets one
prediction be claimed by two ground-truth points, inflating recall on exactly
the clustered cases where precision matters most.

## License

Same as the containing repository.
