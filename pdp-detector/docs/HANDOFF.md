# Handoff

State of the project, what is trustworthy, and what to do next. Written for
picking this up in a fresh session on a desktop machine.

## What this delivers, and where it stops

**Scope: detect capstone CENTRES and CORNERS accurately. Nothing downstream.**

The consumer is an existing decoder that does its own code-region detection
and grid sampling from these points. Homography fitting, rectification and
decoding are *not* this project's job -- `pdp/eval/decode_rate.py` exists only
as a sanity metric and should not drive design decisions.

That makes the scoreboard short:

| output | metric | status |
|---|---|---|
| capstone centre | recall @ 2 px, centre error px | **working** (see below) |
| capstone corners | corner error px | **working, via refinement** -- p50 0.12 px, see below |
| how many capstones | variable-count decode at a score threshold | working |
| false positives | detections/frame on negatives | working |

## Get it running

```bash
git clone <your remote> && cd <repo>
git checkout claude/pdp-corner-detector-6fwlyj
cd pdp-detector

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # numpy, torch, opencv, segno, zxing-cpp, pytest
make test                                # 119 tests, builds the C runtime
```

Expect `make test` to take ~2 minutes. Everything should pass. If the aarch64
tests skip, that is fine — they need `gcc-aarch64-linux-gnu` and
`qemu-user-static`, which are optional:

```bash
sudo apt-get install gcc-aarch64-linux-gnu qemu-user-static
make -C runtime aarch64
```

Nothing in the repo needs a GPU. Training runs on CPU; a 60-epoch synthetic
run took ~50 min on 4 CPU cores. A desktop GPU will cut that to minutes, which
is the main reason to move.

## The one thing that changed the design

**The target is a single Cortex-A53 core, not four.** The plan's ~25 MMAC
budget assumes four cores. On one core at 1.6 GHz, 5 ms buys **6.4-9.6 MMAC**.

| preset | MMAC | est. 1-core | RF px | params | verdict |
|---|---|---|---|---|---|
| `spec` (plan's literal architecture) | 43.68 | 27.3 ms | 60 | 48.5k | 5.5x over |
| `rf120` | 43.68 | 27.3 ms | 124 | 48.5k | 5.5x over |
| `tiny` | 22.38 | 14.0 ms | 124 | 24.9k | 2.8x over |
| `a53` | 6.39 | 4.0 ms | 124 | 7.1k | fits |
| `a53s8` | 7.93 | 5.0 ms | 120 | 35.2k | marginal |

`a53` stays at stride 4 but is very narrow (7.1k params) — the risk is
capacity. `a53s8` keeps `tiny`'s channel width and buys the MACs with an 8x
downscale — the risk is that its 15x15 heatmap puts two capstones of a small
code in neighbouring cells. **Train both; the comparison is the experiment.**

If neither is good enough, in order of cost: raise the latency bound (the
cascade means this only runs on frames classical already failed, so `tiny` at
14 ms still averages 0.7 ms/frame at a 95% classical hit rate), then int8
(~2x on ARMv8.0, no `SDOT`), then kernel optimisation, then shrinking the
input. `docs/model_budget.md` has the full argument.

## Open problems, in priority order

**1. Corners come from a refinement stage, not the network head.** The
learned corner head failed twice and has been superseded -- keep reading only
if you are tempted to retry it.

`pdp/corner_refine.py` takes a detected centre and recovers the four corners
from local image evidence:

1. **Scale from the inner 3x3 block's area.** Area is invariant to rotation
   and near-invariant to mild perspective, so `module ~ sqrt(area)/3` needs no
   prior on orientation. Median error 6% of a module. This is precisely what
   the 1x1 head could not do -- scale is a spatial property and a per-cell
   linear readout has no neighbourhood to measure it from.
2. **Ray-cast the ring's outer edge** in 64 directions, sub-pixel by
   interpolating the threshold crossing.
3. **Fit four sides and intersect them** -- independent lines, so perspective
   survives, unlike a rotated-rect fit.

Measured end to end, seeded by the *network's* centre (not ground truth):

| severity | fit rate | centre p50 | corner p50 | corner p90 |
|---|---|---|---|---|
| 0.0 | 0.79 | 0.66 px | **0.122 px** | 1.94 px |
| 0.3 | 0.82 | 0.68 px | 0.151 px | 2.31 px |
| 0.6 | 0.68 | 0.62 px | 0.199 px | 1.36 px |
| 0.9 | 0.52 | 0.58 px | 0.252 px | 1.42 px |

Against 12.7 px for the learned head, which never beat the trivial
"put every corner on the centre" baseline.

Two things that mattered and are easy to undo by accident:

* **The quad is fitted from two seeds and the lower-residual one kept.** A
  rotated-rect fit to the boundary points is sharper when the ring is fully
  sampled but badly wrong when it is partial (p90 10.4 px); the inner block's
  orientation is steadier but coarser (p50 0.30 px). Running both gives
  p50 0.12 and p90 1.94.
* **The residual gate returns `None`, not the bad fit.** An earlier version
  handed the corners back anyway with a warning in `reason`, which is not a
  gate. Good fits sit at 0.026 modules of residual, fits in error by more than
  2 px at 0.117; gating at 0.08 is what takes p90 from 10.5 px to ~2 px.

Remaining weakness: **fit rate falls to 0.52 at severity 0.9.** Those are
reported as failures rather than returned wrong, so a caller can fall back,
but recovering them is the obvious next improvement.

*Why the learned head failed, so it is not retried blind:* predicted corner
radius tracked the truth at correlation 0.247 and sat at ~half its true value.
Three hypotheses were eliminated -- ordering (best-of-8 dihedral orderings
improved 12.65 to only 8.97 px), loss weight (0.15 -> 1.0 plus normalised
targets moved the radius 4.98 -> 6.20 px and no further), and undertraining
(`loss_cor` flat from epoch 6 to 24). If you do retry it, a 3x3 head rather
than 1x1 is the one untried idea.

**2. A capstone centre exactly on the frame boundary.** Recall 0.30 after
training with capstones explicitly placed at the boundary, up from 0.17. Every
other edge distance is fine (0.84-0.93 at 0.5 to 3.5 modules). Likely
structural: a centre at x=0 has half its Gaussian splat outside the grid, so
the honest fix is a small border pad on the feature map, not more data.

## What is actually verified

Everything below was measured in this repo and is pinned by a test.

| Claim | Number |
|---|---|
| Labeler centre accuracy vs constructed ground truth | 0.044 px worst case |
| Labeler systematic bias, exact GT, fractional module sizes | < 0.05 px |
| Refinement converges from a 4 px-wrong homography | < 0.01 px change |
| Augmentation label transport vs independent decode | 0.083 px |
| Target encode -> NMS decode round trip (all presets) | < 1e-3 px |
| BatchNorm folding | 1.1e-5 max output change |
| C runtime vs PyTorch, 5 presets | < 1e-5 |
| aarch64 NEON vs PyTorch (under qemu) | 3.3e-06 to 8.5e-06 |
| Thread pool, 360 launches x {2,4,8} threads | 0 deadlocks |
| Real dataset: correct decode rate (ZXing blackbox, 106 records) | 98.1% |
| End-to-end decode from exact centres, 120x120 | 97.5% |

Training converges: a 60-epoch synthetic-only run reached best val RMSE
**0.642 px** at epoch 38 (recall@2px 0.927, cell recall 0.945). Recall falls to
0.80 by epoch 59 as the curriculum ramps severity to 0.98 — that is harder
data, not divergence.

## What is NOT verified

Be blunt with yourself about this list.

- **Nothing has run on a Cortex-A53.** Every A53 figure is arithmetic from
  2 MAC/cycle at 1.6 GHz. qemu validates NEON *correctness*, not speed.
- **No real training corpus exists.** The 60-epoch run was synthetic-only and
  validated against the same generator that produced it. That measures that
  the stack works, nothing about field performance.
- **`datagen/degrade.py` magnitudes are invented.** They span a plausible
  range. `docs/failure_taxonomy.md` is an empty template, and filling it from
  real failures is what should drive those numbers.
- **The sensor noise model is unparameterised.** `poisson_gaussian_noise`
  takes `full_well` and `read_noise_e`; the defaults are made up. Measure your
  gain curve.
- **Non-planar substrates, rolling shutter and field-dependent PSF are not
  modelled at all.** Everything assumes the code lies on a plane.
- **The ZXing corpus is a labeler validation, not a training set.** Natural
  scenes, unknown optics, 240x240 to 792x605.

## Next steps, in order

The plan's own execution order still holds, and steps 1-3 are the ones that
decide whether this works.

1. **Capture a real corpus.** 20-50k frames through your actual optics,
   materials, print processes, distances and tilts. Record `session` and
   `code_id` at capture time — `docs/splitting.md` explains why the split
   depends on it and why a corpus can be unsplittable.

   Label at capture resolution, not 120x120: the decoder needs modules
   resolved. If 120x120 is your production capture size, shoot a separate
   higher-resolution pass through the same optics purely for labeling.

   ```bash
   python -m pdp.labeler.cli data/raw/session_04 -o data/labels/s04.jsonl \
       --root data/raw --session session_04 --code-id code_A17 \
       --rejects data/labels/s04.rejects.jsonl
   ```

2. **Audit 200 overlays.** Not optional. A systematically shifted or
   role-swapped label set trains a model that is confidently wrong and no
   downstream metric will tell you why.

   ```bash
   python -m pdp.labeler.overlay data/labels/s04.jsonl --root data/raw \
       -o qc/s04 --limit 200 --worst-first
   ```

3. **Hard-mine 500 real failures, hand-label them, and fill
   `docs/failure_taxonomy.md`.** The rejects files are the pool. Then adjust
   `DegradeConfig` magnitudes and firing probabilities to match the observed
   frequencies — do not skip to training with the placeholder values.

4. **Train `a53` and `a53s8`** on real + synthetic + negatives, with the
   real-hard set oversampled ~10x.

   ```bash
   python -m pdp.train.cli --preset a53 \
       --labels data/labels/*.jsonl --root data/raw \
       --hard-labels data/labels/hard.jsonl --hard-oversample 10 \
       --synthetic 60000 --negatives 5000 \
       --epochs 150 --batch-size 256 --workers 8 --device cuda \
       --out runs/a53
   ```

5. **Evaluate on held-out real failures**, both scoreboards separately.
   Synthetic-augmented validation flatters the model badly.

   ```bash
   python -m pdp.eval.cli --ckpt runs/a53/best.pt --preset a53 \
       --labels data/labels/test.jsonl --hard-labels data/labels/hard_test.jsonl \
       --root data/raw --negatives 5000 --decode-rate --sensitivity
   ```

6. **Export and benchmark on target.** Under *sustained* load, minutes not
   seconds — DVFS will back off 1.6 GHz.

   ```bash
   python -m pdp.export.cli --ckpt runs/a53/best.pt --preset a53 \
       --out export/a53 --onnx --verify 1000
   make -C runtime aarch64
   # copy pdpnet_parity_aarch64 + export/a53/pdpnet.bin to the target
   ```

7. **Shadow-deploy.** Both detectors in production for weeks, logging both
   outputs plus the decode result, changing nothing.

## Traps already hit — do not re-discover these

Each of these was a real bug found by testing, and each is now pinned.

- **Refinement was a contraction, not a solve.** One centroid pass removes
  only ~50% of the error, because the annulus mask is positioned by the
  homography being corrected. It is a fixed-point iteration now.
- **Edge-clamped sampling fabricates data.** A capstone whose 7x7 block runs
  off the frame gets a plausible-looking ring invented by the sampler. Now
  detected and rejected.
- **The Gaussian splat must be centred on the integer cell**, not the
  continuous position — otherwise no cell reaches exactly 1.0 and
  penalty-reduced focal loss has zero positives.
- **`x * s` vs `(x + 0.5) * s - 0.5`.** Cost 0.39 px silently.
- **A record's coordinate space is not the file's.** Loading a 400x400 image
  for a record written at 120x120 and rescaling by the file's dimensions
  shrank labels 3.3x; end-to-end decode rate went 0.000 -> 1.000 when fixed.
- **`--max-residual-px` is a production-resolution budget.** Applied at
  capture resolution it rejects excellent labels (0.5 px at a 20 px module is
  0.025 modules). Only applies with `--downscale`.
- **Dilation is free in FLOPs, not in wall clock.** `spec` and `rf120` have
  identical MACs; rf120 measures 22% slower.
- **A concurrency test that runs once proves nothing.** The thread pool hung
  1 launch in 5 and passed its test.
- **RS error correction does not protect the finder patterns.** Scratch a PDP
  and detection fails before decoding is reached — 110/110 decodes drop to
  30/110 at strokes 0.15 modules wide. That is the right outcome (those frames
  go to hard mining), and it is the case the network exists for.

## Repo map

```
pdp/geometry.py          module<->pixel, DLT homography, orientation recovery
pdp/schema.py            JSONL label schema
pdp/labeler/             decode gate, sub-pixel refinement, CLIs, demo figures
pdp/datagen/             renderer, degradations, augmentation, negatives
pdp/data/                target encoding, dataset, split manifests, io helpers
pdp/model/               PDPNet, focal+L1 loss, decode, cost analysis
pdp/train/               curriculum, loop, CLI
pdp/eval/                metrics, decode rate, CLI
pdp/export/              BN folding, C blob, ONNX, int8 analysis
runtime/                 reference C + NEON + pthread pool, parity harness
scripts/                 ZXing blackbox labeling run
tests/                   119 tests
```
