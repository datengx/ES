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
| capstone corners | corner error px | **NOT working** -- failed twice, see Open problems |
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

**1. The corner head does not work.** It is fully implemented and plumbed --
config flag, encoder, loss term, decoder, presets `a53c` / `rf120c`, tests --
and it has now failed twice. Centres are unaffected and remain good
(p50 0.44-0.47 px in the same runs).

| attempt | corner loss weight | targets | predicted radius | true | corner err p50 |
|---|---|---|---|---|---|
| 1 | 0.15 | raw cells | 4.98 px | 12.48 | 12.65 px |
| 2 | 1.0 | normalised by 4 cells | 6.20 px | 12.37 | 12.69 px |
| baseline: put every corner *on* the centre | | | 0 | | 12.37 px |

Both attempts land on the baseline, i.e. no better than predicting nothing.

Two hypotheses were tested and **both eliminated**:

* *Corner ordering.* Corners are supervised in module-space order, which asks
  the network to infer symbol orientation. Scoring the best of all 8 dihedral
  orderings only improves 12.65 -> 8.97 px, so ordering is secondary.
* *Loss weight.* Raising 0.15 -> 1.0 and normalising the target moved the
  predicted radius 4.98 -> 6.20 px and no further.
* *Undertraining.* The second run went the full 24 epochs. `loss_cor` sits at
  0.376-0.387 from epoch 6 to epoch 24 -- flat, not slowly converging. The
  final checkpoint's radius ratio drifts to 0.62 (7.71 px against 12.37) while
  its corner error stays at 13.1 px, still above the 12.37 px
  corners-on-the-centre baseline. More epochs is not the answer.

The remaining evidence points at **the trunk not encoding local scale**.
Bucketing by true radius, the predicted radius barely tracks it:

| true radius | n | true p50 | pred p50 | ratio |
|---|---|---|---|---|
| 0-9 px | 256 | 8.88 | 4.92 | 0.55 |
| 9-12 px | 766 | 10.09 | 5.74 | 0.57 |
| 12-15 px | 152 | 12.98 | 6.06 | 0.47 |
| 15-18 px | 21 | 15.64 | 6.77 | 0.43 |

correlation(true, pred) = 0.247. Not a constant -- predicted std 2.03 px
against a true 1.72 px -- but only weakly coupled to the truth, and shrunk by
roughly half everywhere.

Next things to try, in order:

1. **A 3x3 corner head instead of 1x1.** This is the most likely fix and was
   not tried. Module scale is an inherently *spatial* property, and a 1x1 conv
   is a per-cell linear readout that cannot aggregate any neighbourhood to
   measure it. Cost: 48x8x9x900 = 3.1 MMAC on rf120, or 1.04 MMAC on a53
   (+16% there, which is real but affordable).
2. **Train from scratch rather than warm-starting.** Both attempts started
   from a trunk optimised for centre detection only, which had no reason to
   represent scale, and 24 epochs at lr 1.5e-3 did not make it.
3. **Predict log-radius and orientation** instead of four raw offsets, so the
   scale is one scalar the head can regress rather than eight coupled ones.
4. **Supervise on a 3x3 neighbourhood** rather than the peak cell alone, for
   more gradient per capstone.

Reproduce with `PDP_CKPT=... PDP_PRESET=rf120c python scripts/corner_acc.py`,
and read the RADIUS columns before the error columns.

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
