# Model cost and receptive field

Everything here is reproducible with:

```bash
python -m pdp.model.macs            # all presets
python -m pdp.model.macs --preset spec
```

The numbers are computed analytically from the config, so they are available
before a weight is allocated and cannot drift from what the exported C runtime
executes. `tests/test_model.py` pins them.

## Two places the architecture as written misses its stated targets

The plan specifies the architecture in code and its cost in prose, and the two
do not agree. Both gaps are worth knowing about before training, and one of
them is free to close.

### 1. Cost is 43.7 MMAC, not ~25 MMAC

| layer | cin | cout | HxW | MMAC |
|---|---|---|---|---|
| conv1 | 16 | 32 | 30x30 | 4.15 |
| conv2 | 32 | 32 | 30x30 | 8.29 |
| conv3 | 32 | 48 | 30x30 | 12.44 |
| conv4 | 48 | 48 | 30x30 | 18.66 |
| head | 48 | 3 | 30x30 | 0.13 |
| **total** | | | | **43.68** |

That is **43.68 MMAC / 87.35 MFLOP** per frame against a stated budget of
~25 MMAC / ~50 MFLOP — **1.75x over**. The parameter count, 48.5k, is close
enough to the stated ~60k that it does not signal the discrepancy.

Whether this matters is an empirical question about the target, not an
architectural one: 5 ms across four A53 cores at 1.6 GHz is roughly 8 M
cycles/core, and 43.7 MMAC spread over four cores is ~11 MMAC/core. With a
2-cycle FMLA on a 64-bit NEON datapath (2 FP32 lanes) the arithmetic floor is
~11 M cycles/core — already past budget before a single load is counted. On
those numbers the spec architecture does not fit 5 ms in FP32 and the `tiny`
preset does.

**Measure it on real silicon under sustained load before deciding.** The
estimate above ignores dual-issue and assumes no overlap; the honest answer
comes from the benchmark, not from this table.

### 2. Receptive field is 60 px, not ~120 px

For a stack of 3x3 convolutions, `RF = 1 + 2 * sum(dilations)` in feature
cells, times the 4x downscale for input pixels:

| preset | dilations | RF cells | RF input px |
|---|---|---|---|
| `spec` | (1, 1, 2, 3) | 15 | **60** |
| `rf120` | (1, 2, 4, 8) | 31 | **124** |

The plan calls the ~120 px field "load-bearing" — the network has to see the
quiet zone and code body to *reject* a false finder pattern rather than merely
locate ring structure — and identifies an undersized field as the primary way
this model ends up no better than the rule-based detector. The specified
ladder reaches half of that.

**Dilation is free.** It changes no shape, no parameter, and no MAC:
`test_dilation_is_free_but_changes_receptive_field` asserts exactly that. The
`rf120` preset closes the gap at identical cost.

The exponential ladder (1, 2, 4, 8) is preferred over, say, (1, 1, 5, 7) — both
reach ~120 px, but the doubling ladder keeps successive dilations coprime to
each other's sampling lattice and avoids the gridding artefacts that large
jumps in dilation produce.

## Presets

| preset | channels | dilations | MMAC | MFLOP | params | RF px | meets budget | meets RF |
|---|---|---|---|---|---|---|---|---|
| `spec` | (32,32,48,48) | (1,1,2,3) | 43.68 | 87.35 | 48,531 | 60 | no | no |
| `rf120` | (32,32,48,48) | (1,2,4,8) | 43.68 | 87.35 | 48,531 | 124 | no | yes |
| `tiny` | (24,24,32,32) | (1,2,4,8) | 22.38 | 44.76 | 24,867 | 124 | yes | yes |

`spec` is the plan's literal specification and remains the default so that
nothing is silently changed underneath you. **The recommendation is to train
`rf120` first** — it is the same network with a different dilation ladder, so
it costs nothing to prefer — and to fall back to `tiny` if the target
benchmark says FP32 at 43.7 MMAC does not fit.

Switch with one flag:

```bash
python -m pdp.train.cli --preset rf120 ...
```

## What is not counted

- `pixel_unshuffle` is a memory reshuffle: 0 MAC, 0 params, lossless.
- BatchNorm adds 2 params/channel while training and folds into the conv
  weights at export, so it is excluded from the deployed parameter count.
  Folding is verified numerically (`test_bn_folding_preserves_output`).
- Bias terms appear only after folding; the analytic table counts the fused
  head bias.
