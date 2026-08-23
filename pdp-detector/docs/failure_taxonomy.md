# Failure taxonomy

**This document is a template. Fill it from real data before designing
augmentation.**

Step 2 of the execution order is: hard-mine 500 real failures, hand-label
them, *inspect them and write down the failure taxonomy*. Step 3 is: design
augmentation **from** that taxonomy. Doing step 3 first — designing
degradations from intuition — is the single most likely way this project
produces a model that scores well in validation and does nothing in the field.

Nothing in `pdp/datagen/degrade.py` should be treated as final. The default
magnitudes are placeholders chosen to span a plausible range, not measurements.

## How to build the pool

```bash
# every frame that failed to decode is a hard-mining candidate
python -m pdp.labeler.cli data/raw/field_capture \
    -o data/labels/field.jsonl \
    --rejects data/labels/field.rejects.jsonl \
    --session field_capture

wc -l data/labels/field.rejects.jsonl
```

Cross-reference with the classical detector's own failures: the frames worth
the most are the ones where **classical fails and the decoder succeeds** (the
model has something to learn and a free label), and where **both fail but a
human can see the code** (hand-label these; they are the 500).

## Table to fill in

| # | Mode | Frequency in 500 | Example frames | Reproduced by | Magnitude observed | Notes |
|---|---|---|---|---|---|---|
| 1 | Defocus, 1:1:3:1:1 smeared out | | | `degrade.defocus` | radius ? px | |
| 2 | Motion blur | | | `degrade.motion_blur` | length ? px, angle | |
| 3 | Specular highlight over a PDP | | | `degrade.specular` | amp ?, sigma ? | |
| 4 | Low contrast / few gray levels | | | `degrade.contrast_crush`, `quantize` | ? levels | |
| 5 | Steep tilt | | | `render.random_pose` | ? deg | |
| 6 | Small module (far / small code) | | | `module_px_range` | ? px/module | |
| 7 | Print defect: ink spread or dot loss | | | `degrade.module_morphology` | ? | |
| 8 | Physical damage / occlusion | | | `degrade.occlude`, `torn_edge` | ? frac | |
| 9 | Sensor noise at short exposure | | | `degrade.poisson_gaussian_noise` | full-well ?, read ? e- | |
| 10 | Curved or non-planar substrate | | | **not modelled** — see below | | |
| 11 | | | | | | |

## Known gaps in the current degradation model

State these honestly rather than discovering them in the field:

- **Non-planar substrates.** Everything assumes the code lies on a plane, so
  the pose is a homography. A code on a bottle, a bag or a creased label is
  not, and no amount of homography perturbation reproduces it. If this shows
  up in the taxonomy it needs a thin-plate or cylindrical warp added to
  `datagen/render.py`.
- **Rolling shutter.** Modelled only as global linear motion blur. A rolling
  shutter shears the geometry row by row; if the sensor has one and the scene
  moves, this is a geometric effect the augmenter does not produce.
- **Chromatic and lens aberration.** The pipeline is grayscale end to end.
  Colour fringing and field-dependent PSF variation are not modelled; the
  defocus PSF is spatially uniform.
- **Real background statistics.** `datagen` composites onto a flat field
  unless you pass real background crops. Feed real crops through
  `make_sample(background=...)` once you have them.
- **Sensor gain curve.** `poisson_gaussian_noise` is parameterised by
  `full_well` and `read_noise_e`; the defaults are invented. Measure the
  actual gain curve and set them.

## After filling this in

1. Adjust `DegradeConfig` magnitudes and firing probabilities to match the
   observed frequencies. The `p_*` fields are how often each mode fires; set
   them from the "Frequency in 500" column, not from taste.
2. Add any mode the current operators cannot produce.
3. Re-read: does the synthetic corpus, sampled at severity 1.0, look like the
   500? Put them side by side and check. If it does not, the augmentation is
   still fiction.
