# PDP corner detector — context for Claude Code

Neural detector for QR Position Detection Patterns (finder patterns,
"capstones") at 120x120 input, deployed as a fallback behind an existing
classical rule-based detector.

**Scope: output capstone CENTRES and CORNERS. Nothing downstream.** An
existing decoder consumes those points and does its own region detection and
grid sampling. Homography fitting and decoding are not this project's job --
`pdp/eval/decode_rate.py` is a sanity metric only and must not drive design.

**Target: a SINGLE Cortex-A53 core @ 1.6 GHz, 5 ms.** Not four cores. This is
the binding constraint and it invalidates the plan's ~25 MMAC budget, which
assumes four. See `docs/model_budget.md`.

## Orientation

Read `README.md` first, then `docs/HANDOFF.md` for state and next steps.
`docs/model_budget.md` has the cost analysis; `docs/failure_taxonomy.md` is an
unfilled template that gates the augmentation work.

## Commands

```bash
pip install -r requirements.txt
make test                      # 119 tests; builds the C runtime
make -C runtime aarch64        # cross-compile, validates the NEON path
python -m pdp.model.macs       # cost + receptive field for every preset
```

## Conventions that are easy to break

- **Pixel-centre coordinates everywhere.** Integer coords are pixel *centres*
  (OpenCV warp / PyTorch `align_corners=True`). Rescaling is
  `x -> (x + 0.5) * s - 0.5`, never `x * s`; the difference is 0.39 px at a
  4.4x downscale, larger than the whole 0.3 px label-noise budget. One
  implementation, in `pdp/data/io.py`, pinned against `cv2.resize`.
- **A `LabelRecord`'s geometry lives in `src_w x src_h`, nothing else.** Any
  consumer loading the image at a different size must transform one to match
  the other. Getting this wrong never raises — it silently scales labels and
  every metric downstream still computes. Use `pdp/data/io.py` helpers.
- **The target encoder and the decoder must agree on stride.** Build encoders
  with `TargetEncoder.for_model(cfg)`, never the bare constructor — a stride-8
  model against a stride-4 encoder learns targets wrong by 2x and reports a
  plausible loss. Pinned by `test_encoder_and_decoder_agree_on_stride`.
- **Corners come from `pdp/corner_refine.py`, not the network head.** The
  network gives centres; the refiner recovers corners classically from a crop
  around each one (p50 0.12 px). The learned corner head failed twice and the
  presets `a53c` / `rf120c` exist only so that work is not repeated blind --
  see docs/HANDOFF.md before retrying it.
- **The refiner's residual gate returns `None` on failure.** Do not "helpfully"
  return the corners anyway; that silently reintroduced a 10 px p90.
- **`TargetEncoder.corner_scale` and `decode.CORNER_SCALE` must match** if the
  learned head is ever revisited. They are not linked in code.
- **Degrade after downscaling.** Blur radii and noise sigmas are in
  target-resolution pixels.
- **Don't trust a concurrency test that ran once.** The thread pool shipped
  with a race that hung 1 launch in 5 and passed its single-run test.
  `test_thread_pool_does_not_deadlock` launches it 40 times.

## Do not

- Loosen the labeler's residual gates to raise yield. Rejected frames are the
  hard-mining pool; that is their job.
- Quote host x86 timings as A53 numbers, or qemu timings as anything at all
  (qemu validates NEON *correctness* only).
- Treat `datagen/degrade.py` magnitudes as measured. They are placeholders
  until `docs/failure_taxonomy.md` is filled from real failures.
