# Deployment

## Order of operations

1. **Reference C, FP32, verified against PyTorch.** Non-negotiable first step,
   and it is wired into export so a blob cannot ship without it:

   ```bash
   python -m pdp.export.cli --ckpt runs/exp1/best.pt --out export/exp1 --verify 1000
   ```

   Passes at `max |C - PyTorch| < 2e-4`. Typical observed value is ~3e-6,
   which is FP32 accumulation-order noise, not a bug.

2. **NEON kernels.** `runtime/pdpnet.c` carries a NEON path guarded by
   `__ARM_NEON`, compiled in automatically when targeting aarch64:

   ```bash
   make -C runtime CC=aarch64-linux-gnu-gcc \
        ARCH_FLAGS="-mcpu=cortex-a53 -mtune=cortex-a53"
   ```

   `-ffast-math` is deliberately **not** used. The parity check against
   PyTorch is the contract, and reassociation breaks it.

3. **BatchNorm folded at export.** Free, and it matters at this size: each BN
   is another full pass over a 30x30x48 activation on a design that is already
   memory bound, for arithmetic that bakes into weights being loaded anyway.

4. **Benchmark on target silicon under sustained load**, not a cold single
   run — DVFS will back off from 1.6 GHz once the SoC warms.

   ```bash
   ./runtime/pdpnet_parity export/exp1/pdpnet.bin in.f32 out.f32 5000
   ```

   Reports mean and best single-core milliseconds. Run it for minutes, not
   seconds, and watch whether the mean drifts up.

5. **Int8 only if needed.** Per-channel symmetric weights, per-tensor
   activations, ~1000 calibration frames from the *deployment* distribution.
   **Expect ~2x, not 4x** — ARMv8.0 has no `SDOT`, so int8 lowers to
   `SMULL`/`SMLAL` widening chains plus requantisation. Get FP32 right first.

   ```bash
   python -c "
   from pdp.export.quantize import collect_calibration, quantization_report, simulate_int8
   ..."
   ```

   `simulate_int8` gives a cheap upper bound on the accuracy cost before any
   int8 kernel is written. If it already moves centres by a meaningful
   fraction of a pixel, int8 is not worth pursuing on this model.

## Why direct convolution, not im2col

At 30x30 spatial the im2col buffer is a 9x blow-up of the activation, feeding
a GEMM whose M and N are far too small to amortise building it. The packing
cost alone exceeds the arithmetic it enables. `runtime/pdpnet.c` convolves
directly with the 3x3 taps unrolled and the interior span computed ahead of
the inner loop, so no tap is branch-tested per pixel.

## Why dense 3x3, not depthwise-separable

Depthwise convolution performs roughly one MAC per byte of activation it
touches. The A53's NEON datapath is 64 bits wide with a 2-cycle FMLA, so this
model runs out of memory bandwidth long before it runs out of arithmetic.
Dense convolution reuses each loaded activation across every output channel;
depthwise reuses it across none, and loses on wall clock despite winning on
paper.

## Cascade

Classical always, ~15 us. Escalate to the network only when classical returns
fewer than three capstones or its cross-checks disagree. Average cost stays
near zero; the network's cost is paid only on frames that were already
failing.

```
frame -> classical detector (~15 us)
           |
           +-- 3 capstones, cross-checks agree -> decode        (the 95% case)
           |
           +-- < 3 capstones, or disagreement
                 |
                 v
               PDPNet -> decode
```

## Shadow mode

Run both detectors in production for several weeks, logging both outputs plus
the decode result, changing nothing. This gives the real failure distribution
— which is what `docs/failure_taxonomy.md` should have been filled from — and
proves the model earned its place before it can hurt anything.

The logged pairs are also the highest-value hard-mining pool you will ever
have: every frame where classical failed and the network succeeded (or vice
versa) is a labelled training example about the boundary between them.

## Release gate

Do not ship on recall alone. `pdp.eval.metrics.regression_check` gates on
both:

```python
ok, msg = regression_check(baseline_stats, candidate_stats, "recall@2px")
```

It fails a candidate whose recall improved but whose centre RMSE regressed —
the exact trade that finds codes classical misses while losing decodes
elsewhere.
