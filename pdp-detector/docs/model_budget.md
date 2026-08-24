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

**Dilation is free in FLOPs — but not in wall clock.** It changes no shape,
no parameter and no MAC, and `test_dilation_is_free_but_changes_receptive_field`
asserts exactly that. Measured, it is *not* free:

| preset | MMAC | best ms (x86 ref, 1 core) |
|---|---|---|
| `spec` (1,1,2,3) | 43.68 | **10.1** |
| `rf120` (1,2,4,8) | 43.68 | **12.4** |

Same arithmetic, **+22% wall clock**, reproducible across runs. A dilation-8
3x3 convolution reads rows 8 apart, so the cache reuse that adjacent output
rows normally get from overlapping input rows collapses; the kernel becomes
more memory-bound than its FLOP count suggests. On a Cortex-A53 — which is
memory-bound to begin with — expect this penalty to be at least as large.

The receptive field is still worth buying. But "free" was the wrong word, and
it changes the recommendation below: `tiny` reaches the same 124 px field for
*half* the MACs and *half* the measured time, which makes it the better way to
buy the receptive field than `rf120` is.

The exponential ladder (1, 2, 4, 8) is preferred over, say, (1, 1, 5, 7) — both
reach ~120 px, but the doubling ladder keeps successive dilations coprime to
each other's sampling lattice and avoids the gridding artefacts that large
jumps in dilation produce.

## Presets

| preset | channels | dilations | MMAC | MFLOP | params | RF px | x86 ref ms | budget | RF target |
|---|---|---|---|---|---|---|---|---|---|
| `spec` | (32,32,48,48) | (1,1,2,3) | 43.68 | 87.35 | 48,531 | 60 | 10.1 | no | no |
| `rf120` | (32,32,48,48) | (1,2,4,8) | 43.68 | 87.35 | 48,531 | 124 | 12.4 | no | yes |
| `tiny` | (24,24,32,32) | (1,2,4,8) | 22.38 | 44.76 | 24,867 | 124 | **6.3** | yes | yes |

x86 ref ms = best-of-300 single-core, reference C, Xeon @ 2.8 GHz, no NEON
path taken. Useful only as a *relative* measure between presets — see the
A53 projection below.

`spec` is the plan's literal specification and remains the default so that
nothing is silently changed underneath you. **The recommendation is `tiny`:**
it is the only preset that meets both stated targets, and it is half the cost
and half the measured time of the other two while reaching the same receptive
field. Train `rf120` if you find `tiny` underfits — but measure that, do not
assume it.

## Measured runtime

Reference C, `-O3`, no `-ffast-math`. Best-of-400 frames on a Xeon @ 2.8 GHz
with 4 cores. Threading splits by output channel; parity with PyTorch holds at
every thread count (`test_threading_does_not_change_results`).

| preset | MMAC | 1 thread | 4 threads | scaling |
|---|---|---|---|---|
| `spec` | 43.68 | 9.54 ms | **2.68 ms** | 3.6x |
| `rf120` | 43.68 | 12.96 ms | **3.61 ms** | 3.6x |
| `tiny` | 22.38 | 6.42 ms | **2.05 ms** | 3.1x |

These are a *relative* measure between presets and a check that threading
works. They are not A53 numbers and must not be quoted as such. Run-to-run
spread on a shared host is roughly +-5%, so treat the last digit as noise.

### The thread pool had a one-in-five deadlock

Worth recording, because it passed a test. The first pool had workers latch a
shared generation counter at start-up and wait for it to change. That races
with dispatch: a worker not yet scheduled when the first job was posted
recorded that generation as already seen, never ran the job, and the main
thread waited forever for its pending count to reach zero -- all four threads
blocked on futexes.

Measured, it hung **24 of 120 launches**, and passed a single-run test
cleanly, which is exactly why it got committed. Each worker now waits on its
own slot flag, which has no start-up state to get wrong: whenever the thread
is finally scheduled the flag is either set or not, and the same predicate
handles both. 360 launches across 2, 4 and 8 threads complete cleanly.

`test_thread_pool_does_not_deadlock` launches the runtime 40 times with a
timeout, because the race lives in thread start-up and needs many *process*
launches to surface, not many iterations inside one.

### The kernel is not close to peak

`spec` at 9.48 ms single-thread is 4.6 GMAC/s, or 1.65 MAC/cycle at 2.8 GHz —
about **10% of AVX2 peak** (16 MAC/cycle). The cause is shape, not code: the
feature map is 30 wide, so the interior span the inner loop vectorises over is
28 elements, i.e. 3.5 AVX vectors with peeling and remainder around them.

The fix would be to vectorise over *output channels* instead of `ox`, which
needs the weights repacked into an oc-blocked layout at load time. That is
worth doing if and only if the on-target benchmark says FP32 misses the
budget — and note it matters less on the actual target, where NEON is 4 wide
rather than 8, so a 28-element span is 7 full vectors rather than 3.5.

### NEON path: correct, unmeasured

The host build never compiles the NEON code, so host parity says nothing about
the kernels that ship. `make aarch64` cross-compiles for Cortex-A53 and the
result runs under `qemu-aarch64-static`:

```
aarch64 NEON build vs PyTorch, 64 frames:  max |diff| = 5.96e-06   PASS
```

That validates **correctness** of the NEON kernels. Emulated timings are
meaningless and are not reported.

## Projected Cortex-A53 cost

Still a projection — it must be confirmed on target under sustained load.

A Cortex-A53 has a 128-bit NEON register file over a 64-bit datapath: a q-form
`FMLA` issues as two 64-bit micro-ops, giving 4 FP32 MACs per 2 cycles, i.e.
**2 MAC/cycle/core**. At 1.6 GHz that is 3.2 GMAC/s per core.

Taking 40-60% of that for a hand-written direct convolution, and the ~3.1-3.6x
thread scaling measured above:

| preset | MMAC | per core | across 4 cores | fits 5 ms? |
|---|---|---|---|---|
| `spec` / `rf120` | 43.68 | 22.8 - 34.1 ms | **6.7 - 10.0 ms** | no |
| `tiny` | 22.38 | 11.7 - 17.5 ms | **3.8 - 5.7 ms** | marginal |

DVFS backing off 1.6 GHz once the SoC warms makes all of these optimistic.
Benchmark for minutes, not seconds.

**Context that matters:** in the cascade this cost is paid only on frames
where the classical detector already returned fewer than three capstones. At a
95% classical success rate the amortised cost is ~5% of the above, so even
`spec` at 10 ms averages under 0.5 ms per frame. The 5 ms budget is a
worst-case latency bound, not a throughput bound, and which of those actually
constrains you should decide the preset.
