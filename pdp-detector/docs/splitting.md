# Why splitting by code alone is not enough

The plan says: split by physical code and by capture session, never by frame.
Implementing that literally still leaks, in two directions.

**Splitting by `code_id` alone** leaks whenever one session contains several
codes. Put code A in train and code B in val; if both were shot in session 7,
val inherits train's exact lighting, optics, background and sensor state. The
model is measured on conditions it memorised.

**Splitting by `session` alone** leaks the mirror image: the same physical
code photographed in two sessions lands on both sides of the boundary, and
val is scoring frames of an object the model has already seen.

So the atomic unit is neither. Build a bipartite graph of codes and sessions,
join a code to every session it appears in with union-find, and split whole
**connected components**. A component is the smallest group that can move
across the boundary without dragging a shared code or a shared session with
it.

```
sess1 --- codeA           sess3 --- codeD
      \                         \
       -- codeB                  -- codeE --- sess4
sess2 --- codeC

component 1: {sess1, sess2, codeA, codeB, codeC}   <- codeB spans sess1+sess2
component 2: {sess3, sess4, codeD, codeE}          <- codeE spans sess3+sess4
```

## The cost, stated plainly

Granularity. If every session contains every code, the graph collapses to a
single component and **no clean split exists**. `build_manifest` raises in
that case rather than returning a leaky split:

```
ValueError: only 1 independent code/session component(s); cannot build 3
non-leaking splits.  Capture more sessions, or shoot distinct physical codes
per session -- do not fall back to a frame-level split.
```

A corpus that cannot be split cleanly is a corpus you cannot measure on, and
you need to know that before you train, not after.

## Capture guidance that follows

Plan the capture so components exist:

- Shoot **distinct physical codes per session** where you can.
- Reserve a few whole sessions, with codes appearing nowhere else, as the
  test set from the start.
- Record `session` and `code_id` at capture time. `qr_label --session` sets
  the first; `--code-id` sets the second, defaulting to `payload_sha1`, which
  is only correct if each physical code carries a unique payload.

## Assignment

Components are assigned largest-first to whichever split is furthest below its
target frame count. Greedy-by-largest keeps one huge component from swallowing
a whole split, which random assignment does routinely at realistic component
counts.

## Verification

`assert_no_leakage` runs inside `build_manifest` and independently afterwards.
It reports every offending code and session by name.

```bash
python -c "
from pdp.schema import load_records
from pdp.data.manifest import build_manifest, summarize
r = load_records(['data/labels/all.jsonl'])
m = build_manifest(r)
print(summarize(r, m))
m.save('data/splits/manifest.json', r)
"
```
