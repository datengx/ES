"""Train/val/test manifests with leakage enforced in code (plan 2.3).

Consecutive frames of the same physical code are near-duplicates, so a
frame-level random split reports a validation number roughly ten points
optimistic.  The plan says split by physical code *and* by capture session;
this module makes that a checked property rather than a convention.

Doing it right needs one more step than it first appears.  Splitting by
`code_id` alone leaks whenever a session contains several codes: put code A in
train and code B in val, and if both were shot in session 7 then val inherits
train's exact lighting, optics and background.  Splitting by `session` alone
leaks the mirror image -- the same physical code photographed in two sessions
lands on both sides.

So the atomic unit is neither.  Build a bipartite graph of codes and sessions,
join them with union-find, and split whole connected components.  A component
is the smallest group that can be moved without dragging a shared code or a
shared session across the boundary.

The cost is granularity: if every session contains every code the graph
collapses to one component and no clean split exists.  `build_manifest` raises
in that case rather than silently returning a leaky split -- a corpus that
cannot be split cleanly is a corpus you cannot measure on, and you need to
know that before you train, not after.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from ..schema import LabelRecord

SPLITS = ("train", "val", "test")


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:      # path compression
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a, b) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def group_key(rec: LabelRecord) -> tuple[str, str]:
    code = rec.code_id or rec.payload_sha1 or "unknown_code"
    sess = rec.session or "unknown_session"
    return code, sess


def connected_components(records: Sequence[LabelRecord]) -> dict[int, list[int]]:
    """Map component id -> indices into `records`."""
    uf = _UnionFind()
    for rec in records:
        code, sess = group_key(rec)
        uf.union(("code", code), ("sess", sess))

    comps: dict = defaultdict(list)
    for i, rec in enumerate(records):
        code, _ = group_key(rec)
        comps[uf.find(("code", code))].append(i)
    return {i: v for i, v in enumerate(comps.values())}


@dataclass
class Manifest:
    splits: dict[str, list[int]] = field(default_factory=dict)
    components: dict[str, list[int]] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)

    def save(self, path: str | Path, records: Sequence[LabelRecord]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "counts": self.counts,
            "components": self.components,
            "splits": {
                s: [records[i].image for i in idx] for s, idx in self.splits.items()
            },
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def build_manifest(records: Sequence[LabelRecord], val_frac: float = 0.15,
                   test_frac: float = 0.15, seed: int = 0,
                   min_splits: int = 3) -> Manifest:
    """Assign whole code/session components to splits, sized by frame count."""
    if not records:
        raise ValueError("no records to split")
    comps = connected_components(records)
    if len(comps) < min_splits:
        raise ValueError(
            f"only {len(comps)} independent code/session component(s); cannot "
            f"build {min_splits} non-leaking splits.  Capture more sessions, or "
            f"shoot distinct physical codes per session -- do not fall back to "
            f"a frame-level split."
        )

    rng = np.random.default_rng(seed)
    order = list(comps)
    rng.shuffle(order)

    total = len(records)
    targets = {
        "test": test_frac * total,
        "val": val_frac * total,
        "train": (1.0 - val_frac - test_frac) * total,
    }
    assigned: dict[str, list[int]] = {s: [] for s in SPLITS}
    comp_of: dict[str, list[int]] = {s: [] for s in SPLITS}
    sizes = {s: 0 for s in SPLITS}

    # Largest component first, always into whichever split is furthest below
    # its target.  Greedy-by-largest keeps one huge component from swallowing
    # a whole split, which a random assignment does routinely.
    for cid in sorted(order, key=lambda c: -len(comps[c])):
        pick = max(SPLITS, key=lambda s: targets[s] - sizes[s])
        assigned[pick].extend(comps[cid])
        comp_of[pick].append(cid)
        sizes[pick] += len(comps[cid])

    man = Manifest(
        splits={s: sorted(v) for s, v in assigned.items()},
        components=comp_of,
        counts={s: len(v) for s, v in assigned.items()},
    )
    assert_no_leakage(records, man)
    return man


def assert_no_leakage(records: Sequence[LabelRecord], man: Manifest) -> None:
    """Raise if any code_id or session appears in more than one split."""
    seen_code: dict[str, str] = {}
    seen_sess: dict[str, str] = {}
    problems: list[str] = []
    for split, idx in man.splits.items():
        for i in idx:
            code, sess = group_key(records[i])
            if seen_code.setdefault(code, split) != split:
                problems.append(f"code {code!r} in {seen_code[code]} and {split}")
            if seen_sess.setdefault(sess, split) != split:
                problems.append(f"session {sess!r} in {seen_sess[sess]} and {split}")
    if problems:
        uniq = sorted(set(problems))[:10]
        raise AssertionError(
            f"split leakage detected ({len(set(problems))} case(s)):\n  "
            + "\n  ".join(uniq)
        )


def summarize(records: Sequence[LabelRecord], man: Manifest) -> str:
    lines = []
    for split in SPLITS:
        idx = man.splits.get(split, [])
        if not idx:
            lines.append(f"{split:6s} 0 frames")
            continue
        codes = {group_key(records[i])[0] for i in idx}
        sess = {group_key(records[i])[1] for i in idx}
        mods = np.array([records[i].module_px for i in idx])
        lines.append(
            f"{split:6s} {len(idx):7d} frames  {len(codes):4d} codes  "
            f"{len(sess):3d} sessions  module_px p50={np.percentile(mods,50):.2f}"
        )
    return "\n".join(lines)


def split_groups(pairs: Sequence[tuple[str, str]], val_frac: float = 0.15,
                 test_frac: float = 0.15, seed: int = 0
                 ) -> dict[str, list[int]]:
    """Split indices by code/session component, for callers holding raw pairs.

    Same union-find rule as `build_manifest`, but operating on (code_id,
    session) tuples rather than LabelRecords, so the training pipeline can
    split in-memory samples without materialising label files.

    Unlike `build_manifest` this does not raise when the corpus collapses to
    one component -- the caller may legitimately have a corpus that is mostly
    generated data, which cannot leak.  It returns everything in `train` and
    the caller decides.
    """
    uf = _UnionFind()
    for code, sess in pairs:
        uf.union(("code", code or "unknown_code"), ("sess", sess or "unknown_session"))

    comps: dict = defaultdict(list)
    for i, (code, _) in enumerate(pairs):
        comps[uf.find(("code", code or "unknown_code"))].append(i)

    keys = list(comps)
    if len(keys) < 3:
        return {"train": list(range(len(pairs))), "val": [], "test": []}

    rng = np.random.default_rng(seed)
    rng.shuffle(keys)
    total = len(pairs)
    targets = {"test": test_frac * total, "val": val_frac * total,
               "train": (1.0 - val_frac - test_frac) * total}
    out: dict[str, list[int]] = {s: [] for s in SPLITS}
    sizes = {s: 0 for s in SPLITS}
    for cid in sorted(keys, key=lambda c: -len(comps[c])):
        pick = max(SPLITS, key=lambda s: targets[s] - sizes[s])
        out[pick].extend(comps[cid])
        sizes[pick] += len(comps[cid])
    return {k: sorted(v) for k, v in out.items()}
