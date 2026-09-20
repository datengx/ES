"""JSONL label schema (plan section 1.1) with validation and I/O.

One record per image.  A record only exists if the image RS-decoded: decode
success is the self-verifying label check, so `decoded` is always True in a
written label file.  The field is kept explicit anyway so that hard-mined
*failures* can be carried in the same format with `decoded: false` and
hand-placed capstones.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Sequence

SCHEMA_VERSION = 1


@dataclass
class Capstone:
    role: str                       # "TL" | "TR" | "BL"
    center: list[float]             # [x, y] image px, sub-pixel refined
    corners: list[list[float]]      # 4x [x, y], outer 7x7 corners, image px
    refine_residual: float          # px disagreement, dark-ring vs inner-3x3
    refine_shift: float = 0.0       # px moved by refinement from decoder centre

    def validate(self) -> None:
        if self.role not in ("TL", "TR", "BL"):
            raise ValueError(f"bad role {self.role!r}")
        if len(self.center) != 2:
            raise ValueError("center must be [x, y]")
        if len(self.corners) != 4 or any(len(c) != 2 for c in self.corners):
            raise ValueError("corners must be 4x[x, y]")


@dataclass
class LabelRecord:
    image: str                      # path relative to the data root
    src_w: int
    src_h: int
    decoded: bool
    payload_sha1: str
    version: int
    ecc_level: str
    grid_size: int
    module_px: float
    homography: list[list[float]]   # module-space -> image-space, 3x3
    capstones: list[Capstone]
    session: str = ""               # capture session id, for split hygiene
    code_id: str = ""               # physical code id, for split hygiene
    labeler: str = ""               # backend that produced this record
    schema_version: int = SCHEMA_VERSION
    extra: dict = field(default_factory=dict)

    def validate(self) -> None:
        if len(self.capstones) != 3:
            raise ValueError(f"expected 3 capstones, got {len(self.capstones)}")
        roles = sorted(c.role for c in self.capstones)
        if roles != ["BL", "TL", "TR"]:
            raise ValueError(f"capstone roles must be TL/TR/BL, got {roles}")
        for c in self.capstones:
            c.validate()
        if self.grid_size != 17 + 4 * self.version:
            raise ValueError("grid_size inconsistent with version")
        if len(self.homography) != 3 or any(len(r) != 3 for r in self.homography):
            raise ValueError("homography must be 3x3")

    def by_role(self, role: str) -> Capstone:
        for c in self.capstones:
            if c.role == role:
                return c
        raise KeyError(role)

    def centers(self) -> list[list[float]]:
        """Centres ordered TL, TR, BL."""
        return [self.by_role(r).center for r in ("TL", "TR", "BL")]

    def max_residual(self) -> float:
        return max(c.refine_residual for c in self.capstones)

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"), sort_keys=False)

    @classmethod
    def from_dict(cls, d: dict) -> "LabelRecord":
        d = dict(d)
        d["capstones"] = [Capstone(**c) for c in d["capstones"]]
        known = {f for f in cls.__dataclass_fields__}
        extra = {k: v for k, v in d.items() if k not in known}
        d = {k: v for k, v in d.items() if k in known}
        if extra:
            d.setdefault("extra", {}).update(extra)
        return cls(**d)


def write_jsonl(path: str | Path, records: Iterable[LabelRecord]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for r in records:
            r.validate()
            fh.write(r.to_json() + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> Iterator[LabelRecord]:
    with Path(path).open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield LabelRecord.from_dict(json.loads(line))
            except Exception as exc:  # noqa: BLE001 - want the line number
                raise ValueError(f"{path}:{line_no}: {exc}") from exc


def load_records(paths: Sequence[str | Path]) -> list[LabelRecord]:
    out: list[LabelRecord] = []
    for p in paths:
        out.extend(read_jsonl(p))
    return out
