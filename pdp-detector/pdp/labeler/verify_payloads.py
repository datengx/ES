"""`verify_payloads`: check decoded payloads against a corpus's own answers.

Decode success is the label gate, but "it decoded" and "it decoded *correctly*"
are different claims, and only the second one licenses treating the capstone
centres as ground truth. Corpora that ship an expected payload per image --
ZXing's blackbox sets store `<image>.txt` -- let you check the stronger one.

Encoding is the wrinkle. A QR payload is bytes; the expected file is text, and
which byte encoding a decoder hands back for a Shift-JIS or ECI-tagged symbol
varies between implementations. A payload that matches under *some* standard
re-encoding is a correct decode reported in a different framing, not a wrong
one, so those are counted separately from genuine mismatches.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from ..schema import read_jsonl

ENCODINGS = ("utf-8", "iso-8859-1", "cp437", "shift_jis", "euc_jp", "cp1252")


def candidate_hashes(expected: bytes) -> set[str]:
    """Every plausible byte framing of the same text."""
    out = {hashlib.sha1(expected).hexdigest()}
    for src in ("utf-8", "iso-8859-1"):
        try:
            text = expected.decode(src)
        except UnicodeDecodeError:
            continue
        for enc in ENCODINGS:
            try:
                out.add(hashlib.sha1(text.encode(enc)).hexdigest())
            except (UnicodeEncodeError, LookupError):
                pass
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="verify_payloads", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels", nargs="+", type=Path)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--suffix", default=".txt",
                    help="expected-payload sidecar extension")
    ap.add_argument("--strict", action="store_true",
                    help="exit non-zero if any payload mismatches")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    total = exact = reframed = missing = 0
    bad: list[tuple[str, bytes]] = []

    for lp in args.labels:
        for rec in read_jsonl(lp):
            side = (args.root / rec.image).with_suffix(args.suffix)
            if not side.exists():
                missing += 1
                continue
            total += 1
            expected = side.read_bytes()
            if rec.payload_sha1 == hashlib.sha1(expected).hexdigest():
                exact += 1
            elif rec.payload_sha1 in candidate_hashes(expected):
                reframed += 1
            else:
                bad.append((rec.image, expected[:48]))

    ok = exact + reframed
    print(f"records with an expected payload : {total}")
    print(f"  exact byte match               : {exact}")
    print(f"  match after re-encoding        : {reframed}")
    print(f"  MISMATCH                       : {len(bad)}")
    print(f"records with no sidecar          : {missing}")
    if total:
        print(f"\ncorrect decode rate: {ok / total:.1%}")
    for image, head in bad[:20]:
        print(f"  mismatch {image}: expected starts {head!r}")

    return 1 if (args.strict and bad) else 0


if __name__ == "__main__":
    raise SystemExit(main())
