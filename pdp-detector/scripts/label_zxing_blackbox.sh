#!/usr/bin/env bash
# Phase 1 over the ZXing blackbox QR corpus: ~180 real photographs across six
# difficulty tiers, each shipping a .txt with its expected payload.  That
# expected payload is what makes this corpus worth starting on -- it lets you
# check that decodes are *correct*, not merely that they happened, which is
# the assumption the entire self-verifying-label argument rests on.
#
#   git clone --depth 1 https://github.com/zxing/zxing /path/to/zxing
#   ./scripts/label_zxing_blackbox.sh /path/to/zxing data/labels/zxing
#
# Apache-2.0.
set -euo pipefail

ZXING_ROOT="${1:?usage: $0 <zxing-repo> <out-dir>}"
OUT="${2:?usage: $0 <zxing-repo> <out-dir>}"
BB="$ZXING_ROOT/core/src/test/resources/blackbox"
TIERS=(qrcode-1 qrcode-2 qrcode-3 qrcode-4 qrcode-5 qrcode-6 multi-qrcode-1)

[ -d "$BB" ] || { echo "no blackbox dir at $BB" >&2; exit 1; }
mkdir -p "$OUT"

for d in "${TIERS[@]}"; do
    [ -d "$BB/$d" ] || continue
    echo "=== $d ==="
    # Native resolution is the master ground truth.  No --downscale here: an
    # absolute pixel residual budget is meaningless at capture resolution,
    # where a module can be 20 px across.
    python -m pdp.labeler.cli "$BB/$d" \
        -o "$OUT/$d.jsonl" \
        --root "$BB" \
        --session "$d" \
        --rejects "$OUT/$d.rejects.jsonl"

    # Same frames transported into 120x120 production space.  The 0.3 px
    # label-noise gate applies here and is the reason this file is smaller.
    python -m pdp.labeler.cli "$BB/$d" \
        -o "$OUT/${d}_120.jsonl" \
        --root "$BB" \
        --session "$d" \
        --downscale 120x120 --quiet
done

: > "$OUT/pdp_groundtruth_native.jsonl"
: > "$OUT/pdp_groundtruth_120.jsonl"
: > "$OUT/hard_mining_pool.jsonl"
for d in "${TIERS[@]}"; do
    [ -f "$OUT/$d.jsonl" ] || continue
    cat "$OUT/$d.jsonl"          >> "$OUT/pdp_groundtruth_native.jsonl"
    cat "$OUT/${d}_120.jsonl"    >> "$OUT/pdp_groundtruth_120.jsonl"
    cat "$OUT/$d.rejects.jsonl"  >> "$OUT/hard_mining_pool.jsonl"
done

echo
echo "native  $(wc -l < "$OUT/pdp_groundtruth_native.jsonl") records"
echo "120x120 $(wc -l < "$OUT/pdp_groundtruth_120.jsonl") records"
echo "rejects $(wc -l < "$OUT/hard_mining_pool.jsonl") frames (hard-mining pool)"
echo
echo "Verify decodes against ZXing's own expected payloads:"
echo "  python -m pdp.labeler.verify_payloads $OUT/pdp_groundtruth_native.jsonl --root $BB"
