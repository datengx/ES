# Public datasets

**Framing that matters:** none of these ship sub-pixel PDP centre labels, and
most are natural-scene high-resolution photographs, which does not match a
120x120 embedded capture. Their value is as **raw images to feed through the
Phase 1 auto-labeler**, plus as a negatives and hard-case source. Do not
expect to train on them directly.

Run the labeler over every permissively-licensed set. Every image that decodes
becomes a free labelled sample; everything that does not goes into the
hard-mining candidate pool:

```bash
python -m pdp.labeler.cli /path/to/dataset \
    -o data/labels/public_xyz.jsonl \
    --rejects data/labels/public_xyz.rejects.jsonl \
    --session public_xyz --downscale 120x120
```

The `--rejects` file *is* the hard-mining pool.

| Dataset | Contents | Use here | License note |
|---|---|---|---|
| **ImageU/QR_codes_dataset** (Blanger & Hirata, ICIP 2019) | Largest public natural-scene set with bounding boxes for both QR codes and their FIPs | Best public source of FIP-annotated real scenes; use boxes as a coarse prior, then refine with Phase 1 | **EULA required, research/non-commercial only, redistribution forbidden.** Verify before any commercial use. |
| **Kaggle "Finder Patterns (QR code)"** (samygrisard); mirrored as YOLO at `kolabit/qr-codes` | FIP-level boxes | Pretraining, negatives mining | Check Kaggle terms |
| **BoofCV barcode performance test set** | Real photos across difficulty categories | Hard-case mining, eval | Permissive |
| **Dynamsoft barcode dataset** (~536 images / 1232 QR codes, 16 difficulty categories) | Categorised by failure mode: blur, glare, damage, low contrast, tilt, "lots" | Excellent **eval** set — categories map directly onto the failure taxonomy | Check terms |
| **lovasoa/qrcode-dataset** | Deliberately damaged/distorted QRs | Augmentation realism reference, hard eval | Permissive |
| **QR-DN1.0** (Monfared et al., DOI 10.1016/j.dib.2021.107605) | 6750 distorted/noisy QRs, each paired with a clean ground-truth instance | Paired clean/degraded — calibrate synthetic degradation against real | Elsevier Data-in-Brief, open |
| **xulihang/Barcode-Reading-Performance-Test** | Aggregator linking most public barcode sets + ground-truth scripts | Start here; saves the survey work | Permissive |
| **Roboflow Universe** (`class:qr-code`) | Community sets, up to ~100k images | Bulk image source, uneven quality | Per-dataset |

> These descriptions and licence characterisations come from the project plan
> and have **not** been independently verified in this repository. Confirm the
> current licence text for each dataset before use, and especially before any
> commercial use — the Blanger/Hirata set is research-only.

## Corpus composition (all three required)

| Source | Size | How labelled | Role |
|---|---|---|---|
| **A. Real easy** | 20-50k frames | Phase 1 auto-labeler, free | The backbone |
| **B. Fully synthetic** | 50-100k | Exact by construction | Uniform version/tilt/scale coverage real capture will not give |
| **C. Real hard** | 500-2000 | Hand-labelled | The only set that tells the truth; worth more per sample than the other two combined |

Oversample C by ~10x in the sampler (`--hard-oversample 10`).

## Splitting

Split by physical code **and** capture session, never by frame. Consecutive
frames of one code are near-duplicates and a frame-level split reports a
validation number roughly ten points optimistic.

`pdp/data/manifest.py` enforces this by union-find over the code/session
bipartite graph and splits whole connected components — see
[splitting.md](splitting.md).
