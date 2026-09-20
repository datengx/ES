"""`pdp-train`: build the corpus, train, and report the two scoreboards.

    python -m pdp.train.cli --synthetic 40000 --negatives 4000 --epochs 150 \
        --labels data/labels/*.jsonl --root data/raw --out runs/exp1

Corpus composition follows plan 2.2: real-easy as the backbone, synthetic for
uniform version/tilt/scale coverage, real-hard oversampled because it is the
only part that tells the truth.
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

from ..data.dataset import PDPDataset, SampleSpec, TargetEncoder
from ..data.manifest import split_groups
from ..datagen.degrade import DegradeConfig
from ..datagen.negatives import make_negative
from ..datagen.render import make_sample
from ..model.macs import report as cost_report
from ..model.pdpnet import PRESETS, PDPNetConfig, build
from ..schema import read_jsonl
from .curriculum import Curriculum
from ..model.loss import LossWeights
from .loop import TrainConfig, train


def synth_factory(rng, out_w, out_h, version_range=(1, 10),
                  module_px_range=(1.5, 8.0), max_tilt_deg=60.0,
                  edge_frac=0.0):
    """Synthetic sample factory.

    `edge_frac` of frames come from `edge_cases.make_edge_sample`, which
    *places* a capstone at a sampled distance from a frame edge rather than
    merely permitting it.  That distinction turned out to matter: simply
    relaxing make_sample's boundary rejection moved measured recall on a
    centre-on-the-boundary capstone from 0.17 only to 0.24, because the pose
    sampler centres codes in the frame and almost never lands a centre in the
    outermost pixel by chance.  Forcing the placement is what actually covers
    the case.

    Distances are sampled in [0, 3.5] modules, biased toward zero, and never
    negative.  The bias matters: sampling uniformly puts only ~14% of edge
    frames within half a module of the boundary, which at a 35% edge fraction
    is 5% of the corpus -- too thin to move the case that actually fails.
    Squaring the uniform draw roughly triples that.

    Never negative because a centre outside the frame has no cell in the
    heatmap: the encoder drops it, so that capstone silently becomes
    background and the frame teaches that a half-visible capstone is nothing
    to report.
    """
    from ..datagen.edge_cases import make_edge_sample

    if edge_frac > 0.0 and rng.random() < edge_frac:
        # Reject placements that push another capstone off-frame.  Those
        # centres cannot be encoded, so that capstone becomes background and
        # the frame teaches the opposite of what it is meant to.
        for _ in range(12):
            s = make_edge_sample(
                rng, float(3.5 * rng.random() ** 2), out_w=out_w, out_h=out_h,
                version=int(rng.integers(version_range[0],
                                         min(version_range[1], 6) + 1)),
                module_px=float(rng.uniform(*module_px_range)),
                max_tilt_deg=min(max_tilt_deg, 35.0),
            )
            if s.inside(out_w, out_h).all():
                return s
    return make_sample(rng, out_w=out_w, out_h=out_h,
                       version_range=version_range,
                       module_px_range=module_px_range,
                       max_tilt_deg=max_tilt_deg)


def load_real_specs(label_paths, root: Path, hard: bool = False,
                    weight: float = 1.0) -> list[SampleSpec]:
    """Load real captures at native resolution, lifting labels to match.

    The image is kept at its own resolution rather than squashed into the
    record's space: re-warp augmentation resamples from it, so every pixel the
    optics resolved is worth keeping.  That makes lifting the record's
    homography to the file's coordinates mandatory -- pairing a 1280x960 image
    with a homography written in 120x120 space produces warps that are wrong
    by the full scale factor, silently.
    """
    from ..data.io import load_record_native

    specs: list[SampleSpec] = []
    for lp in label_paths:
        for rec in read_jsonl(lp):
            got = load_record_native(root, rec)
            if got is None:
                continue
            img, homography, centers = got
            specs.append(SampleSpec(
                kind="real",
                image=img,
                homography=homography,
                version=rec.version,
                centers=centers,
                weight=weight,
                group=f"{rec.code_id}|{rec.session}",
                code_id=rec.code_id or rec.payload_sha1,
                session=rec.session,
            ))
    return specs


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="pdp-train", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", nargs="*", type=Path, default=[],
                    help="JSONL label files (real-easy corpus)")
    ap.add_argument("--hard-labels", nargs="*", type=Path, default=[],
                    help="hand-labelled real failures; oversampled")
    ap.add_argument("--root", type=Path, default=Path("data/raw"))
    ap.add_argument("--synthetic", type=int, default=20000)
    ap.add_argument("--negatives", type=int, default=2000)
    ap.add_argument("--hard-oversample", type=float, default=10.0,
                    help="sampling weight multiplier for the real-hard set")
    ap.add_argument("--preset", default="spec", choices=sorted(PRESETS))
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--warmup-epochs", type=int, default=20)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epoch-len", type=int, default=0,
                    help="samples per epoch (default: corpus size)")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--out", type=Path, default=Path("runs/exp"))
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--corner-weight", type=float, default=1.0,
                    help="loss weight for the corner-offset channels")
    ap.add_argument("--edge-frac", type=float, default=0.15,
                    help="fraction of synthetic frames with capstones clipped "
                         "by the frame boundary (0 to disable)")
    ap.add_argument("--resume", type=Path, default=None,
                    help="checkpoint to fine-tune from")
    ap.add_argument("--log-every", type=int, default=10)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    cfg_model = PDPNetConfig(**PRESETS[args.preset])
    print(cost_report(cfg_model))
    print()

    specs: list[SampleSpec] = []
    if args.labels:
        real = load_real_specs(args.labels, args.root, weight=1.0)
        specs += real
        print(f"real-easy    {len(real)}")
    if args.hard_labels:
        hard = load_real_specs(args.hard_labels, args.root,
                               weight=args.hard_oversample)
        specs += hard
        print(f"real-hard    {len(hard)} (weight x{args.hard_oversample:g})")
    if args.synthetic:
        specs += [SampleSpec(kind="synthetic", weight=1.0)
                  for _ in range(args.synthetic)]
        print(f"synthetic    {args.synthetic}")

    if args.negatives:
        rng = np.random.default_rng(args.seed + 999)
        for _ in range(args.negatives):
            img, kind = make_negative(rng)
            specs.append(SampleSpec(kind="negative", image=img, weight=1.0,
                                    group=f"neg|{kind}"))
        print(f"negatives    {args.negatives}")

    if not specs:
        print("error: empty corpus")
        return 2

    # Real captures are split by code/session component -- consecutive frames
    # of one code are near-duplicates and a random split reports a validation
    # number roughly ten points optimistic.  Synthetic and negative samples are
    # generated fresh on every draw, so they cannot leak and are split at
    # random.
    real_idx = [i for i, s in enumerate(specs) if s.kind == "real"]
    gen_idx = [i for i, s in enumerate(specs) if s.kind != "real"]

    val_idx: set[int] = set()
    test_idx: set[int] = set()

    if real_idx:
        pairs = [(specs[i].code_id, specs[i].session) for i in real_idx]
        groups = split_groups(pairs, args.val_frac, args.test_frac, args.seed)
        val_idx |= {real_idx[j] for j in groups["val"]}
        test_idx |= {real_idx[j] for j in groups["test"]}
        n_comp = len(groups["val"]) + len(groups["test"])
        if n_comp == 0:
            print("\nWARNING: the real corpus has fewer than 3 independent "
                  "code/session components,\n         so it cannot be split "
                  "without leakage and is being used entirely for training.\n"
                  "         Validation numbers below reflect generated data "
                  "only.  Capture more\n         sessions, or shoot distinct "
                  "physical codes per session.")
        else:
            print(f"\nreal corpus split by code/session component: "
                  f"{len(real_idx) - n_comp} train / {len(groups['val'])} val "
                  f"/ {len(groups['test'])} test")

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(gen_idx))
    n_val = int(args.val_frac * len(gen_idx))
    n_test = int(args.test_frac * len(gen_idx))
    val_idx |= {gen_idx[j] for j in perm[:n_val].tolist()}
    test_idx |= {gen_idx[j] for j in perm[n_val:n_val + n_test].tolist()}

    enc = TargetEncoder.for_model(cfg_model, sigma=args.sigma)
    common = dict(encoder=enc, degrade_cfg=DegradeConfig(),
                  synth_factory=partial(synth_factory, edge_frac=args.edge_frac))
    tr = PDPDataset([s for i, s in enumerate(specs)
                     if i not in val_idx and i not in test_idx],
                    augment=True, seed=args.seed,
                    epoch_len=args.epoch_len or None, **common)
    va = PDPDataset([s for i, s in enumerate(specs) if i in val_idx],
                    augment=True, seed=args.seed + 1, **common)

    print(f"\ntrain {len(tr)}  val {len(va)}")

    model = build(args.preset)
    if args.resume is not None:
        import torch

        state = torch.load(args.resume, map_location="cpu",
                           weights_only=False)["model"]
        own = model.state_dict()
        # Load every tensor whose shape matches and report the rest.  Turning
        # on the corner head changes only the final 1x1 conv, so the whole
        # trunk transfers and only the head is re-initialised -- silently
        # dropping mismatched keys would hide a genuine architecture mismatch,
        # so they are named.
        keep = {k: v for k, v in state.items()
                if k in own and own[k].shape == v.shape}
        skipped = sorted(set(state) ^ set(keep))
        model.load_state_dict(keep, strict=False)
        print(f"resumed from {args.resume}: loaded {len(keep)}/{len(own)} tensors")
        if skipped:
            print(f"  re-initialised (shape change or absent): {', '.join(skipped)}")
    tcfg = TrainConfig(
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        num_workers=args.workers, seed=args.seed, device=args.device,
        log_every=args.log_every,
        curriculum=Curriculum(total_epochs=args.epochs,
                              warmup_epochs=args.warmup_epochs),
        loss=LossWeights(corner=args.corner_weight),
    )
    (args.out / "config.json").write_text(json.dumps({
        "model_preset": args.preset, "model": cfg_model.__dict__,
        "train": {k: v for k, v in vars(args).items() if not isinstance(v, Path)},
    }, indent=2, default=str), encoding="utf-8")

    print("\ntraining...")
    res = train(model, tr, va, tcfg, out_dir=args.out)
    print(f"\nbest val RMSE: {res['best_val_rmse']:.4f} px")
    print(f"checkpoints in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
