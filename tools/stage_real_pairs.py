#!/usr/bin/env python3
"""
stage_real_pairs.py

Add the manually annotated REAL SEM images to an nnU-Net training pair folder,
alongside the synthetic pairs.

Why this helps: the whole difficulty is that the model trains on CycleGAN
output and must generalise to real SEM. A real image with a real label removes
the domain gap entirely for those pixels.

Why it is not free: these are the ONLY annotated real images in the project. An
image used for training can no longer measure anything, so put at least one
aside with --exclude and score on it. The intended use is leave-one-out:

    # fold A: train with img110, keep img100 for scoring
    python tools/stage_real_pairs.py --exclude B58-B3-S2_100 --repeat 8
    # fold B: the other way round
    python tools/stage_real_pairs.py --exclude B58-B3-S2_110 --repeat 8

Label construction: the axis labels are rasterised from the annotator's
per-instance ``_centerlines.json`` with the same call the generator uses for
merge_lines. Do NOT skeletonise the union mask -- measured on img100, that
collapses 280 bundles into 2 connected components and loses 67% of the
centreline length (47.5k px vs 144k px), because the medial axis of a union of
overlapping bundles is not the set of their axes.

Oversampling: nnU-Net samples cases uniformly, so 2 real images among 60
synthetic would be ~3% of patches. --repeat writes each real pair N times under
distinct stems to raise that share.

Author: Oday Allan
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import List

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
GT_DIRS = [
    REPO_ROOT / "Datasets/processed/annotations/B58-B3-S2_100_Electron_TLD_Custom_1.66_um__manual",
    REPO_ROOT / "Datasets/processed/annotations/B58-B3-S2_110_Electron_TLD_Custom_1.66um_manual",
]
# The SEM variant the CycleGAN was trained against and inference runs on.
REAL_SEM_DIR = REPO_ROOT / "Datasets/raw/sem/1p66micron/corrected"
# Which corrected file each annotation corresponds to.
GT_TO_SEM = {
    "B58-B3-S2_100": "sem_full_00000.tif",
    "B58-B3-S2_110": "sem_full_00001.tif",
}
LINES_THICKNESS = 1          # same as the generator's LINES_THICKNESS


def gt_key(d: Path) -> str:
    """Return the GT_TO_SEM key (for example 'B58-B3-S2_100') that the annotation folder name starts with; KeyError if none matches."""
    for k in GT_TO_SEM:
        if d.name.startswith(k):
            return k
    raise KeyError(f"Unrecognised annotation folder: {d.name}")


def main() -> None:
    """Copy the real SEM images and their rasterised centreline labels into `<pair-root>/sem` and `<pair-root>/masks`.

    `--exclude` holds annotations out for scoring, `--repeat` oversamples the real pairs,
    `--dry-run` only reports. Labels are drawn from the annotator's centerlines JSON.
    """
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair-root", default="Datasets/nn_UNet_training/1p66_cal",
                    help="Folder holding sem/ and masks/")
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="Annotation key(s) to HOLD OUT, e.g. B58-B3-S2_100")
    ap.add_argument("--repeat", type=int, default=1,
                    help="Write each real pair this many times (oversampling)")
    ap.add_argument("--thickness", type=int, default=LINES_THICKNESS)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    import sys
    sys.path.insert(0, str(REPO_ROOT / "tools" / "calibration"))
    import validate_against_manual_gt as V

    pair = REPO_ROOT / args.pair_root
    sem_out, msk_out = pair / "sem", pair / "masks"
    if not sem_out.is_dir() or not msk_out.is_dir():
        raise SystemExit(f"{pair} must already contain sem/ and masks/ (run the synth stage first)")

    n_syn = len(list(sem_out.glob("*.png")))
    staged: List[str] = []

    for d in GT_DIRS:
        key = gt_key(d)
        if key in args.exclude:
            print(f"[hold-out] {key}  (kept for scoring, NOT trained on)")
            continue

        sem_src = REAL_SEM_DIR / GT_TO_SEM[key]
        sem = cv2.imdecode(np.fromfile(sem_src, np.uint8), cv2.IMREAD_GRAYSCALE)
        lab = V.gt_lines_mask(d, thickness=args.thickness)
        if lab.shape != sem.shape:
            lab = cv2.resize(lab, (sem.shape[1], sem.shape[0]), interpolation=cv2.INTER_NEAREST)
        lab = ((lab > 127).astype(np.uint8)) * 255

        print(f"[real] {key}: sem {sem.shape} from {sem_src.name}, "
              f"label coverage {(lab > 127).mean():.4f}")
        for r in range(max(1, args.repeat)):
            stem = f"real_{key.replace('-', '_')}_{r:02d}"
            staged.append(stem)
            if args.dry_run:
                continue
            cv2.imwrite(str(sem_out / f"{stem}.png"), sem)
            cv2.imwrite(str(msk_out / f"{stem}.png"), lab)

    total = n_syn + len(staged)
    share = len(staged) / total if total else 0.0
    print(f"\nsynthetic pairs {n_syn} + real {len(staged)} = {total}  "
          f"(real share {share:.1%})")
    if args.exclude:
        print(f"held out for scoring: {', '.join(args.exclude)}")
    else:
        print("WARNING: nothing held out. With both annotations in training there is "
              "no ground truth left to score on, and every reported metric becomes a "
              "training-set number.")
    if args.dry_run:
        print("(dry run, nothing written)")


if __name__ == "__main__":
    main()
