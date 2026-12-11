#!/usr/bin/env python3
"""
score_all_annotated.py

Score an nnU-Net inference run against every manually annotated 1.66 um image.

The target is the bundle AXIS, so the reference is the annotator's centrelines
rasterised at the same thickness the generator uses for merge_lines -- not the
full-width label image.

Headline metric is centreline F1, not IoU/Dice: on a 2 px structure a 1 px
offset destroys pixel overlap while the topology is perfect, so IoU understates
an axis model badly. Both are reported.

Usage:
    python tools/calibration/score_all_annotated.py --pred-root <nnunet_infer parent> --tag baseline

Author: Oday Allan
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]

# annotation folder -> the `corrected` stem it corresponds to
ANNOTATED = {
    "B58-B3-S2_100_Electron_TLD_Custom_1.66_um__manual": "sem_full_00000",
    "B58-B3-S2_110_Electron_TLD_Custom_1.66um_manual": "sem_full_00001",
}
PROCESSED = REPO_ROOT / "Datasets/processed/annotations"


def find_pred(pred_root: Path, stem: str) -> Optional[Path]:
    """Newest prediction for `stem` under any nnunet_infer_* subfolder."""
    pats = [f"nnunet_infer_*/preds_by_original_name/{stem}*.png",
            f"nnunet_infer_*/preds_vis_mask_255/{stem}*.png",
            f"preds_by_original_name/{stem}*.png"]
    hits: List[str] = []
    for p in pats:
        hits.extend(glob.glob(str(pred_root / p)))
    if not hits:
        return None
    return Path(sorted(hits, key=lambda h: Path(h).stat().st_mtime)[-1])


def main() -> None:
    """Score an inference run against every annotated image.

    Prints IoU, Dice, precision, recall and centreline F1 per image and the mean over the
    images not listed in --trained-on; writes scores_<tag>.json to the prediction root.
    """
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import validate_against_manual_gt as V
    from skimage.morphology import skeletonize

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred-root", required=True)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--thickness", type=int, default=4,
                    help="Axis raster thickness for the pixel metrics")
    ap.add_argument("--tol", type=int, default=3, help="Centreline tolerance in px")
    ap.add_argument("--trained-on", nargs="*", default=[],
                    help="Annotation key(s) this model TRAINED on, e.g. B58-B3-S2_110. "
                         "They are still scored but excluded from the mean and flagged, "
                         "because a training-set score is not a measurement.")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    pred_root = Path(args.pred_root)
    if not pred_root.is_absolute():
        pred_root = REPO_ROOT / pred_root

    def scores(pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
        tp = float((pred & gt).sum()); fp = float((pred & ~gt).sum()); fn = float((~pred & gt).sum())
        e = 1e-9
        return dict(iou=tp / (tp + fp + fn + e), dice=2 * tp / (2 * tp + fp + fn + e),
                    precision=tp / (tp + fp + e), recall=tp / (tp + fn + e))

    def centreline_f1(pred: np.ndarray, gt_skel: np.ndarray, tol: int) -> Dict[str, float]:
        ps = skeletonize(pred)
        if ps.sum() == 0 or gt_skel.sum() == 0:
            return dict(cl_precision=0.0, cl_recall=0.0, cl_f1=0.0)
        dg = cv2.distanceTransform((~gt_skel).astype(np.uint8), cv2.DIST_L2, 3)
        dp = cv2.distanceTransform((~ps).astype(np.uint8), cv2.DIST_L2, 3)
        p = float((dg[ps] <= tol).mean()); r = float((dp[gt_skel] <= tol).mean())
        return dict(cl_precision=p, cl_recall=r, cl_f1=2 * p * r / (p + r + 1e-9))

    rows = []
    print(f"{'image':<10}{'IoU':>8}{'Dice':>8}{'prec':>8}{'rec':>8}"
          f"{'clP':>8}{'clR':>8}{'clF1':>8}{'cov':>8}{'width':>8}  split")
    for folder, stem in ANNOTATED.items():
        d = PROCESSED / folder
        if not d.is_dir():
            print(f"{folder}: annotation folder missing, skipped")
            continue
        pp = find_pred(pred_root, stem)
        if pp is None:
            print(f"{stem}: no prediction found under {pred_root}")
            continue
        pred = cv2.imread(str(pp), cv2.IMREAD_GRAYSCALE) > 0

        def fit(a: np.ndarray) -> np.ndarray:
            if a.shape == pred.shape:
                return a
            return cv2.resize(a.astype(np.uint8), (pred.shape[1], pred.shape[0]),
                              interpolation=cv2.INTER_NEAREST).astype(bool)

        gt_ax = fit(V.gt_lines_mask(d, thickness=args.thickness) > 0)
        gt_sk = skeletonize(fit(V.gt_lines_mask(d, thickness=1) > 0))

        s = scores(pred, gt_ax); c = centreline_f1(pred, gt_sk, args.tol)
        dt = cv2.distanceTransform(pred.astype(np.uint8), cv2.DIST_L2, 5)
        sk = skeletonize(pred)
        w = 2 * dt[sk]
        wm = float(np.median(w[w > 0])) if w.size else 0.0
        trained = any(k in folder for k in args.trained_on)
        row = dict(image=stem, pred=str(pp), trained_on=trained, **s, **c,
                   pred_coverage=float(pred.mean()), pred_width_median=wm)
        rows.append(row)
        print(f"{stem[-5:]:<10}{s['iou']:>8.3f}{s['dice']:>8.3f}{s['precision']:>8.3f}"
              f"{s['recall']:>8.3f}{c['cl_precision']:>8.3f}{c['cl_recall']:>8.3f}"
              f"{c['cl_f1']:>8.3f}{row['pred_coverage']:>8.4f}{wm:>8.2f}"
              f"  {'TRAINED (not a measurement)' if trained else 'held out'}")

    if rows:
        held = [r for r in rows if not r["trained_on"]]
        scored = held or rows
        m = float(np.mean([r["cl_f1"] for r in scored]))
        label = "HELD-OUT" if held else "all (none held out!)"
        print(f"\n[{args.tag}] mean centreline F1 over {len(scored)} {label} image(s) = {m:.3f}"
              f"   (previous model: 0.610)")
        if len(held) < len(rows):
            tr = float(np.mean([r["cl_f1"] for r in rows if r["trained_on"]]))
            print(f"          (training-set images scored {tr:.3f} -- excluded from the mean)")
        out = Path(args.out) if args.out else pred_root / f"scores_{args.tag}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dict(tag=args.tag, mean_cl_f1=m, rows=rows), indent=2))
        print(f"[out] {out}")


if __name__ == "__main__":
    main()
