#!/usr/bin/env python3
"""
sweep_decision_threshold.py

nnU-Net emits a per-pixel foreground probability and then commits with argmax,
i.e. a hard threshold at p = 0.5. That 0.5 is a default, not a calibrated
choice. This script recovers the probability map for the one manually annotated
1.66 um image and sweeps the threshold, scoring every operating point against
the manual annotation.

Why it is worth doing before any retraining: with precision P and recall R,
Dice = 2PR/(P+R), so d(Dice)/dR = 2P^2/(P+R)^2 and d(Dice)/dP = 2R^2/(P+R)^2.
Lowering the threshold trades precision for recall, and it is a net win while

    dR / (-dP)  >  R^2 / P^2

At the measured P = 0.84, R = 0.28 that ratio is 0.111 -- each point of
precision given up only needs to buy back 0.11 points of recall. A model that
is confident and under-segmenting is therefore sitting a long way from its own
optimum, and the fix costs no retraining.

The sweep also reports a coverage-matched threshold (pick tau so that predicted
coverage equals the mask generator's calibrated 0.4395), which is a prior from
the material rather than from the single annotation, and a plain-threshold
baseline on the raw SEM for reference.

Usage:
    python tools/calibration/sweep_decision_threshold.py \
        --run-dir UNet/adaptive/<run_folder> \
        --out Datasets/processed/validation/threshold_sweep

Author: Oday Allan
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
GT_DIR = REPO_ROOT / "Datasets/processed/annotations/B58-B3-S2_100_Electron_TLD_Custom_1.66_um__manual"
DEFAULT_SEM = REPO_ROOT / "Datasets/raw/sem/1p66micron/corrected/sem_full_00000.tif"
TARGET_COVERAGE = 0.4395          # manual annotation, and the generator's target


# --------------------------------------------------------------------------- #

def load_gt() -> np.ndarray:
    """Boolean ground-truth label image of the annotated 1.66 um frame (nonzero pixels of the *_labels.tif)."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    base = sorted(GT_DIR.glob("*_centerlines.json"))[0]
    base = Path(str(base)[: -len("_centerlines.json")])
    return np.array(Image.open(str(base) + "_labels.tif")) > 0


def scores(pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
    """Pixel IoU, Dice, precision, recall and predicted coverage of boolean `pred` against `gt`."""
    tp = float(np.sum(pred & gt)); fp = float(np.sum(pred & ~gt)); fn = float(np.sum(~pred & gt))
    eps = 1e-9
    p = tp / (tp + fp + eps); r = tp / (tp + fn + eps)
    return dict(iou=tp / (tp + fp + fn + eps), dice=2 * tp / (2 * tp + fp + fn + eps),
                precision=p, recall=r, coverage=float(pred.mean()))


def median_width(pred: np.ndarray) -> float:
    """Median bundle width in px: twice the distance-transform value along the skeleton of `pred` (0 for near-empty masks)."""
    from skimage.morphology import skeletonize
    b = pred.astype(np.uint8)
    if b.sum() < 50:
        return 0.0
    dt = cv2.distanceTransform(b, cv2.DIST_L2, 5)
    sk = skeletonize(pred)
    w = 2 * dt[sk]
    return float(np.median(w[w > 0])) if w.size else 0.0


def predict_probabilities(run_dir: Path, sem_path: Path, out_dir: Path) -> np.ndarray:
    """Run the trained nnU-Net and return the foreground probability map."""
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    model_dir = next((run_dir / "nnUNet_results").glob("*/*"))
    tmp_in = out_dir / "_in"; tmp_out = out_dir / "_out"
    tmp_in.mkdir(parents=True, exist_ok=True); tmp_out.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(str(sem_path), cv2.IMREAD_UNCHANGED)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    cv2.imwrite(str(tmp_in / "case_0000.png"), img)

    have_cuda = torch.cuda.is_available()
    predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=have_cuda,
                                perform_everything_on_device=have_cuda,
                                device=torch.device("cuda" if have_cuda else "cpu"),
                                verbose=False)
    # The compact export copies the checkpoint under its own name (best.pth),
    # not nnU-Net's checkpoint_best.pth.
    fold_dir = model_dir / "fold_all"
    ckpt = next((n for n in ("checkpoint_best.pth", "best.pth", "checkpoint_final.pth",
                             "checkpoint_latest.pth", "latest.pth")
                 if (fold_dir / n).is_file()), None)
    if ckpt is None:
        raise FileNotFoundError(f"No usable checkpoint in {fold_dir}")
    print(f"[sweep] model={model_dir.name} checkpoint={ckpt} device={'cuda' if have_cuda else 'cpu'}")
    predictor.initialize_from_trained_model_folder(str(model_dir), use_folds=("all",),
                                                   checkpoint_name=ckpt)
    predictor.predict_from_files([[str(tmp_in / "case_0000.png")]], [str(tmp_out / "case.png")],
                                 save_probabilities=True, overwrite=True,
                                 num_processes_preprocessing=1, num_processes_segmentation_export=1)

    # nnU-Net names the probability file after the OUTPUT file, keeping its
    # extension: "case.png" -> "case.png.npz".
    hits = sorted(tmp_out.glob("*.npz"))
    if not hits:
        raise FileNotFoundError(f"No probability .npz written under {tmp_out}")
    npz = np.load(hits[0])
    prob = npz["probabilities"]            # (C, [1,] H, W)
    prob = np.squeeze(prob)
    fg = prob[1] if prob.ndim == 3 else prob
    return np.asarray(fg, np.float32)


def main() -> None:
    """Run nnU-Net to get the foreground probability map (or load --prob-npy), sweep the decision threshold and write sweep.json and threshold_sweep.png under --out."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="nnU-Net run folder, e.g. UNet/adaptive/<run_folder>")
    ap.add_argument("--sem", default=str(DEFAULT_SEM))
    ap.add_argument("--out", default="Datasets/processed/validation/threshold_sweep")
    ap.add_argument("--prob-npy", default=None, help="Reuse a cached probability map")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    gt = load_gt()

    if args.prob_npy and Path(args.prob_npy).exists():
        fg = np.load(args.prob_npy)
    else:
        fg = predict_probabilities(REPO_ROOT / args.run_dir, Path(args.sem), out)
        np.save(out / "prob_fg.npy", fg)

    if fg.shape != gt.shape:
        fg = cv2.resize(fg, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)

    rows = []
    for tau in np.round(np.arange(0.02, 0.99, 0.02), 3):
        s = scores(fg >= tau, gt); s["tau"] = float(tau); s["width"] = median_width(fg >= tau)
        rows.append(s)

    best = max(rows, key=lambda r: r["dice"])
    at05 = min(rows, key=lambda r: abs(r["tau"] - 0.5))
    tau_cov = float(np.percentile(fg, 100 * (1 - TARGET_COVERAGE)))
    s_cov = scores(fg >= tau_cov, gt); s_cov["tau"] = tau_cov; s_cov["width"] = median_width(fg >= tau_cov)

    print(f"{'tau':>6}{'IoU':>8}{'Dice':>8}{'prec':>8}{'rec':>8}{'cov':>8}{'width':>8}")
    for r in rows:
        if round(r["tau"] * 100) % 10 == 0 or abs(r["tau"] - best["tau"]) < 1e-6:
            mark = "  <- best" if abs(r["tau"] - best["tau"]) < 1e-6 else ""
            print(f"{r['tau']:>6.2f}{r['iou']:>8.3f}{r['dice']:>8.3f}{r['precision']:>8.3f}"
                  f"{r['recall']:>8.3f}{r['coverage']:>8.3f}{r['width']:>8.2f}{mark}")
    print(f"\nargmax default (tau=0.5) : IoU {at05['iou']:.3f}  Dice {at05['dice']:.3f}  width {at05['width']:.2f}")
    print(f"best threshold  (tau={best['tau']:.2f}) : IoU {best['iou']:.3f}  Dice {best['dice']:.3f}  width {best['width']:.2f}")
    print(f"coverage-matched(tau={tau_cov:.3f}) : IoU {s_cov['iou']:.3f}  Dice {s_cov['dice']:.3f}  width {s_cov['width']:.2f}")

    (out / "sweep.json").write_text(json.dumps(
        dict(rows=rows, best=best, at_default_0p5=at05, coverage_matched=s_cov,
             target_coverage=TARGET_COVERAGE), indent=2))

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        t = [r["tau"] for r in rows]
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
        for k in ("dice", "iou", "precision", "recall"):
            ax[0].plot(t, [r[k] for r in rows], label=k)
        ax[0].axvline(0.5, ls="--", c="k", lw=1, label="argmax default")
        ax[0].axvline(best["tau"], ls=":", c="r", lw=1.5, label=f"best ({best['tau']:.2f})")
        ax[0].set_xlabel("foreground probability threshold"); ax[0].legend(); ax[0].grid(alpha=.3)
        ax[1].plot(t, [r["width"] for r in rows], c="C2", label="predicted median width")
        ax[1].axhline(14.39, ls="--", c="k", lw=1, label="GT width 14.39 px")
        ax[1].set_xlabel("threshold"); ax[1].set_ylabel("px"); ax[1].legend(); ax[1].grid(alpha=.3)
        fig.suptitle("nnU-Net decision threshold sweep vs the manual annotation")
        fig.savefig(out / "threshold_sweep.png", dpi=110)
    except Exception as exc:
        print("(plot skipped:", exc, ")")
    print(f"\n[out] {out}")


if __name__ == "__main__":
    main()
