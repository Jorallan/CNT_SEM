#!/usr/bin/env python3
"""
validate_against_manual_gt.py

Score a predicted binary mask for the 1.66 um field of view against the manual
FiberAnnotator annotation, on two axes:

  1. pixel agreement  - IoU, Dice, precision, recall, boundary F1
  2. geometry         - the same descriptors used to calibrate the mask
                        generator (coverage, width, tortuosity, curvature),
                        via tools/calibration/cnt_geom_stats.py

The annotation lives on the raw pixel grid (1024x1536: the raw SEM with its
70 px info bar cropped). Predictions usually come from the scale-normalised
`corrected` grid (1026x1534). Predictions are resampled onto the GT grid before
scoring; the two grids differ by ~0.2% so this is not a meaningful resample.

Ground-truth rasters this script can emit (``--emit-gt``):
  gt_full.png    union of all filament instances (the segmentation target for a
                 model trained on merge_full masks)
  gt_lines.png   centrelines rasterised at ``--lines-thickness`` px (the target
                 for a model trained on merge_lines masks)
  gt_blobs.png   the 16 non-filament blobs, for reference

Usage
-----
    python tools/calibration/validate_against_manual_gt.py --emit-gt Datasets/processed/calibration/gt_rasters
    python tools/calibration/validate_against_manual_gt.py --pred path/to/pred_mask.png --target full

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
DEFAULT_GT_DIR = REPO_ROOT / "Datasets/processed/annotations/B58-B3-S2_100_Electron_TLD_Custom_1.66_um__manual"

# The annotated image is the first raw 1.66 um SEM, i.e. sem_full_00000 after
# databar cropping / scale normalisation.
GT_SOURCE_RAW = "B58-B3-S2_100_Electron_TLD_Custom_1.66_um_.tif"
GT_SOURCE_CORRECTED_STEM = "sem_full_00000"


# --------------------------------------------------------------------------- #
# GT rasters
# --------------------------------------------------------------------------- #

def _gt_base(gt_dir: Path) -> Path:
    hits = sorted(gt_dir.glob("*_centerlines.json"))
    if not hits:
        raise FileNotFoundError(f"No *_centerlines.json under {gt_dir}")
    return Path(str(hits[0])[: -len("_centerlines.json")])


def gt_full_mask(gt_dir: Path = DEFAULT_GT_DIR, include_blobs: bool = False) -> np.ndarray:
    """Union of all annotated filaments as a 0/255 uint8 mask; blobs are added if `include_blobs`."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    base = _gt_base(gt_dir)
    lab = np.array(Image.open(str(base) + "_labels.tif"))
    m = lab > 0
    if include_blobs:
        blob_path = Path(str(base) + "_blobs.tif")
        if blob_path.exists():
            m |= np.array(Image.open(blob_path)) > 0
    return m.astype(np.uint8) * 255


def gt_blobs_mask(gt_dir: Path = DEFAULT_GT_DIR) -> Optional[np.ndarray]:
    """0/255 mask of the non-filament blobs, or None if the annotation has no blobs file."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    p = Path(str(_gt_base(gt_dir)) + "_blobs.tif")
    if not p.exists():
        return None
    return (np.array(Image.open(p)) > 0).astype(np.uint8) * 255


def gt_lines_mask(gt_dir: Path = DEFAULT_GT_DIR, thickness: int = 1) -> np.ndarray:
    """Rasterise the GT centrelines the same way the generator draws merge_lines."""
    base = _gt_base(gt_dir)
    cl = json.loads(Path(str(base) + "_centerlines.json").read_text())
    H, W = int(cl["image_shape_rc"][0]), int(cl["image_shape_rc"][1])
    img = np.zeros((H, W), np.uint8)
    shift = 4
    s = 1 << shift
    for f in cl["filaments"]:
        xy = np.asarray(f["centerline_xy"], np.float32)
        if len(xy) < 2:
            continue
        pts = np.round(xy * s).astype(np.int32)
        cv2.polylines(img, [pts], False, 255, thickness=int(thickness),
                      lineType=cv2.LINE_AA, shift=shift)
    return img


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #

def _to_bool(a: np.ndarray) -> np.ndarray:
    return a > 127 if a.dtype == np.uint8 and a.max() > 1 else a > 0


def pixel_metrics(pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
    """IoU, Dice, precision, recall and further pixel-count metrics of `pred` against `gt` (any dtype, nonzero is foreground)."""
    p, g = _to_bool(pred), _to_bool(gt)
    tp = float(np.sum(p & g))
    fp = float(np.sum(p & ~g))
    fn = float(np.sum(~p & g))
    tn = float(np.sum(~p & ~g))
    eps = 1e-9
    prec = tp / (tp + fp + eps)
    rec = tp / (tp + fn + eps)
    return dict(
        iou=tp / (tp + fp + fn + eps),
        dice=2 * tp / (2 * tp + fp + fn + eps),
        precision=prec,
        recall=rec,
        f1=2 * prec * rec / (prec + rec + eps),
        accuracy=(tp + tn) / (tp + tn + fp + fn + eps),
        pred_coverage=float(p.mean()),
        gt_coverage=float(g.mean()),
    )


def boundary_f1(pred: np.ndarray, gt: np.ndarray, tol_px: int = 2) -> Dict[str, float]:
    """Boundary F1: contour agreement within ``tol_px``, insensitive to interior fill."""
    p, g = _to_bool(pred).astype(np.uint8), _to_bool(gt).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    pb = cv2.morphologyEx(p, cv2.MORPH_GRADIENT, k) > 0
    gb = cv2.morphologyEx(g, cv2.MORPH_GRADIENT, k) > 0
    if pb.sum() == 0 or gb.sum() == 0:
        return dict(boundary_precision=0.0, boundary_recall=0.0, boundary_f1=0.0)
    dt_g = cv2.distanceTransform((~gb).astype(np.uint8), cv2.DIST_L2, 3)
    dt_p = cv2.distanceTransform((~pb).astype(np.uint8), cv2.DIST_L2, 3)
    prec = float((dt_g[pb] <= tol_px).mean())
    rec = float((dt_p[gb] <= tol_px).mean())
    eps = 1e-9
    return dict(boundary_precision=prec, boundary_recall=rec,
                boundary_f1=2 * prec * rec / (prec + rec + eps))


def centerline_metrics(pred: np.ndarray, gt_lines: np.ndarray, tol_px: int = 3) -> Dict[str, float]:
    """Skeleton-level agreement: how much of each centreline the other one covers."""
    from skimage.morphology import skeletonize
    p = _to_bool(pred)
    ps = skeletonize(p)
    gs = _to_bool(gt_lines)
    if ps.sum() == 0 or gs.sum() == 0:
        return dict(centerline_precision=0.0, centerline_recall=0.0, centerline_f1=0.0)
    dt_g = cv2.distanceTransform((~gs).astype(np.uint8), cv2.DIST_L2, 3)
    dt_p = cv2.distanceTransform((~ps).astype(np.uint8), cv2.DIST_L2, 3)
    prec = float((dt_g[ps] <= tol_px).mean())
    rec = float((dt_p[gs] <= tol_px).mean())
    eps = 1e-9
    return dict(centerline_precision=prec, centerline_recall=rec,
                centerline_f1=2 * prec * rec / (prec + rec + eps))


def geometry_metrics(mask: np.ndarray) -> Dict[str, float]:
    """Coverage / width / skeleton descriptors straight off a binary mask."""
    from skimage.morphology import skeletonize
    b = _to_bool(mask).astype(np.uint8)
    if b.sum() == 0:
        return dict(coverage=0.0, width_median=0.0, width_p90=0.0, skeleton_px=0.0)
    dt = cv2.distanceTransform(b, cv2.DIST_L2, 5)
    sk = skeletonize(b.astype(bool))
    w = 2.0 * dt[sk]
    n_cc, _ = cv2.connectedComponents(b, connectivity=8)
    return dict(
        coverage=float(b.mean()),
        width_median=float(np.median(w)) if w.size else 0.0,
        width_p90=float(np.percentile(w, 90)) if w.size else 0.0,
        skeleton_px=float(sk.sum()),
        n_components=float(max(0, n_cc - 1)),
    )


def resize_to(mask: np.ndarray, shape_hw) -> np.ndarray:
    """Nearest-neighbour resize of a mask to `shape_hw` (rows, cols); unchanged if already that size."""
    if mask.shape[:2] == tuple(shape_hw):
        return mask
    return cv2.resize(mask, (shape_hw[1], shape_hw[0]), interpolation=cv2.INTER_NEAREST)


def overlay(gt: np.ndarray, pred: np.ndarray, sem: Optional[np.ndarray] = None) -> np.ndarray:
    """Green = GT only, red = prediction only, yellow = agreement."""
    g, p = _to_bool(gt), _to_bool(resize_to(pred, gt.shape))
    base = (cv2.cvtColor(resize_to(sem, g.shape), cv2.COLOR_GRAY2BGR).astype(np.float32) * 0.55
            if sem is not None else np.zeros((*g.shape, 3), np.float32))
    col = np.zeros((*g.shape, 3), np.float32)
    col[..., 1] = (g & ~p) * 255.0                       # GT only   -> green
    col[..., 2] = (p & ~g) * 255.0                       # pred only -> red
    both = g & p
    col[..., 1] += both * 255.0
    col[..., 2] += both * 255.0                          # agreement -> yellow
    return np.clip(base + col * 0.7, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main() -> None:
    """Emit ground-truth rasters (--emit-gt) and/or score a predicted mask (--pred) against the manual annotation; writes metrics.json and an overlay when --out is given."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt-dir", default=str(DEFAULT_GT_DIR))
    ap.add_argument("--pred", default=None, help="Predicted binary mask image")
    ap.add_argument("--target", choices=["full", "lines"], default="lines",
                    help="What the model was trained to predict. The nnU-Net here "
                         "predicts the bundle AXIS, so 'lines' is the default; "
                         "'full' is only for a full-width bundle model.")
    ap.add_argument("--lines-thickness", type=int, default=4,
                    help="Axis raster thickness in px, matched to the model's target "
                         "convention (the generator draws merge_lines at 2 px).")
    ap.add_argument("--include-blobs", action="store_true",
                    help="Count the 16 annotated blobs as foreground too")
    ap.add_argument("--sem", default=None, help="SEM image for the overlay")
    ap.add_argument("--emit-gt", default=None, help="Write GT rasters to this folder")
    ap.add_argument("--out", default=None, help="Write metrics JSON + overlay here")
    args = ap.parse_args()

    gt_dir = Path(args.gt_dir)
    gt_full = gt_full_mask(gt_dir, include_blobs=args.include_blobs)
    gt_lines = gt_lines_mask(gt_dir, thickness=args.lines_thickness)

    if args.emit_gt:
        out = Path(args.emit_gt)
        out.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / "gt_full.png"), gt_full)
        cv2.imwrite(str(out / "gt_lines.png"), gt_lines)
        blobs = gt_blobs_mask(gt_dir)
        if blobs is not None:
            cv2.imwrite(str(out / "gt_blobs.png"), blobs)
        meta = dict(source_raw=GT_SOURCE_RAW,
                    corrected_stem=GT_SOURCE_CORRECTED_STEM,
                    shape_hw=list(gt_full.shape),
                    lines_thickness=int(args.lines_thickness),
                    include_blobs=bool(args.include_blobs),
                    gt_full=geometry_metrics(gt_full),
                    gt_lines=geometry_metrics(gt_lines))
        (out / "gt_meta.json").write_text(json.dumps(meta, indent=2))
        print(f"[gt] wrote rasters -> {out}")
        print(json.dumps(meta, indent=2))
        if not args.pred:
            return

    if not args.pred:
        ap.error("--pred is required unless only --emit-gt is used")

    pred = cv2.imread(args.pred, cv2.IMREAD_GRAYSCALE)
    if pred is None:
        raise FileNotFoundError(f"Could not read prediction: {args.pred}")

    gt = gt_full if args.target == "full" else gt_lines
    pred_r = resize_to(pred, gt.shape)

    res: Dict[str, object] = dict(
        prediction=str(args.pred),
        target=args.target,
        pred_shape=list(pred.shape),
        gt_shape=list(gt.shape),
    )
    res["pixel"] = pixel_metrics(pred_r, gt)
    res["boundary"] = boundary_f1(pred_r, gt)
    res["centerline"] = centerline_metrics(pred_r, gt_lines)
    res["geometry_pred"] = geometry_metrics(pred_r)
    res["geometry_gt"] = geometry_metrics(gt)

    print(json.dumps(res, indent=2))

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "metrics.json").write_text(json.dumps(res, indent=2))
        sem = cv2.imread(args.sem, cv2.IMREAD_GRAYSCALE) if args.sem else None
        cv2.imwrite(str(out / "overlay_gt_vs_pred.png"), overlay(gt, pred_r, sem))
        print(f"[out] {out}")


if __name__ == "__main__":
    main()
