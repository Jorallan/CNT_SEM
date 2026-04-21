# make_cnt_network_masks.py
# Generate multi-bundle CNT network masks + rich supervision
# (instance_id, boundary, centerline, thickness, orient)
# tuned to match SEM scale *without* any rescaling afterwards.
#
# OUTPUT:
#   CNT_SEM/Datasets/raw/masks/bw_full   → network fg masks (PNG)
#   CNT_SEM/Datasets/raw/masks/npz_full  → rich labels (NPZ)
#   CNT_SEM/Datasets/raw/masks/bw_lines  → 1-pixel skeletons (PNG)
#   CNT_SEM/Datasets/raw/masks/scale_report_network.json

import os
import json
import numpy as np
import cv2
from skimage.morphology import skeletonize

# =========================
# Paths (relative to CNT_SEM)
# =========================

# Root of the CNT_SEM repo (tools/..)
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MASKS_ROOT = os.path.join(ROOT_DIR, "Datasets", "raw", "masks")
BW_FULL_DIR = os.path.join(MASKS_ROOT, "bw_full")
NPZ_FULL_DIR = os.path.join(MASKS_ROOT, "npz_full")
BW_LINES_DIR = os.path.join(MASKS_ROOT, "bw_lines")

# Kept for backward compatibility (no longer used for saving)
OUTDIR = BW_FULL_DIR

# =========================
# User knobs (set from SEM)
# =========================
N_IMAGES = 200

# You can give an int (square) or a tuple/list (H, W) to match SEM aspect ratio
IMG_SIZE = (1094, 1536)                  # e.g. 512   OR   (1094, 1536)
#IMG_SIZE = 512                  # e.g. 512   OR   (1094, 1536)
# Targets measured from SEM at the *training resolution* you plan to use
TARGET_WIDTH_PX   = 3.5         # median CNT/bundle width in pixels
TARGET_COVERAGE   = 0.20        # fraction of white pixels (0..1)
UNIQUENESS_FACTOR = 0.40         # overlap correction (0.6..0.85); lower => denser
AXIS_THICKNESS = 4    # 2–3 pixels


# Cosmetic
ERODE_DILATE_AT_JUNCTIONS = True
SEED = 123

# (Optional) report fields for your records
SEM_REF_MAG = 40000
REPORT_JSON = True
REPORT_NAME = "scale_report_network.json"

# =========================
# Bundle generator knobs
# =========================
import CNT_Bundle_Generator_Elastic as gen

# Width range centered on the target (±15%)
gen.WIDTH_RANGE        = (0.5 * TARGET_WIDTH_PX, 1.5 * TARGET_WIDTH_PX)

# Length / curvature — tune to match your SEM “wiggliness”
gen.LENGTH_RANGE       = (500, 1300)   # in pixels on the chosen IMG_SIZE canvas
gen.KAPPA_STD_RANGE    = (0.0015, 0.005)
gen.KAPPA_CORR_RANGE   = (35, 100)
gen.KAPPA_MAX_DEG_PX   = 2.2

# =========================
# Helpers
# =========================

def estimate_width_px(mask_u8: np.ndarray) -> float:
    m = (mask_u8 > 0).astype(np.uint8)
    if m.sum() == 0:
        return 0.0
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    core = 2.0 * dt[m > 0]  # local width ~ 2*DT
    if core.size == 0:
        return 0.0
    lo, hi = np.percentile(core, [50, 80])
    sel = core[(core >= lo) & (core <= hi)]
    return float(np.median(sel if sel.size else core))


def recompute_heads_from_fg(fg_u8: np.ndarray):
    """Given a binary foreground mask, recompute boundary / centerline / thickness / orient."""
    h, w = fg_u8.shape

    # Boundary
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    boundary = cv2.morphologyEx(fg_u8, cv2.MORPH_GRADIENT, k)

    # Centerline (skeleton → soften)
    skel = skeletonize((fg_u8 > 0).astype(np.uint8)).astype(np.float32)
    centerline = cv2.GaussianBlur(skel, (0, 0), 1.0)
    centerline = np.clip(centerline, 0.0, 1.0)

    # Thickness (normalized distance transform)
    dt = cv2.distanceTransform((fg_u8 > 0).astype(np.uint8), cv2.DIST_L2, 3).astype(np.float32)
    if (dt > 0).any():
        norm = np.percentile(dt[dt > 0], 95)
    else:
        norm = 1.0
    thickness = (dt / (norm + 1e-6)) * (dt > 0)

    # Orientation (tangent = perpendicular to gradient of DT)
    dt_smooth = cv2.GaussianBlur(dt, (0, 0), 1.0)
    gx = cv2.Sobel(dt_smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(dt_smooth, cv2.CV_32F, 0, 1, ksize=3)
    tx, ty = -gy, gx
    mag = np.sqrt(tx * tx + ty * ty) + 1e-8
    orient = np.zeros((h, w, 2), np.float32)
    in_fg = (fg_u8 > 0)
    orient[..., 0] = (tx / mag) * in_fg
    orient[..., 1] = (ty / mag) * in_fg

    return boundary.astype(np.uint8), centerline.astype(np.float32), thickness, orient


def draw_one_network(h: int, w: int):
    """
    Draw a network *already at the desired scale*.
    Bundle count n is derived from area balance:
      N_target ≈ coverage * H * W / (u * w_mean * L_mean)
    """
    # Expected width & length (means of the configured ranges)
    w_mu = 0.5 * (gen.WIDTH_RANGE[0]  + gen.WIDTH_RANGE[1])
    L_mu = 0.5 * (gen.LENGTH_RANGE[0] + gen.LENGTH_RANGE[1])

    # Expected bundle count from area balance (with overlap correction)
    N_target = (TARGET_COVERAGE * h * w) / max(1e-6, UNIQUENESS_FACTOR * w_mu * L_mu)
    N_target = int(max(1, round(N_target)))

    # Small jitter so images differ slightly
    lo = max(1, int(round(0.85 * N_target)))
    hi = max(lo, int(round(1.15 * N_target)))
    n  = np.random.randint(lo, hi + 1)

    fg          = np.zeros((h, w), np.uint8)
    instance_id = np.zeros((h, w), np.uint16)
    axes        = []  # store all bundle polylines

    bid = 0
    for _ in range(n):
        # gen.draw_bundle now returns (mask, axis)
        bm, axis = gen.draw_bundle(h, w)
        if bm is None or bm.sum() == 0:
            continue

        bid += 1
        m = (bm > 0)
        instance_id[m] = bid
        fg |= bm

        # keep this bundle's smooth centreline
        if axis is not None and len(axis) >= 2:
            axes.append(axis.astype(np.int32))

    return fg, instance_id, axes



# =========================
# Main
# =========================
if __name__ == "__main__":
    np.random.seed(SEED)

    # Ensure directory structure exists
    os.makedirs(MASKS_ROOT, exist_ok=True)
    os.makedirs(BW_FULL_DIR, exist_ok=True)
    os.makedirs(NPZ_FULL_DIR, exist_ok=True)
    os.makedirs(BW_LINES_DIR, exist_ok=True)

    # Allow int or (H, W)
    if isinstance(IMG_SIZE, int):
        H = W = int(IMG_SIZE)
    else:
        H = int(IMG_SIZE[0])
        W = int(IMG_SIZE[1])

    width_stats = []
    cov_stats   = []

    for i in range(N_IMAGES):
        # 1) draw directly at final scale (no resizing anywhere)
        fg, iid, axes = draw_one_network(H, W)

        # 2) optional cosmetic merge at junctions (semantic only)
        if ERODE_DILATE_AT_JUNCTIONS:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            merged = cv2.dilate(fg, k, iterations=1)
            merged = cv2.erode(merged, k, iterations=1)
            fg = np.maximum(fg, merged)

        # 3) recompute heads *after* the final mask is set
        boundary, centerline, thickness, orient = recompute_heads_from_fg(fg)

        # 4a) save full-width fg mask
        png_path = os.path.join(BW_FULL_DIR, f"cnt_net_{i:04d}.png")
        cv2.imwrite(png_path, fg)

        # 4b) save rich labels
        npz_path = os.path.join(NPZ_FULL_DIR, f"cnt_net_{i:04d}.npz")
        np.savez_compressed(
            npz_path,
            instance_id=iid.astype(np.uint16),
            fg=fg.astype(np.uint8),
            boundary=boundary.astype(np.uint8),
            centerline=centerline.astype(np.float32),
            thickness=thickness.astype(np.float32),
            orient=orient.astype(np.float32),
        )

        # 4c) 1-pixel skeleton mask from the smooth axes (NOT skeletonize)
        skel = np.zeros_like(fg)
        for axis in axes:
            cv2.polylines(skel, [axis], isClosed=False, color=255, thickness=AXIS_THICKNESS, lineType=cv2.LINE_AA)

        line_path = os.path.join(BW_LINES_DIR, f"cnt_net_{i:04d}.png")
        cv2.imwrite(line_path, skel)

        # 5) simple stats
        width_stats.append(estimate_width_px(fg))
        cov_stats.append(float((fg > 0).mean()))


    # =========================
    # Report (for sanity checks)
    # =========================
    med_w = float(np.median(width_stats)) if width_stats else 0.0
    med_c = float(np.median(cov_stats))   if cov_stats   else 0.0

    report = {
        "img_size": [int(H), int(W)],
        "n_images": int(N_IMAGES),
        "target_width_px": float(TARGET_WIDTH_PX),
        "median_width_px": float(med_w),
        "target_coverage": float(TARGET_COVERAGE),
        "median_coverage": float(med_c),
        "uniqueness_factor": float(UNIQUENESS_FACTOR),
        "gen_width_range": [float(gen.WIDTH_RANGE[0]), float(gen.WIDTH_RANGE[1])],
        "gen_length_range": [float(gen.LENGTH_RANGE[0]), float(gen.LENGTH_RANGE[1])],
        "sem_ref_mag_x": int(SEM_REF_MAG),
    }

    if REPORT_JSON:
        report_path = os.path.join(MASKS_ROOT, REPORT_NAME)
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)

    print("Wrote masks + labels under:", MASKS_ROOT)
    print("Median width (px):", f"{med_w:.2f}", "| Target:", TARGET_WIDTH_PX)
    print("Median coverage  :", f"{med_c:.3f}", "| Target:", TARGET_COVERAGE)
