# ========================================================================
# CNT_Bundle_Generator_Elastic.py
# ------------------------------------------------------------------------
# Generates realistic CNT-like bundle masks (one per image)
# using an "elastic-beam" curvature model.
#
# The curvature evolves smoothly (Ornstein–Uhlenbeck process),
# mimicking flexible CNT bundles with natural, gradual bending.
# ------------------------------------------------------------------------
# OUTPUT:
#   CNT_SEM/Datasets/raw/masks/bw_full  → full-width bundle masks (PNG)
#   CNT_SEM/Datasets/raw/masks/bw_lines → 1-pixel skeleton masks (PNG)
# ========================================================================

import os
import numpy as np
import cv2
from skimage.morphology import skeletonize

# ========================================================================
# === USER PARAMETERS ====================================================
# ========================================================================

# Root of the CNT_SEM repo (tools/..)
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Output structure under CNT_SEM/Datasets/raw/masks
MASKS_ROOT = os.path.join(ROOT_DIR, "Datasets", "raw", "masks")
BW_FULL_DIR = os.path.join(MASKS_ROOT, "bw_full")
BW_LINES_DIR = os.path.join(MASKS_ROOT, "bw_lines")

# Kept for backward compatibility (not used directly anymore)
OUTDIR = BW_FULL_DIR

N_IMAGES = 300           # number of images to generate
IMG_SIZE = 512           # image width and height in pixels
SEED = 123               # random seed (for reproducibility)

# --- Geometric properties
LENGTH_RANGE = (700, 1400)     # min/max CNT length (px)
WIDTH_RANGE  = (1.89, 3.77)    # min/max bundle thickness (px)
STEP_PX = 2.5                  # distance between successive points (px)
LAST_THICKNESS = None          # updated on each draw_bundle()
AXIS_THICKNESS = 3

# --- Curvature behaviour (elastic beam-like)
KAPPA_STD_RANGE   = (0.0015, 0.0060)   # curvature noise std (rad/px)
KAPPA_CORR_RANGE  = (25, 80)           # curvature correlation length (steps)
KAPPA_MAX_DEG_PX  = 2.5                # absolute curvature limit (deg/px)

# --- Miscellaneous
MARGIN_OFFSET = 4             # safe margin from image border (px)
SAVE_PROGRESS = True          # print progress updates


# ========================================================================
# === CORE FUNCTIONS =====================================================
# ========================================================================

def gen_path(h, w, target_len_px, step_px,
             kappa_std, kappa_corr_steps, kappa_max_rad_per_px,
             thickness, margin_offset=MARGIN_OFFSET):
    """
    Generate a smooth, beam-like CNT path using correlated curvature.

    Returns
    -------
    np.ndarray : sequence of (x,y) coordinates along the path
    """
    n_steps = max(30, int(target_len_px / step_px))
    margin = int(thickness // 2 + margin_offset)

    # random starting position and heading
    x = np.random.uniform(margin, w - margin)
    y = np.random.uniform(margin, h - margin)
    theta = np.random.uniform(0, 2 * np.pi)

    # curvature model: Ornstein–Uhlenbeck process
    rho = np.exp(-1.0 / max(1.0, kappa_corr_steps))
    sigma = kappa_std * np.sqrt(1 - rho**2)
    kappa = np.random.normal(0, kappa_std)

    pts = [(int(x), int(y))]

    for _ in range(n_steps):
        # update curvature smoothly (correlated random walk)
        kappa = rho * kappa + sigma * np.random.randn()
        kappa = float(np.clip(kappa, -kappa_max_rad_per_px, kappa_max_rad_per_px))

        # integrate curvature to get new orientation
        theta += kappa * step_px

        # update position
        nx = x + step_px * np.cos(theta)
        ny = y + step_px * np.sin(theta)

        # stop if reaching the border
        if (nx < margin) or (nx > w - margin) or (ny < margin) or (ny > h - margin):
            break

        x, y = nx, ny
        pts.append((int(x), int(y)))

    if len(pts) < 2:  # ensure drawable
        pts.append((int(x), int(y)))

    return np.array(pts, np.int32)


def draw_bundle(h, w):
    global LAST_THICKNESS

    target_len = np.random.uniform(*LENGTH_RANGE)
    thickness  = int(np.random.uniform(*WIDTH_RANGE))
    kappa_std  = np.random.uniform(*KAPPA_STD_RANGE)
    kappa_corr = np.random.uniform(*KAPPA_CORR_RANGE)
    kappa_max  = np.deg2rad(KAPPA_MAX_DEG_PX)

    # generate smooth polyline
    axis = gen_path(h, w, target_len, STEP_PX,
                    kappa_std, kappa_corr, kappa_max, thickness)

    # full-thickness mask
    img = np.zeros((h, w), np.uint8)
    cv2.polylines(img, [axis], isClosed=False, color=255, thickness=thickness, lineType=cv2.LINE_AA)
    cv2.circle(img, tuple(axis[-1]), max(1, thickness // 2), 255, -1, lineType=cv2.LINE_AA)

    LAST_THICKNESS = int(thickness)

    return img, axis


# ========================================================================
# === MAIN SCRIPT ========================================================
# ========================================================================

if __name__ == "__main__":
    np.random.seed(SEED)

    # Ensure directory structure exists
    os.makedirs(MASKS_ROOT, exist_ok=True)
    os.makedirs(BW_FULL_DIR, exist_ok=True)
    os.makedirs(BW_LINES_DIR, exist_ok=True)

    H = W = IMG_SIZE
    print(f"Generating {N_IMAGES} CNT bundle masks ({IMG_SIZE}×{IMG_SIZE})...")

    for i in range(N_IMAGES):
        # generate full-thickness mask AND the underlying smooth axis polyline
        mask, axis = draw_bundle(H, W)

        # full-width mask
        full_path = os.path.join(BW_FULL_DIR, f"cnt_bundle_{i:04d}.png")
        cv2.imwrite(full_path, mask)

        # 1-pixel skeleton drawn directly from the polyline (smooth, anti-aliased)
        skel = np.zeros_like(mask)
        cv2.polylines(skel, [axis], isClosed=False, color=255, thickness=AXIS_THICKNESS, lineType=cv2.LINE_AA)
        line_path = os.path.join(BW_LINES_DIR, f"cnt_bundle_{i:04d}.png")
        cv2.imwrite(line_path, skel)

        if SAVE_PROGRESS and (i + 1) % 50 == 0:
            print(f"  → {i + 1}/{N_IMAGES} images done")

    print("Generation complete.")
    print("Output root:", MASKS_ROOT)

