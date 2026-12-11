# postprocess_cnt_masks.py
# Post-process nnUNet binary masks for CNT bundle segmentation from SEM images.
# Goals:
#   1) smooth rough mask edges
#   2) thin bundles / extract centerline axis (skeleton)
#   3) save refined masks + axis masks + overlays on SEM images
#
# Tested logic: threshold -> morph cleanup -> small object removal -> skeletonize -> optional spur pruning
#
# Dependencies:
#   pip install opencv-python numpy scikit-image tqdm
#
# Notes:
# - Input masks can be grayscale (0/255) or RGB. They are thresholded to binary.
# - SEM matching is filename-based (same stem preferred). Fallback tries simple stem matching.
# - Spur pruning may remove real short CNT fragments if set too aggressively.

import argparse
import os
from pathlib import Path
import cv2
import numpy as np
import re
from tqdm import tqdm

from skimage.morphology import (
    remove_small_objects,
    remove_small_holes,
    skeletonize,
)
from skimage.measure import label, regionprops

from common_io import IMAGE_EXTS, REPO_ROOT, imread_any as read_image_any, imwrite_any as write_image_any, to_gray_u8 as common_to_gray_u8


# =============================================================================
# USER SETTINGS (EDIT THESE)
# =============================================================================

# Input/output folders are command-line arguments (see parse_args):
#   --mask-dir  folder with the 0/255 prediction masks      (required)
#   --sem-dir   folder with the matching SEM images         (required)
#   --out-root  output root (default: <mask-dir parent>/postproc)
MASK_DIR = None
SEM_DIR = None
OUT_ROOT = None

# File extensions to scan
IMG_EXTS = IMAGE_EXTS

# Binarization
MASK_THRESHOLD = 127          # threshold for mask images (0..255)

# Morphological cleanup (smoothing)
USE_GAUSSIAN_SMOOTH = True    # smooth ragged edges before thresholding
GAUSSIAN_KSIZE = 5            # must be odd, e.g. 3/5/7
GAUSSIAN_SIGMA = 0            # 0 = auto
RETHRESH_AFTER_GAUSSIAN = 127

OPEN_KSIZE = 3                # removes pepper noise / tiny protrusions
OPEN_ITERS = 1
CLOSE_KSIZE = 3               # closes tiny gaps / edge roughness
CLOSE_ITERS = 1

# Object filtering
MIN_OBJECT_AREA = 20          # remove tiny connected components (px)
MIN_HOLE_AREA = 20            # fill tiny holes inside foreground (px)

# Axis extraction
PRUNE_SPURS = True
SPUR_PRUNE_ITERS = 8          # more = more pruning of tiny branches (start 4-10)
REMOVE_SMALL_SKELETON_CC = 8  # remove tiny skeleton fragments (px)

# Optional "thin refined mask" from axis (for visibly thinner lines)
# If >0, a thin mask is created by dilating skeleton by this radius (px).
# Set to 0 to skip.
THIN_MASK_RADIUS = 1

# Overlay appearance
OVERLAY_ALPHA = 0.55
COLOR_REFINED_MASK = (0, 255, 255)  # BGR, yellow-ish
COLOR_AXIS = (0, 0, 255)            # BGR, red

# Save options
SAVE_REFINED_MASK = True
SAVE_AXIS_MASK = True
SAVE_THIN_MASK = True
SAVE_OVERLAY_REFINED = True
SAVE_OVERLAY_AXIS = True
SAVE_OVERLAY_BOTH = True
SAVE_OVERLAY_THIN = True

# =============================================================================
# INTERNAL HELPERS
# =============================================================================
def extract_frame_id(stem: str):
    """
    Extract a frame/sample numeric ID from filenames such as:
      - sem_full_00000_mask255  -> 00000
      - case00000_0000          -> 00000
      - case00123               -> 00123
    Returns zero-padded string if found, else None.
    """
    s = stem.lower()

    # Priority patterns (match the dataset's file naming)
    patterns = [
        r"sem[_-]?full[_-]?(\d+)(?:[_-]?mask\d*)?$",  # sem_full_00000_mask255
        r"case(\d+)(?:[_-]\d+)?$",                    # case00000_0000
        r"(?:^|[_-])(\d{4,})(?:[_-]|$)",              # generic 4+ digit block
    ]

    for pat in patterns:
        m = re.search(pat, s)
        if m:
            # Normalize to integer then back to zero-padded width of original group
            g = m.group(1)
            try:
                n = int(g)
                return str(n).zfill(len(g))
            except ValueError:
                pass
    return None

def ensure_dir(p: Path):
    """Create the folder `p` (and parents) if missing."""
    p.mkdir(parents=True, exist_ok=True)


def imread_any(path: Path, flags=cv2.IMREAD_UNCHANGED):
    """Read an image from `path` (unicode-safe); wrapper around common_io.imread_any."""
    return read_image_any(path, flags)


def imwrite_any(path: Path, img: np.ndarray):
    """Write `img` to `path`; raises IOError if encoding fails."""
    if not write_image_any(path, img):
        raise IOError(f"Failed to encode image: {path}")


def to_gray_u8(img: np.ndarray) -> np.ndarray:
    """Convert to 2-D uint8 gray; raises ValueError for None or unsupported shapes."""
    g = common_to_gray_u8(img)
    if g is None:
        if img is None:
            raise ValueError("Input image is None")
        raise ValueError(f"Unsupported image shape: {img.shape}")
    return g


def threshold_mask(gray_u8: np.ndarray, thr: int = 127) -> np.ndarray:
    """Binarise a uint8 gray image: pixels above `thr` become 255, others 0."""
    _, bw = cv2.threshold(gray_u8, thr, 255, cv2.THRESH_BINARY)
    return bw


def morph_cleanup(binary_u8: np.ndarray) -> np.ndarray:
    """Smooth rough edges + clean noise. Input/output uint8 {0,255}."""
    m = binary_u8.copy()

    if USE_GAUSSIAN_SMOOTH:
        k = max(3, int(GAUSSIAN_KSIZE) | 1)  # odd
        m = cv2.GaussianBlur(m, (k, k), GAUSSIAN_SIGMA)
        _, m = cv2.threshold(m, RETHRESH_AFTER_GAUSSIAN, 255, cv2.THRESH_BINARY)

    if OPEN_KSIZE > 0 and OPEN_ITERS > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OPEN_KSIZE, OPEN_KSIZE))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, iterations=OPEN_ITERS)

    if CLOSE_KSIZE > 0 and CLOSE_ITERS > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (CLOSE_KSIZE, CLOSE_KSIZE))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=CLOSE_ITERS)

    # skimage cleanup on boolean
    mb = m > 0
    if MIN_OBJECT_AREA > 0:
        mb = remove_small_objects(mb, min_size=MIN_OBJECT_AREA)
    if MIN_HOLE_AREA > 0:
        mb = remove_small_holes(mb, area_threshold=MIN_HOLE_AREA)

    return (mb.astype(np.uint8) * 255)


def neighbor_count_8(skel_u8: np.ndarray) -> np.ndarray:
    """Count 8-neighbors for each skeleton pixel."""
    s = (skel_u8 > 0).astype(np.uint8)
    kernel = np.array([[1, 1, 1],
                       [1, 0, 1],
                       [1, 1, 1]], dtype=np.uint8)
    n = cv2.filter2D(s, ddepth=cv2.CV_16S, kernel=kernel, borderType=cv2.BORDER_CONSTANT)
    return n


def prune_skeleton_spurs(skel_u8: np.ndarray, iters: int = 5) -> np.ndarray:
    """
    Iteratively remove endpoints. This prunes short dangling branches ("spurs").
    Important: too many iterations removes true short CNTs.
    """
    s = (skel_u8 > 0).astype(np.uint8) * 255
    for _ in range(max(0, iters)):
        n = neighbor_count_8(s)
        endpoints = ((s > 0) & (n == 1))
        if not np.any(endpoints):
            break
        s[endpoints] = 0
    return s


def remove_small_skeleton_components(skel_u8: np.ndarray, min_size: int = 8) -> np.ndarray:
    """Drop 8-connected components smaller than `min_size` pixels from a 0/255 skeleton."""
    if min_size <= 1:
        return skel_u8
    lab = label(skel_u8 > 0, connectivity=2)
    out = np.zeros_like(skel_u8, dtype=np.uint8)
    for r in regionprops(lab):
        if r.area >= min_size:
            out[lab == r.label] = 255
    return out


def extract_axis_skeleton(clean_mask_u8: np.ndarray) -> np.ndarray:
    """Skeletonise a cleaned 0/255 mask to a 1 px axis (0/255), then prune short spurs and small components as configured."""
    sk = skeletonize(clean_mask_u8 > 0)  # boolean 1-px skeleton
    sk_u8 = (sk.astype(np.uint8) * 255)

    if PRUNE_SPURS and SPUR_PRUNE_ITERS > 0:
        sk_u8 = prune_skeleton_spurs(sk_u8, SPUR_PRUNE_ITERS)

    if REMOVE_SMALL_SKELETON_CC > 1:
        sk_u8 = remove_small_skeleton_components(sk_u8, REMOVE_SMALL_SKELETON_CC)

    return sk_u8


def skeleton_to_thin_mask(skel_u8: np.ndarray, radius: int = 1) -> np.ndarray:
    """Dilate a 0/255 skeleton by an elliptical kernel of `radius` px (radius 0 returns a copy)."""
    if radius <= 0:
        return skel_u8.copy()
    ksz = 2 * radius + 1
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
    thin = cv2.dilate(skel_u8, k, iterations=1)
    return thin


def overlay_mask(base_img: np.ndarray, mask_u8: np.ndarray, color_bgr=(0, 0, 255), alpha=0.5) -> np.ndarray:
    """Blend `mask_u8` onto the image as a `color_bgr` layer with opacity `alpha`; returns a BGR array."""
    if base_img.ndim == 2:
        vis = cv2.cvtColor(base_img, cv2.COLOR_GRAY2BGR)
    else:
        vis = base_img.copy()
        if vis.shape[2] == 4:
            vis = cv2.cvtColor(vis, cv2.COLOR_BGRA2BGR)

    color_layer = np.zeros_like(vis, dtype=np.uint8)
    color_layer[:, :] = np.array(color_bgr, dtype=np.uint8)

    mask = mask_u8 > 0
    out = vis.copy()
    out[mask] = cv2.addWeighted(vis[mask], 1.0 - alpha, color_layer[mask], alpha, 0)
    return out


def overlay_two_masks(base_img: np.ndarray, mask1_u8: np.ndarray, mask2_u8: np.ndarray,
                      color1=(0,255,255), color2=(0,0,255), alpha=0.5) -> np.ndarray:
    """Overlay `mask1_u8` and then `mask2_u8` on the image in two colours."""
    tmp = overlay_mask(base_img, mask1_u8, color1, alpha)
    out = overlay_mask(tmp, mask2_u8, color2, alpha)
    return out


def build_sem_index(sem_dir: Path):
    """
    Build SEM lookup:
      1) exact stem map
      2) numeric frame-id map (preferred for names like case00000_0000)
    """
    exact = {}
    by_id = {}

    for p in sem_dir.iterdir():
        if not (p.is_file() and p.suffix.lower() in IMG_EXTS):
            continue

        exact[p.stem.lower()] = p

        fid = extract_frame_id(p.stem)
        if fid is not None:
            # if duplicates exist for same frame id, keep first and warn once
            if fid not in by_id:
                by_id[fid] = p

    return {"exact": exact, "by_id": by_id}


def find_matching_sem(mask_path: Path, sem_index: dict):
    """
    Match order:
      1) exact stem match
      2) shared numeric frame id (e.g., 00000)
      3) fallback loose substring match
    """
    stem = mask_path.stem.lower()

    # 1) exact
    if stem in sem_index["exact"]:
        return sem_index["exact"][stem]

    # 2) numeric frame ID
    fid = extract_frame_id(stem)
    if fid is not None and fid in sem_index["by_id"]:
        return sem_index["by_id"][fid]

    # 3) fallback loose substring
    candidates = []
    for s, p in sem_index["exact"].items():
        if stem in s or s in stem:
            candidates.append((abs(len(s) - len(stem)), p))

    if candidates:
        candidates.sort(key=lambda x: x[0])
        return candidates[0][1]

    return None


# =============================================================================
# MAIN
# =============================================================================

def parse_args():
    """Parse --mask-dir, --sem-dir and the optional --out-root."""
    ap = argparse.ArgumentParser(
        description="Post-process binary CNT masks: smooth, thin, extract axes, save overlays on the SEM images."
    )
    ap.add_argument("--mask-dir", required=True, help="Folder with the binary prediction masks (0/255).")
    ap.add_argument("--sem-dir", required=True, help="Folder with the matching SEM images.")
    ap.add_argument("--out-root", default=None,
                    help="Output root. Default: a 'postproc' folder next to --mask-dir.")
    return ap.parse_args()


def main():
    """Post-process every binary mask in --mask-dir.

    Writes masks_refined, masks_axis, masks_thin and the four overlay folders under the
    output root, matching each mask to its SEM image by name or frame id.
    """
    args = parse_args()
    mask_dir = Path(args.mask_dir)
    sem_dir = Path(args.sem_dir)
    out_root = Path(args.out_root) if args.out_root else mask_dir.parent / "postproc"

    if not mask_dir.exists():
        raise FileNotFoundError(f"MASK_DIR not found: {mask_dir}")
    if not sem_dir.exists():
        raise FileNotFoundError(f"SEM_DIR not found: {sem_dir}")

    # Output structure
    out_refined_mask = out_root / "masks_refined"
    out_axis_mask = out_root / "masks_axis"
    out_thin_mask = out_root / "masks_thin"
    out_overlay_refined = out_root / "overlay_refined"
    out_overlay_axis = out_root / "overlay_axis"
    out_overlay_thin = out_root / "overlay_thin"
    out_overlay_both = out_root / "overlay_both"

    for d in [out_root, out_refined_mask, out_axis_mask, out_thin_mask,
          out_overlay_refined, out_overlay_axis, out_overlay_thin, out_overlay_both]:
        ensure_dir(d)


    sem_index = build_sem_index(sem_dir)

    mask_files = sorted([p for p in mask_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS])
    if not mask_files:
        print(f"[WARN] No mask images found in {mask_dir}")
        return

    print(f"Found {len(mask_files)} masks")
    print(f"Mask dir: {mask_dir}")
    print(f"SEM dir : {sem_dir}")
    print(f"Out dir : {out_root}")

    for mp in tqdm(mask_files, desc="Post-processing"):
        try:
            m_raw = imread_any(mp, cv2.IMREAD_UNCHANGED)
            if m_raw is None:
                print(f"[WARN] Could not read mask: {mp.name}")
                continue

            m_gray = to_gray_u8(m_raw)
            m_bin = threshold_mask(m_gray, MASK_THRESHOLD)     # 0/255
            m_clean = morph_cleanup(m_bin)                     # refined segmentation mask
            m_axis = extract_axis_skeleton(m_clean)            # 1-px-ish centerline
            m_thin = skeleton_to_thin_mask(m_axis, THIN_MASK_RADIUS) if THIN_MASK_RADIUS > 0 else m_axis.copy()

            # Save masks
            base_name = mp.stem
            if SAVE_REFINED_MASK:
                imwrite_any(out_refined_mask / f"{base_name}_refined.png", m_clean)
            if SAVE_AXIS_MASK:
                imwrite_any(out_axis_mask / f"{base_name}_axis.png", m_axis)
            if SAVE_THIN_MASK:
                imwrite_any(out_thin_mask / f"{base_name}_thin.png", m_thin)

            # Load matching SEM for overlays
            sem_path = find_matching_sem(mp, sem_index)
            if sem_path is None:
                # still save masks, but warn on overlay
                print(f"[WARN] No SEM match for mask: {mp.name}")
                continue

            sem_img = imread_any(sem_path, cv2.IMREAD_UNCHANGED)
            if sem_img is None:
                print(f"[WARN] Could not read SEM: {sem_path.name}")
                continue

            # Resize masks if size mismatch (prefer mask geometry as source)
            h, w = m_clean.shape[:2]
            sh, sw = sem_img.shape[:2]
            if (h, w) != (sh, sw):
                sem_img = cv2.resize(sem_img, (w, h), interpolation=cv2.INTER_LINEAR)

            # Overlays
            if SAVE_OVERLAY_REFINED:
                ov_ref = overlay_mask(sem_img, m_clean, COLOR_REFINED_MASK, OVERLAY_ALPHA)
                imwrite_any(out_overlay_refined / f"{base_name}_overlay_refined.png", ov_ref)

            if SAVE_OVERLAY_AXIS:
                ov_ax = overlay_mask(sem_img, m_axis, COLOR_AXIS, OVERLAY_ALPHA)
                imwrite_any(out_overlay_axis / f"{base_name}_overlay_axis.png", ov_ax)

            if SAVE_OVERLAY_THIN:
                ov_thin = overlay_mask(sem_img, m_thin, COLOR_AXIS, OVERLAY_ALPHA)
                imwrite_any(out_overlay_thin / f"{base_name}_overlay_thin.png", ov_thin)

            if SAVE_OVERLAY_BOTH:
                ov_both = overlay_two_masks(
 
                    sem_img, m_bin, m_clean,             # wide first, thin second m_clean, m_axis, m_thin 
                    color1=(255, 255, 0),               # BGR cyan for raw mask
                    color2=(0, 0, 255),                 # BGR red for thin axis
                    alpha=OVERLAY_ALPHA
                )
                imwrite_any(out_overlay_both / f"{base_name}_overlay_both.png", ov_both)

        except Exception as e:
            print(f"[ERROR] {mp.name}: {e}")

    print("Done.")
    print(f"Saved outputs under: {out_root}")


if __name__ == "__main__":
    main()
