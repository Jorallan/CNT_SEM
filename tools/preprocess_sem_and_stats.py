# preprocess_sem_and_stats.py
#
# Standard usage:
#   python tools/preprocess_sem_and_stats.py
#
# All tunable parameters are in the CONFIG section below.

import os
import json
import math
from typing import Tuple, Dict
from types import SimpleNamespace

import cv2
import numpy as np

from common_io import IMAGE_EXTS, iter_image_files, imread_any, imwrite_any


# ============================================================
# PATHS (RELATIVE TO CNT_SEM REPO ROOT)
# ============================================================

THIS_DIR = os.path.dirname(os.path.abspath(__file__))          # .../CNT_SEM/tools
ROOT_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))       # .../CNT_SEM
DATASET_ROOT = os.path.join(ROOT_DIR, "Datasets")

# Real SEM (raw/sem/corrected)
REAL_IN_DEFAULT = os.path.join(DATASET_ROOT, "raw", "sem", "corrected")
# Fake SEM (processed/cyclegan/sem_cyclegan)
FAKE_IN_DEFAULT = os.path.join(DATASET_ROOT, "processed", "cyclegan", "sem_cyclegan_merge")

# Outputs = "home path of sem images plus a folder called 'processed'"
REAL_OUT_DEFAULT = os.path.join(REAL_IN_DEFAULT, "processed")
FAKE_OUT_DEFAULT = os.path.join(FAKE_IN_DEFAULT, "processed")

IMG_EXTS = IMAGE_EXTS


# ============================================================
# CONFIG – EDIT THIS BLOCK ONLY
# ============================================================

CFG = SimpleNamespace(
    # ---- I/O ----
    real_in=REAL_IN_DEFAULT,
    fake_in=FAKE_IN_DEFAULT,
    real_out=REAL_OUT_DEFAULT,
    fake_out=FAKE_OUT_DEFAULT,

    # "joint"  = shared percentile range over real+fake
    # "separate" = each domain normalized independently
    mode="joint",

    # ---- Filters (ON/OFF) ----
    bilateral=False,       # edge-preserving denoise
    flatten=True,         # background flattening
    percentile=False,      # global percentile-based contrast stretch
    clahe=True,           # local contrast enhancement (CLAHE)
    sharpen=False,         # unsharp mask sharpening

    # Match grayscale distribution across images
    # If True, each image is histogram-matched to a global target distribution
    # (joint: real+fake; separate: per domain).
    hist_match=True,

    # ---- Filter parameters ----
    bilateral_d=7,
    bilateral_sigma_color=30.0,
    bilateral_sigma_space=7.0,

    flatten_sigma=35,     # Gaussian sigma for background flattening

    # Percentile stretch range; 2–98 helps stabilize backgrounds
    pct_lo=2.0,
    pct_hi=98.0,

    sharpen_amount=0.5,
    sharpen_sigma=1.0,

    # CLAHE parameters
    clahe_clip=2.0,
    clahe_grid=8,         # N → NxN tiles

    # ---- Resize (for UNet input size) ----
    # If both >0, resize; if 0, keep original size (no tiling here).
    resize_h=0,
    resize_w=0,

    # ---- Domain alignment ----
    # In joint mode: shift synthetic mean to match real mean before stretch
    align_domain=False,

    # ---- Stats output ----
    stats_root=os.path.join(DATASET_ROOT, "sem_norm_stats.json"),
)


# ============================================================
# UTILS
# ============================================================

def list_images(folder: str):
    """Sorted image paths in `folder`; raises FileNotFoundError if there are none."""
    paths = iter_image_files(folder, IMG_EXTS)
    if not paths:
        raise FileNotFoundError(f"No images found in {folder}")
    return paths


def apply_bilateral(gray: np.ndarray, d: int, sigma_color: float, sigma_space: float) -> np.ndarray:
    """Edge-preserving denoising."""
    return cv2.bilateralFilter(gray, d, sigmaColor=sigma_color, sigmaSpace=sigma_space)


def background_flatten(gray: np.ndarray, blur_sigma: int) -> np.ndarray:
    """Subtract heavy blur to remove slow illumination variations."""
    k = max(3, int(blur_sigma) | 1)  # odd kernel
    blurred = cv2.GaussianBlur(gray, (k, k), 0)
    flat = gray.astype(np.float32) - blurred.astype(np.float32)
    flat -= flat.min()
    flat /= (flat.max() + 1e-6)
    flat = (flat * 255.0).astype(np.uint8)
    return flat


def compute_percentiles_from_hist(hist: np.ndarray,
                                  lo_pct: float,
                                  hi_pct: float) -> Tuple[int, int]:
    """Compute intensity percentiles from a 256-bin histogram."""
    total = int(hist.sum())
    if total == 0:
        return 0, 255

    cdf = hist.cumsum()
    lo_val = total * lo_pct / 100.0
    hi_val = total * hi_pct / 100.0

    lo_idx = int(np.searchsorted(cdf, lo_val))
    hi_idx = int(np.searchsorted(cdf, hi_val))

    lo_idx = max(0, min(255, lo_idx))
    hi_idx = max(0, min(255, hi_idx))
    if hi_idx <= lo_idx:
        lo_idx, hi_idx = 0, 255

    return lo_idx, hi_idx


def contrast_stretch_with_bounds(gray: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """Linear stretch mapping [lo, hi] → [0, 255]."""
    g = gray.astype(np.float32)
    g = np.clip(g, lo, hi)
    g = (g - lo) / float(max(hi - lo, 1))
    g = np.clip(g, 0.0, 1.0)
    return (g * 255.0 + 0.5).astype(np.uint8)


def sharpen_unsharp(gray: np.ndarray, amount: float, sigma: float) -> np.ndarray:
    """Simple unsharp masking: sharpen edges while keeping noise under control."""
    if amount <= 0:
        return gray
    blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma)
    sharp = cv2.addWeighted(gray, 1.0 + amount, blur, -amount, 0)
    return np.clip(sharp, 0, 255).astype(np.uint8)


def apply_clahe(gray: np.ndarray, clip_limit: float, tile_grid_size: int) -> np.ndarray:
    """
    Contrast Limited Adaptive Histogram Equalization (CLAHE).
    Local contrast enhancement, useful for low-contrast / variable-background SEM.
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit,
                            tileGridSize=(tile_grid_size, tile_grid_size))
    return clahe.apply(gray)


def resize_if_requested(gray: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """
    Resize image to (target_h, target_w) if both > 0.
    No aspect-ratio preservation (direct warp).
    """
    if target_h > 0 and target_w > 0:
        # cv2.resize expects (width, height)
        gray = cv2.resize(gray, (target_w, target_h), interpolation=cv2.INTER_AREA)
    return gray


def accumulate_stats(gray: np.ndarray,
                     accum: Dict[str, float]):
    """Add the pixel count, sum, sum of squares, min and max of a gray image to the running `accum` dict."""
    g = gray.astype(np.float32)
    n = g.size
    accum["count"] += n
    accum["sum"] += float(g.sum())
    accum["sum_sq"] += float((g * g).sum())
    accum["min"] = min(accum["min"], int(g.min()))
    accum["max"] = max(accum["max"], int(g.max()))


def finalize_stats(accum: Dict[str, float]) -> Dict[str, float]:
    """Turn the accumulated sums into mean, std, min, max and num_pixels."""
    n = accum["count"]
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0, "max": 0, "num_pixels": 0}

    mean = accum["sum"] / n
    var = accum["sum_sq"] / n - mean * mean
    var = max(var, 0.0)
    std = math.sqrt(var)
    return {
        "mean": float(mean),
        "std": float(std),
        "min": int(accum["min"]),
        "max": int(accum["max"]),
        "num_pixels": int(n),
    }


def histogram_match_to_target(gray: np.ndarray, target_hist: np.ndarray) -> np.ndarray:
    """
    Histogram-match 'gray' to a target grayscale distribution given by target_hist (256 bins).

    All images processed with the same target_hist will tend to share the same
    global intensity distribution (up to sampling noise and later local ops like CLAHE).
    """
    if target_hist is None:
        return gray

    target_hist = target_hist.astype(np.float64)
    target_sum = target_hist.sum()
    if target_sum <= 0:
        return gray

    target_cdf = target_hist.cumsum()
    target_cdf /= target_cdf[-1]

    src_hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    src_sum = src_hist.sum()
    if src_sum <= 0:
        return gray

    src_cdf = src_hist.cumsum()
    src_cdf /= src_cdf[-1]

    lut = np.zeros(256, dtype=np.uint8)
    j = 0
    for i in range(256):
        while j < 255 and target_cdf[j] < src_cdf[i]:
            j += 1
        lut[i] = j

    return lut[gray]


# ============================================================
# FIRST PASS: BUILD GLOBAL HISTOGRAM + DOMAIN MEANS
# ============================================================

def first_pass_hist_and_means(real_in: str,
                              fake_in: str,
                              cfg) -> Tuple[np.ndarray, Dict[str, float], Dict[str, float]]:
    """
    Pass 1: apply bilateral + optional flatten; build global 256-bin histogram over both domains;
    and accumulate per-domain means (for optional domain alignment).
    """
    hist_global = np.zeros(256, dtype=np.int64)

    real_acc = {"count": 0.0, "sum": 0.0, "sum_sq": 0.0, "min": 255, "max": 0}
    fake_acc = {"count": 0.0, "sum": 0.0, "sum_sq": 0.0, "min": 255, "max": 0}

    # helper to run through one domain
    def run_domain(in_dir: str, acc: Dict[str, float]):
        if not os.path.isdir(in_dir):
            print(f"[warn] Input folder does not exist: {in_dir}")
            return
        images = list_images(in_dir)
        print(f"[pass1] {in_dir} → {len(images)} images")

        for idx, path in enumerate(images):
            gray = imread_any(path, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                print(f"[warn] Could not read {path}, skipping.")
                continue

            if cfg.bilateral:
                gray = apply_bilateral(
                    gray,
                    d=cfg.bilateral_d,
                    sigma_color=cfg.bilateral_sigma_color,
                    sigma_space=cfg.bilateral_sigma_space,
                )

            if cfg.flatten:
                gray = background_flatten(gray, blur_sigma=cfg.flatten_sigma)

            # ensure uint8
            gray = np.clip(gray, 0, 255).astype(np.uint8)

            # accumulate global histogram
            hist_global[:] += np.bincount(gray.ravel(), minlength=256)

            # accumulate domain stats
            accumulate_stats(gray, acc)

            if (idx + 1) % 100 == 0 or (idx + 1) == len(images):
                print(f"[pass1] processed {idx+1}/{len(images)}")

    run_domain(real_in, real_acc)
    run_domain(fake_in, fake_acc)

    real_stats_pre = finalize_stats(real_acc)
    fake_stats_pre = finalize_stats(fake_acc)

    print(f"[pass1] real_pre  mean={real_stats_pre['mean']:.2f}, std={real_stats_pre['std']:.2f}")
    print(f"[pass1] fake_pre  mean={fake_stats_pre['mean']:.2f}, std={fake_stats_pre['std']:.2f}")

    return hist_global, real_stats_pre, fake_stats_pre


# ============================================================
# SECOND PASS: WRITE NORMALIZED DATASETS
# ============================================================

def second_pass_process_domain(in_dir: str,
                               out_dir: str,
                               lo: int,
                               hi: int,
                               cfg,
                               target_hist: np.ndarray = None,
                               pre_mean_shift: float = 0.0) -> Dict[str, float]:
    """
    Second pass: (re)apply filters, optional pre-mean shift (for synthetic domain alignment),
    global percentile stretch, optional histogram matching, optional CLAHE,
    optional sharpening, optional resize, and write to out_dir.
    Also compute dataset stats after full processing.
    """
    os.makedirs(out_dir, exist_ok=True)

    acc = {"count": 0.0, "sum": 0.0, "sum_sq": 0.0, "min": 255, "max": 0}

    if not os.path.isdir(in_dir):
        print(f"[warn] Input folder does not exist: {in_dir}")
        return finalize_stats(acc)

    images = list_images(in_dir)
    print(f"[pass2] {in_dir} → {len(images)} images → {out_dir}")

    for idx, path in enumerate(images):
        base = os.path.basename(path)
        out_path = os.path.join(out_dir, base)

        gray = imread_any(path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            print(f"[warn] Could not read {path}, skipping.")
            continue

        if cfg.bilateral:
            gray = apply_bilateral(
                gray,
                d=cfg.bilateral_d,
                sigma_color=cfg.bilateral_sigma_color,
                sigma_space=cfg.bilateral_sigma_space,
            )

        if cfg.flatten:
            gray = background_flatten(gray, blur_sigma=cfg.flatten_sigma)

        gray = np.clip(gray, 0, 255).astype(np.float32)

        # Optional domain alignment: shift mean before percentile stretch
        if abs(pre_mean_shift) > 1e-3:
            gray = gray + pre_mean_shift
            gray = np.clip(gray, 0, 255)

        gray = gray.astype(np.uint8)

        # Global percentile-based contrast stretch
        if cfg.percentile:
            gray = contrast_stretch_with_bounds(gray, lo, hi)

        # Optional histogram matching to a global target distribution
        if cfg.hist_match and target_hist is not None:
            gray = histogram_match_to_target(gray, target_hist)

        # Optional local contrast enhancement (CLAHE)
        if cfg.clahe:
            gray = apply_clahe(
                gray,
                clip_limit=cfg.clahe_clip,
                tile_grid_size=cfg.clahe_grid
            )

        # Optional sharpening
        if cfg.sharpen:
            gray = sharpen_unsharp(gray, amount=cfg.sharpen_amount, sigma=cfg.sharpen_sigma)

        # Optional resize to UNet input size (still OFF by default)
        gray = resize_if_requested(gray, cfg.resize_h, cfg.resize_w)

        gray = np.clip(gray, 0, 255).astype(np.uint8)

        if not imwrite_any(out_path, gray):
            print(f"[warn] Could not write {out_path}, skipping.")
            continue

        accumulate_stats(gray, acc)

        if (idx + 1) % 100 == 0 or (idx + 1) == len(images):
            print(f"[pass2] processed {idx+1}/{len(images)}")

    stats = finalize_stats(acc)
    print(f"[pass2] {out_dir} mean={stats['mean']:.2f}, std={stats['std']:.2f}")
    return stats


# ============================================================
# MAIN
# ============================================================

def main():
    """Normalise the real and synthetic SEM folders and write stats.json files.

    'joint' mode shares one percentile range between both domains; 'separate' mode
    normalises each on its own. Settings come from the CONFIG section.
    """
    cfg = CFG

    os.makedirs(DATASET_ROOT, exist_ok=True)
    if cfg.stats_root is None:
        cfg.stats_root = os.path.join(DATASET_ROOT, "sem_norm_stats.json")

    if cfg.mode == "joint":
        print("[mode] JOINT normalization (real + fake share percentile range)")

        # ---------- Pass 1: global hist + pre-stats ----------
        hist_global, real_pre, fake_pre = first_pass_hist_and_means(
            cfg.real_in, cfg.fake_in, cfg
        )

        if cfg.percentile:
            lo, hi = compute_percentiles_from_hist(
                hist_global, lo_pct=cfg.pct_lo, hi_pct=cfg.pct_hi
            )
        else:
            lo, hi = 0, 255

        print(f"[joint] global intensity bounds: lo={lo}, hi={hi}")

        # pre-mean shift for synthetic if requested
        pre_mean_shift = 0.0
        if cfg.align_domain:
            pre_mean_shift = real_pre["mean"] - fake_pre["mean"]
            print(f"[joint] align-domain ON: shifting synthetic by {pre_mean_shift:.2f} gray levels.")

        # Target histogram for matching (if enabled)
        target_hist = hist_global if cfg.hist_match else None

        # ---------- Pass 2: write domains ----------
        real_post = second_pass_process_domain(
            cfg.real_in, cfg.real_out, lo, hi, cfg,
            target_hist=target_hist,
            pre_mean_shift=0.0
        )

        fake_post = second_pass_process_domain(
            cfg.fake_in, cfg.fake_out, lo, hi, cfg,
            target_hist=target_hist,
            pre_mean_shift=pre_mean_shift
        )

    else:
        print("[mode] SEPARATE normalization (real and fake independent)")

        # Real
        hist_real, real_pre, _ = first_pass_hist_and_means(cfg.real_in, "", cfg)
        if cfg.percentile:
            lo_r, hi_r = compute_percentiles_from_hist(hist_real, cfg.pct_lo, cfg.pct_hi)
        else:
            lo_r, hi_r = 0, 255
        print(f"[separate] real bounds: lo={lo_r}, hi={hi_r}")
        target_hist_real = hist_real if cfg.hist_match else None
        real_post = second_pass_process_domain(
            cfg.real_in, cfg.real_out, lo_r, hi_r, cfg,
            target_hist=target_hist_real,
            pre_mean_shift=0.0
        )

        # Fake
        hist_fake, _, fake_pre = first_pass_hist_and_means("", cfg.fake_in, cfg)
        if cfg.percentile:
            lo_f, hi_f = compute_percentiles_from_hist(hist_fake, cfg.pct_lo, cfg.pct_hi)
        else:
            lo_f, hi_f = 0, 255
        print(f"[separate] fake bounds: lo={lo_f}, hi={hi_f}")
        target_hist_fake = hist_fake if cfg.hist_match else None
        fake_post = second_pass_process_domain(
            cfg.fake_in, cfg.fake_out, lo_f, hi_f, cfg,
            target_hist=target_hist_fake,
            pre_mean_shift=0.0
        )

    # --------------------------------------------------------
    # Save stats
    # --------------------------------------------------------
    stats_root = {
        "real_in": os.path.abspath(cfg.real_in),
        "fake_in": os.path.abspath(cfg.fake_in),
        "real_out": os.path.abspath(cfg.real_out),
        "fake_out": os.path.abspath(cfg.fake_out),
        "mode": cfg.mode,
        "real_pre": real_pre,
        "fake_pre": fake_pre,
        "real_post": real_post,
        "fake_post": fake_post,
    }

    with open(cfg.stats_root, "w") as f:
        json.dump(stats_root, f, indent=2)

    # Also per-domain stats in their output folders
    os.makedirs(cfg.real_out, exist_ok=True)
    os.makedirs(cfg.fake_out, exist_ok=True)

    with open(os.path.join(cfg.real_out, "stats.json"), "w") as f:
        json.dump(real_post, f, indent=2)

    with open(os.path.join(cfg.fake_out, "stats.json"), "w") as f:
        json.dump(fake_post, f, indent=2)

    print(f"[done] Saved combined stats → {cfg.stats_root}")
    print(f"[done] Real stats → {os.path.join(cfg.real_out, 'stats.json')}")
    print(f"[done] Fake stats → {os.path.join(cfg.fake_out, 'stats.json')}")


if __name__ == "__main__":
    main()
