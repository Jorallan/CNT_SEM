#!/usr/bin/env python
"""
SemImagesProcessing.py

Normalize SEM images to a common pixel scale using HFW parsed from filenames.

Reads raw SEMs from:
  Datasets/raw/sem/raw

Writes full-resolution normalized TIFFs to:
  Datasets/raw/sem/corrected_2

Key fix vs typical OpenCV scripts:
- Robust Windows path reading for filenames containing non-ASCII (e.g., "µ")
  via np.fromfile + cv2.imdecode (cv2.imread often fails for such paths).
"""

import argparse
import os
import re
import glob
import numpy as np
import cv2

from common_io import IMAGE_EXTS, REPO_ROOT, imread_any, to_gray_u8 as common_to_gray_u8

# ========= layout =========
ROOT = str(REPO_ROOT)
INPUT_DIR_RAW = os.path.join(ROOT, "Datasets", "raw", "sem", "raw")
OUT_DIR_FULL  = os.path.join(ROOT, "Datasets", "raw", "sem", "corrected_2")
# =========================

# ========= knobs =========
ENABLE_SCALE_NORMALIZATION = True
HFW_REF_UM_WINDOW = (5.0, 6.0)
PPNM_REF_OVERRIDE = None

KEEP_FILES_WITHOUT_HFW = True   # if False: skip images missing HFW token
CROP_BOTTOM_FRAC = 0.06
CLEAN_OUTPUT_DIR = True

TARGET_WH_OVERRIDE = None       # (W,H) or None to lock to first processed image

ALLOWED_EXTS = set(IMAGE_EXTS)
PRINT_UNREADABLE = True         # print files that could not be decoded
PRINT_SKIPPED_NO_HFW = True     # print files skipped due to missing HFW (if any)
# =========================

# Accept: "5.18um", "5.18 µm", "5,18 µm", "_5.18_um_", "5.18μm"
HFW_RE = re.compile(r"(?<!\d)(\d+[.,]?\d*)\s*[_\s-]*\s*(?:µ|μ|u)\s*m(?!\w)", re.IGNORECASE)

def _to_float(s: str) -> float:
    return float(s.replace(",", "."))

def parse_hfw_nm_from_name(name: str):
    """Return the horizontal field width in nm parsed from a file name (a micrometre value matched by HFW_RE), or None."""
    m = HFW_RE.search(name)
    if not m:
        return None
    return _to_float(m.group(1)) * 1_000.0  # µm -> nm

_HFW_META_RE = re.compile(r'HFW\s*=\s*([\d.]+[eE][+\-]?\d+|[\d.]+)')

def parse_hfw_nm_from_metadata(path: str):
    """Return the horizontal field width in nm from the TIFF metadata tag 34682 (value stored in m), or None if absent or unreadable."""
    try:
        from PIL import Image as _PILImage
        img = _PILImage.open(path)
        meta = img.tag_v2 if hasattr(img, 'tag_v2') else {}
        raw = meta.get(34682, "")
        if isinstance(raw, bytes):
            raw = raw.decode('utf-8', errors='replace')
        elif isinstance(raw, list):
            raw = "\n".join(str(x) for x in raw)
        m = _HFW_META_RE.search(raw)
        if m:
            return float(m.group(1)) * 1e9  # m -> nm
    except Exception:
        pass
    return None

def get_hfw_nm(path: str, name: str):
    """Try filename first, then FEI TIFF metadata."""
    hfw = parse_hfw_nm_from_name(name)
    if hfw is None:
        hfw = parse_hfw_nm_from_metadata(path)
    return hfw

def imread_anypath(path: str, flags=cv2.IMREAD_UNCHANGED):
    """
    Windows-safe image read for paths containing non-ASCII (e.g., 'µ').
    cv2.imread can fail; np.fromfile + cv2.imdecode usually works.
    """
    return imread_any(path, flags)

def crop_bottom(img_gray: np.ndarray, frac: float) -> np.ndarray:
    """Remove the bottom `frac` of the image height (SEM info bar); `frac <= 0` returns the image unchanged. 2-D array in, 2-D array out."""
    if frac <= 0.0:
        return img_gray
    h, w = img_gray.shape
    cut = int(round(h * (1.0 - frac)))
    cut = max(1, min(h, cut))
    return img_gray[:cut, :]

def resize_to_ppnm(img_gray: np.ndarray, ppnm_cur: float, ppnm_ref: float):
    """Rescale a 2-D image from `ppnm_cur` to `ppnm_ref` pixels per nm.

    Returns (resized image, scale factor). Scale factors within 1e-3 of 1 leave
    the image untouched; INTER_AREA is used to shrink and INTER_CUBIC to enlarge.
    """
    s = float(ppnm_ref / max(ppnm_cur, 1e-12))
    if abs(s - 1.0) < 1e-3:
        return img_gray, 1.0
    h, w = img_gray.shape
    new_w = max(8, int(round(w * s)))
    new_h = max(8, int(round(h * s)))
    out = cv2.resize(
        img_gray,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA if s < 1.0 else cv2.INTER_CUBIC
    )
    return out, s

def to_uint8_gray(img):
    """Convert any OpenCV image to 2-D uint8 gray (wrapper around common_io.to_gray_u8); None if unsupported."""
    return common_to_gray_u8(img)

def apply_clahe(img_gray: np.ndarray, clip_limit: float, tile_grid: int) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalization on a uint8 single-channel image.
    Removes large-scale brightness/shading variations while preserving fine edges."""
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit),
                            tileGridSize=(int(tile_grid), int(tile_grid)))
    return clahe.apply(img_gray)

def percentile_stretch_u8(img: np.ndarray, lo_pct: float = 0.5, hi_pct: float = 99.5) -> np.ndarray:
    """Linearly stretch the [lo_pct, hi_pct] percentile range of `img` to 0..255 and return uint8."""
    arr = img.astype(np.float32)
    lo, hi = np.percentile(arr, [float(lo_pct), float(hi_pct)])
    if hi <= lo:
        lo, hi = float(arr.min()), float(arr.max())
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.uint8)
    arr = (arr - lo) / (hi - lo)
    return np.clip(arr * 255.0, 0, 255).astype(np.uint8)

def flat_field_correct(img_gray: np.ndarray, sigma_px: float, strength: float) -> np.ndarray:
    """
    Mildly remove low-frequency illumination/shading before CLAHE.

    strength=0 keeps the original image; strength=1 uses the full correction.
    A large sigma preserves CNT-scale contrast and only estimates broad shading.
    """
    img_f = img_gray.astype(np.float32)
    sigma = max(1.0, float(sigma_px))
    bg = cv2.GaussianBlur(img_f, (0, 0), sigmaX=sigma, sigmaY=sigma)
    bg = np.maximum(bg, 1.0)
    target_bg = float(np.median(bg))
    corrected = img_f / bg * target_bg
    corrected = percentile_stretch_u8(corrected)
    alpha = float(np.clip(strength, 0.0, 1.0))
    if alpha < 1.0:
        corrected = cv2.addWeighted(img_gray, 1.0 - alpha, corrected, alpha, 0)
    return corrected

def infer_reference_ppnm_from_hfw(indir: str, window_um=(5.0, 6.0)):
    """Median pixels-per-nm of the images in `indir` whose HFW lies inside `window_um` (micrometres).

    HFW comes from the file name or TIFF metadata; ppnm = image width in px / HFW in nm.
    Falls back to all images with a known HFW, and returns None if there are none.
    """
    ppnms_all, ppnms_ref = [], []

    for f in sorted(glob.glob(os.path.join(indir, "*"))):
        ext = os.path.splitext(f)[1].lower()
        if ext and (ext not in ALLOWED_EXTS):
            continue

        name = os.path.basename(f)
        hfw_nm = get_hfw_nm(f, name)
        if hfw_nm is None:
            continue

        img = imread_anypath(f, cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        img = to_uint8_gray(img)
        if img is None:
            continue

        h, w = img.shape[:2]
        if w <= 0:
            continue

        ppnm = w / float(hfw_nm)
        ppnms_all.append(ppnm)

        m = HFW_RE.search(name)
        if m:
            try:
                hfw_um_val = _to_float(m.group(1))
                if window_um[0] <= hfw_um_val <= window_um[1]:
                    ppnms_ref.append(ppnm)
            except Exception:
                pass

    if ppnms_ref:
        return float(np.median(ppnms_ref))
    if ppnms_all:
        return float(np.median(ppnms_all))
    return None

def clean_dir(dirpath: str):
    """Delete the files (not sub-folders) directly inside `dirpath`; a missing folder is ignored."""
    if not os.path.isdir(dirpath):
        return
    for g in glob.glob(os.path.join(dirpath, "*")):
        try:
            if os.path.isfile(g):
                os.remove(g)
        except Exception:
            pass

def main():
    """Normalise a folder of raw SEM TIFFs to a common pixel scale and write `sem_full_NNNNN.tif` files.

    Steps per image: crop the info bar, optional CLAHE / flat-field correction,
    rescale to the reference pixels-per-nm. Options are listed with `--help`.
    """
    global INPUT_DIR_RAW, OUT_DIR_FULL, HFW_REF_UM_WINDOW, CLEAN_OUTPUT_DIR

    ap = argparse.ArgumentParser(description="Normalize SEM images to a common pixel scale.")
    ap.add_argument("--input",  default=INPUT_DIR_RAW,
                    help="Input directory of raw SEM TIFFs (default: Datasets/raw/sem/raw)")
    ap.add_argument("--output", default=OUT_DIR_FULL,
                    help="Output directory for corrected TIFFs (default: Datasets/raw/sem/corrected_2)")
    ap.add_argument("--hfw-ref", type=float, default=None,
                    help="Reference HFW in µm (e.g. 5.18). Sets window to ±20%% of this value. "
                         "Default: auto-infer from 5.0-6.0 µm group.")
    ap.add_argument("--no-clean", action="store_true",
                    help="Do not wipe the output directory before writing.")
    ap.add_argument("--clahe", action="store_true",
                    help="Apply CLAHE (local contrast equalization) before writing. "
                         "Useful to remove uneven illumination/shading across the SEM field.")
    ap.add_argument("--clahe-clip", type=float, default=2.0,
                    help="CLAHE clip limit (default: 2.0). Higher = stronger local contrast.")
    ap.add_argument("--clahe-grid", type=int, default=8,
                    help="CLAHE tile grid size NxN (default: 8). Larger = finer local correction.")
    ap.add_argument("--flat-field", action="store_true",
                    help="Apply broad illumination/background flattening before CLAHE.")
    ap.add_argument("--flat-field-sigma", type=float, default=96.0,
                    help="Gaussian sigma in pixels for broad shading estimate (default: 96).")
    ap.add_argument("--flat-field-strength", type=float, default=0.65,
                    help="Blend strength for flat-field correction, 0..1 (default: 0.65).")
    args = ap.parse_args()

    INPUT_DIR_RAW = args.input if os.path.isabs(args.input) else os.path.join(ROOT, args.input)
    OUT_DIR_FULL  = args.output if os.path.isabs(args.output) else os.path.join(ROOT, args.output)
    if args.hfw_ref is not None:
        HFW_REF_UM_WINDOW = (args.hfw_ref * 0.8, args.hfw_ref * 1.2)
    if args.no_clean:
        CLEAN_OUTPUT_DIR = False

    if not os.path.isdir(INPUT_DIR_RAW):
        raise FileNotFoundError(f"Input directory not found: {INPUT_DIR_RAW}")

    os.makedirs(OUT_DIR_FULL, exist_ok=True)
    if CLEAN_OUTPUT_DIR:
        clean_dir(OUT_DIR_FULL)

    # 1) determine reference px/nm
    if PPNM_REF_OVERRIDE is not None:
        ppnm_ref = float(PPNM_REF_OVERRIDE)
        print(f"[SemImagesProcessing] Using override ppnm_ref = {ppnm_ref:.6f} px/nm")
    elif ENABLE_SCALE_NORMALIZATION:
        ppnm_ref = infer_reference_ppnm_from_hfw(INPUT_DIR_RAW, window_um=HFW_REF_UM_WINDOW)
        if ppnm_ref is None:
            print("[SemImagesProcessing][WARN] No usable HFW tokens found; proceeding WITHOUT scale normalization.")
        else:
            a, b = HFW_REF_UM_WINDOW
            print(f"[SemImagesProcessing] Inferred ppnm_ref = {ppnm_ref:.6f} px/nm "
                  f"(from HFW {a:.2f}-{b:.2f} um group or median fallback)")
    else:
        ppnm_ref = None
        print("[SemImagesProcessing] Scale normalization DISABLED.")

    files = []
    for f in sorted(glob.glob(os.path.join(INPUT_DIR_RAW, "*"))):
        ext = os.path.splitext(f)[1].lower()
        if ext and (ext not in ALLOWED_EXTS):
            continue
        files.append(f)

    kept = 0
    scaled = 0
    no_hfw_kept = 0
    no_hfw_skipped = 0
    unreadable = 0

    unreadable_list = []
    skipped_no_hfw_list = []

    TARGET_WH = TARGET_WH_OVERRIDE  # (W,H)

    for f in files:
        name = os.path.basename(f)

        img = imread_anypath(f, cv2.IMREAD_UNCHANGED)
        if img is None:
            unreadable += 1
            unreadable_list.append(name)
            continue

        img = to_uint8_gray(img)
        if img is None:
            unreadable += 1
            unreadable_list.append(name)
            continue

        # scale normalize if possible/allowed
        if ENABLE_SCALE_NORMALIZATION and (ppnm_ref is not None):
            hfw_nm = get_hfw_nm(f, name)
            if hfw_nm is None:
                if not KEEP_FILES_WITHOUT_HFW:
                    no_hfw_skipped += 1
                    skipped_no_hfw_list.append(name)
                    continue
                no_hfw_kept += 1
            else:
                h, w = img.shape
                ppnm_cur = w / float(hfw_nm)
                img, s = resize_to_ppnm(img, ppnm_cur, ppnm_ref)
                if abs(s - 1.0) > 1e-3:
                    scaled += 1

        # crop footer AFTER scaling
        img = crop_bottom(img, CROP_BOTTOM_FRAC)

        # choose uniform target size
        if TARGET_WH is None:
            TARGET_WH = (img.shape[1], img.shape[0])  # (W,H)
            print(f"[SemImagesProcessing] Using uniform output size TARGET_WH = {TARGET_WH}")

        # enforce uniform size for downstream stacking
        if (img.shape[1], img.shape[0]) != TARGET_WH:
            img = cv2.resize(img, TARGET_WH, interpolation=cv2.INTER_AREA)

        # Broad shading first, then local contrast. This avoids asking CLAHE to
        # fix whole-field illumination while also sharpening CNT-scale contrast.
        if args.flat_field:
            img = flat_field_correct(img, args.flat_field_sigma, args.flat_field_strength)

        # optional CLAHE (local contrast equalization) -- applied last
        if args.clahe:
            img = apply_clahe(img, args.clahe_clip, args.clahe_grid)

        out_full = os.path.join(OUT_DIR_FULL, f"sem_full_{kept:05d}.tif")
        ok = cv2.imwrite(out_full, img)
        if not ok:
            unreadable += 1
            unreadable_list.append(name)
            continue

        kept += 1

    print(f"[SemImagesProcessing] Input:  {INPUT_DIR_RAW}")
    print(f"[SemImagesProcessing] Output: {OUT_DIR_FULL}")
    flat_str = (f"flat-field(sigma={args.flat_field_sigma},strength={args.flat_field_strength})"
                if args.flat_field else "flat-field:OFF")
    clahe_str = f"clahe(clip={args.clahe_clip},grid={args.clahe_grid})" if args.clahe else "clahe:OFF"
    print(f"[SemImagesProcessing] Wrote {kept} TIFFs | scaled:{scaled} | no-HFW kept:{no_hfw_kept} | "
          f"no-HFW skipped:{no_hfw_skipped} | unreadable:{unreadable} | {flat_str} | {clahe_str}")

    if PRINT_UNREADABLE and unreadable_list:
        print("[SemImagesProcessing][UNREADABLE] cv2.imdecode failed for:")
        for n in unreadable_list[:50]:
            print("  -", n)
        if len(unreadable_list) > 50:
            print(f"  ... (+{len(unreadable_list)-50} more)")

    if PRINT_SKIPPED_NO_HFW and skipped_no_hfw_list:
        print("[SemImagesProcessing][SKIPPED_NO_HFW] Missing HFW token:")
        for n in skipped_no_hfw_list[:50]:
            print("  -", n)
        if len(skipped_no_hfw_list) > 50:
            print(f"  ... (+{len(skipped_no_hfw_list)-50} more)")

    if kept == 0:
        print("[SemImagesProcessing][WARN] No outputs written. Check input path and file formats.")

if __name__ == "__main__":
    main()
