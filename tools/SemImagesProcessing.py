#!/usr/bin/env python
"""
SemImagesProcessing.py

Normalize SEM images to a common pixel scale using HFW parsed from filenames.

Reads raw SEMs from:
  C:\Repos\CNT_SEM\Datasets\raw\sem\raw

Writes full-resolution normalized TIFFs to:
  C:\Repos\CNT_SEM\Datasets\raw\sem\corrected

Key fix vs typical OpenCV scripts:
- Robust Windows path reading for filenames containing non-ASCII (e.g., "µ")
  via np.fromfile + cv2.imdecode (cv2.imread often fails for such paths).
"""

import os
import re
import glob
import numpy as np
import cv2

# ========= layout =========
ROOT = r"C:\Repos\CNT_SEM"
INPUT_DIR_RAW = os.path.join(ROOT, r"Datasets\raw\sem\raw_2")
OUT_DIR_FULL  = os.path.join(ROOT, r"Datasets\raw\sem\corrected_2")
# =========================

# ========= knobs =========
ENABLE_SCALE_NORMALIZATION = True
HFW_REF_UM_WINDOW = (5.0, 6.0)
PPNM_REF_OVERRIDE = None

KEEP_FILES_WITHOUT_HFW = True   # if False: skip images missing HFW token
CROP_BOTTOM_FRAC = 0.06
CLEAN_OUTPUT_DIR = True

TARGET_WH_OVERRIDE = None       # (W,H) or None to lock to first processed image

ALLOWED_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}
PRINT_UNREADABLE = True         # print files that could not be decoded
PRINT_SKIPPED_NO_HFW = True     # print files skipped due to missing HFW (if any)
# =========================

# Accept: "5.18um", "5.18 µm", "5,18 µm", "_5.18_um_", "5.18μm"
HFW_RE = re.compile(r"(?<!\d)(\d+[.,]?\d*)\s*[_\s-]*\s*(?:µ|μ|u)\s*m(?!\w)", re.IGNORECASE)

def _to_float(s: str) -> float:
    return float(s.replace(",", "."))

def parse_hfw_nm_from_name(name: str):
    m = HFW_RE.search(name)
    if not m:
        return None
    return _to_float(m.group(1)) * 1_000.0  # µm -> nm

def imread_anypath(path: str, flags=cv2.IMREAD_UNCHANGED):
    """
    Windows-safe image read for paths containing non-ASCII (e.g., 'µ').
    cv2.imread can fail; np.fromfile + cv2.imdecode usually works.
    """
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        img = cv2.imdecode(data, flags)
        return img
    except Exception:
        return None

def crop_bottom(img_gray: np.ndarray, frac: float) -> np.ndarray:
    if frac <= 0.0:
        return img_gray
    h, w = img_gray.shape
    cut = int(round(h * (1.0 - frac)))
    cut = max(1, min(h, cut))
    return img_gray[:cut, :]

def resize_to_ppnm(img_gray: np.ndarray, ppnm_cur: float, ppnm_ref: float):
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
    if img is None:
        return None

    if img.ndim == 3:
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if img.dtype == np.uint8:
        return img

    if img.dtype == np.uint16:
        lo, hi = np.percentile(img, [0.5, 99.5])
        if hi <= lo:
            lo, hi = float(img.min()), float(img.max())
        return np.clip((img - lo) * (255.0 / max(hi - lo, 1.0)), 0, 255).astype(np.uint8)

    arr = img.astype(np.float32)
    lo, hi = np.percentile(arr, [0.5, 99.5])
    if hi <= lo:
        lo, hi = float(arr.min()), float(arr.max())
    return np.clip((arr - lo) * (255.0 / max(hi - lo, 1.0)), 0, 255).astype(np.uint8)

def infer_reference_ppnm_from_hfw(indir: str, window_um=(5.0, 6.0)):
    ppnms_all, ppnms_ref = [], []

    for f in sorted(glob.glob(os.path.join(indir, "*"))):
        ext = os.path.splitext(f)[1].lower()
        if ext and (ext not in ALLOWED_EXTS):
            continue

        name = os.path.basename(f)
        hfw_nm = parse_hfw_nm_from_name(name)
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
    if not os.path.isdir(dirpath):
        return
    for g in glob.glob(os.path.join(dirpath, "*")):
        try:
            if os.path.isfile(g):
                os.remove(g)
        except Exception:
            pass

def main():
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
                  f"(from HFW {a:.2f}–{b:.2f} µm group or median fallback)")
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
            hfw_nm = parse_hfw_nm_from_name(name)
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

        out_full = os.path.join(OUT_DIR_FULL, f"sem_full_{kept:05d}.tif")
        ok = cv2.imwrite(out_full, img)
        if not ok:
            unreadable += 1
            unreadable_list.append(name)
            continue

        kept += 1

    print(f"[SemImagesProcessing] Input:  {INPUT_DIR_RAW}")
    print(f"[SemImagesProcessing] Output: {OUT_DIR_FULL}")
    print(f"[SemImagesProcessing] Wrote {kept} TIFFs | scaled:{scaled} | no-HFW kept:{no_hfw_kept} | "
          f"no-HFW skipped:{no_hfw_skipped} | unreadable:{unreadable}")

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