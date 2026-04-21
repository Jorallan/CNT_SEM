"""
Hard-coded B → A inference (masks → SEM) with automatic loader selection:

- .keras          -> CycleGAN_Inf_keras.py
- .weights.h5/.h5 -> CycleGAN_Inf_h5.py

All three scripts live in:
  C:\\Repos\\CNT_SEM\\CycleGAN\\h5
"""

import os
import sys
import glob
import cv2
import numpy as np

os.environ.setdefault("KERAS_BACKEND", "torch")

# CNT_SEM is the working directory for these runs.
CNT_SEM_ROOT = os.getcwd()
CYCLEGAN_ROOT = os.path.join(CNT_SEM_ROOT, "CycleGAN")
SCRIPT_DIR = os.path.join(CYCLEGAN_ROOT, "h5")

# Ensure sibling imports work
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


# -------------------------------------------------------------------------
# HARD-CODE YOUR PATHS HERE
# -------------------------------------------------------------------------
MASK_DIR = os.path.join(
    CNT_SEM_ROOT,
    "Datasets", "raw", "masks", "unet_orientation_7", "merge_full"
)

OUT_DIR = os.path.join(
    CNT_SEM_ROOT,
    "Datasets", "processed", "cyclegan", "Synthetic SEM", "2026-03-03_23-47-38tt"
)

MODEL_PATH = os.path.join(
    CYCLEGAN_ROOT, "Models", "2026-03-03_23-47-38", "final.weights.h5"
)


def _select_infer_fn(model_path: str):
    lp = model_path.lower()
    if lp.endswith(".keras"):
        keras_dir = os.path.join(CYCLEGAN_ROOT, "keras")
        if keras_dir not in sys.path:
            sys.path.insert(0, keras_dir)
        from CycleGAN_Inference import cyclegan_infer_folder
        return cyclegan_infer_folder
    if lp.endswith(".weights.h5") or lp.endswith(".h5"):
        from CycleGAN_Inf_h5 import cyclegan_infer_folder
        return cyclegan_infer_folder
    raise ValueError(f"Unsupported MODEL_PATH extension: {model_path}")


def write_readme_with_model_config(out_dir: str, model_path: str):
    os.makedirs(out_dir, exist_ok=True)
    readme_path = os.path.join(out_dir, "readme.txt")

    model_abs = os.path.abspath(model_path)
    model_dir = os.path.dirname(model_abs)
    cfg_path = os.path.join(model_dir, "config.yaml")

    if os.path.isfile(cfg_path):
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg_text = f.read()
        except Exception as e:
            cfg_text = f"<<FAILED TO READ config.yaml: {e}>>"
    else:
        cfg_text = "<<config.yaml not found next to checkpoint>>"

    with open(readme_path, "w", encoding="utf-8") as f:
        f.write("CycleGAN B→A inference run\n")
        f.write("========================================\n\n")
        f.write("Model path (absolute):\n")
        f.write(f"{model_abs}\n\n")
        f.write("config.yaml (from model folder):\n")
        f.write("--------------------------------------------------\n")
        f.write(cfg_text)
        if cfg_text and not cfg_text.endswith("\n"):
            f.write("\n")
        f.write("--------------------------------------------------\n")


# ---- postproc knobs ----
POST_BG_MIN = 30
POST_BG_MAX = 130
POST_BG_STRENGTH = 0.65
POST_DILATE_PIX = 2
POST_BLUR_SIGMA = 3.0
POST_BG_NOISE_SIGMA = 0.25
POST_BG_SMOOTH_SIGMA = 40.0
OVERLAY_ALPHA = 0.35


def _find_mask_for_stem(mask_dir: str, stem: str):
    exts = [".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp"]
    for ext in exts:
        p = os.path.join(mask_dir, stem + ext)
        if os.path.isfile(p):
            return p
    hits = glob.glob(os.path.join(mask_dir, stem + ".*"))
    return hits[0] if hits else None


def _read_grayscale_any(path: str) -> np.ndarray | None:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def _make_soft_alpha_from_mask(mask_u8: np.ndarray, out_hw: tuple[int, int], dilate_pix: int, blur_sigma: float) -> np.ndarray:
    H, W = out_hw
    m = mask_u8
    if m.shape[:2] != (H, W):
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)

    mb = (m > 0).astype(np.uint8) * 255

    if dilate_pix > 0:
        k = 2 * int(dilate_pix) + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mb = cv2.dilate(mb, kernel, iterations=1)

    if blur_sigma > 0:
        mb = cv2.GaussianBlur(mb, (0, 0), sigmaX=float(blur_sigma), sigmaY=float(blur_sigma))

    alpha = mb.astype(np.float32) / 255.0
    return np.clip(alpha, 0.0, 1.0)


def _make_bg_field(H: int, W: int, bg_min: int, bg_max: int, noise_sigma_rel: float, smooth_sigma: float) -> np.ndarray:
    bg_min = int(np.clip(bg_min, 0, 255))
    bg_max = int(np.clip(bg_max, 0, 255))
    if bg_max < bg_min:
        bg_min, bg_max = bg_max, bg_min

    center = 0.5 * (bg_min + bg_max)
    half_range = 0.5 * (bg_max - bg_min)

    rnd = np.random.randn(H, W).astype(np.float32)
    if smooth_sigma and smooth_sigma > 0:
        rnd = cv2.GaussianBlur(rnd, (0, 0), sigmaX=float(smooth_sigma), sigmaY=float(smooth_sigma))

    std = float(rnd.std())
    if std < 1e-6:
        std = 1.0
    rnd /= std

    amp = float(np.clip(noise_sigma_rel, 0.0, 1.0)) * half_range
    bg = center + amp * rnd
    bg = np.clip(bg, bg_min, bg_max).astype(np.float32)
    return bg


def _apply_soft_background_wash(sem_u8: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    H, W = sem_u8.shape[:2]
    sem_f = sem_u8.astype(np.float32)

    bg_field = _make_bg_field(
        H, W,
        bg_min=POST_BG_MIN,
        bg_max=POST_BG_MAX,
        noise_sigma_rel=POST_BG_NOISE_SIGMA,
        smooth_sigma=POST_BG_SMOOTH_SIGMA,
    )

    s = float(np.clip(POST_BG_STRENGTH, 0.0, 1.0))
    w = (1.0 - alpha) * s

    out = sem_f * (1.0 - w) + bg_field * w
    return np.clip(out, 0, 255).astype(np.uint8)


def _overlay_mask_on_sem_gray(sem_gray: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
    H, W = sem_gray.shape[:2]
    if mask_u8.shape[:2] != (H, W):
        mask_u8 = cv2.resize(mask_u8, (W, H), interpolation=cv2.INTER_NEAREST)

    mf = mask_u8.astype(np.float32)
    if mf.max() > 1.5:
        mf /= 255.0
    mf = np.clip(mf, 0.0, 1.0)

    sem_bgr = cv2.cvtColor(sem_gray, cv2.COLOR_GRAY2BGR).astype(np.float32)
    red = np.zeros_like(sem_bgr, dtype=np.float32)
    red[..., 2] = 255.0

    a = (float(OVERLAY_ALPHA) * mf).astype(np.float32)
    a3 = np.dstack([a, a, a])

    out = sem_bgr * (1.0 - a3) + red * a3
    return np.clip(out, 0, 255).astype(np.uint8)


def postproc_and_overlays(mask_dir: str, out_dir: str):
    post_dir = os.path.join(out_dir, "postproc")
    overlay_dir = os.path.join(out_dir, "overlay")
    os.makedirs(post_dir, exist_ok=True)
    os.makedirs(overlay_dir, exist_ok=True)

    gen_paths = []
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff", "*.bmp"):
        gen_paths.extend(glob.glob(os.path.join(out_dir, ext)))

    if not gen_paths:
        print("WARNING: No generated images found in OUT_DIR to post-process.")
        return

    n_ok, n_skip = 0, 0
    for gen_path in sorted(gen_paths):
        stem = os.path.splitext(os.path.basename(gen_path))[0]
        mask_path = _find_mask_for_stem(mask_dir, stem)
        if mask_path is None:
            n_skip += 1
            continue

        sem = _read_grayscale_any(gen_path)
        mask = _read_grayscale_any(mask_path)
        if sem is None or mask is None:
            n_skip += 1
            continue

        alpha = _make_soft_alpha_from_mask(mask, sem.shape[:2], POST_DILATE_PIX, POST_BLUR_SIGMA)
        sem_pp = _apply_soft_background_wash(sem, alpha)

        pp_path = os.path.join(post_dir, stem + ".png")
        cv2.imwrite(pp_path, sem_pp)

        ov = _overlay_mask_on_sem_gray(sem_pp, mask)
        ov_path = os.path.join(overlay_dir, stem + "_overlay.png")
        cv2.imwrite(ov_path, ov)

        n_ok += 1

    print(f"Post-proc done: {n_ok} written, {n_skip} skipped (no match/read error).")
    print("Postprocessed SEMs saved to:", post_dir)
    print("Overlays saved to:", overlay_dir)


def main():
    print("MASK_DIR   :", MASK_DIR)
    print("OUT_DIR    :", OUT_DIR)
    print("MODEL_PATH :", MODEL_PATH)

    os.makedirs(OUT_DIR, exist_ok=True)
    write_readme_with_model_config(OUT_DIR, MODEL_PATH)

    infer_fn = _select_infer_fn(MODEL_PATH)

    infer_fn(
        files=MASK_DIR,
        output_directory=OUT_DIR,
        source_domain="B",      # B → A
        model_path=MODEL_PATH,
        tile_images=True,
        min_overlap=0.50,
        use_gpu=True,
        invert_images=False,
    )

    postproc_and_overlays(MASK_DIR, OUT_DIR)
    print("DONE.")


if __name__ == "__main__":
    main()