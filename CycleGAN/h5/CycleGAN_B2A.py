"""
B → A inference (masks → synthetic SEM) with automatic loader selection:

- .keras          -> CycleGAN/keras/CycleGAN_Inference.py
- .weights.h5/.h5 -> CycleGAN_Inf_h5.py

Run from the CNT_SEM repo root, e.g.

    python CycleGAN/h5/CycleGAN_B2A.py \\
        --mask-dir  Datasets/raw/masks/1p66micron_cal/merge_full \\
        --out-dir   Datasets/nn_UNet_training/1p66_cal/sem \\
        --model     CycleGAN/Models/<run>/final.weights.h5

Paths may be absolute or relative to the repo root. With no --model, the
newest checkpoint under CycleGAN/Models is used.
"""

import argparse
import os
import re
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
# Defaults (repo-relative; override on the command line)
# -------------------------------------------------------------------------
MASK_DIR = os.path.join("Datasets", "raw", "masks", "1p66micron_cal", "merge_full")
OUT_DIR = os.path.join("Datasets", "nn_UNet_training", "1p66_cal", "sem")
MODEL_PATH = None  # None -> newest checkpoint under CycleGAN/Models


def _abs_from_root(p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(CNT_SEM_ROOT, p)


def _best_ckpt_in_run(run: str):
    """Lowest-scoring TopKCheckpoint file in a run, or None.

    TopKCheckpoint names files ckpt_epoch-NNNN_ckptscore-X.XXXXXX.weights.h5,
    where the score is KID + 0.5 * spectral distance and LOWER IS BETTER. The
    last epoch is often not the best one, so defaulting to final.weights.h5
    can give a measurably worse generator.
    """
    best, best_score = None, float("inf")
    for p in glob.glob(os.path.join(run, "ckpt_epoch-*_ckptscore-*.weights.h5")):
        m = re.search(r"ckptscore-([0-9.]+)\.weights\.h5$", os.path.basename(p))
        if not m:
            continue
        try:
            score = float(m.group(1))
        except ValueError:
            continue
        if score < best_score:
            best, best_score = p, score
    return best, best_score


def _newest_model() -> str:
    runs = sorted(
        d for d in glob.glob(os.path.join(CYCLEGAN_ROOT, "Models", "*"))
        if os.path.isdir(d)
    )
    for run in reversed(runs):
        best, score = _best_ckpt_in_run(run)
        if best:
            print(f"[model] best top-k checkpoint (ckpt_score={score:.6f}): {os.path.basename(best)}")
            return best
        for name in ("final.weights.h5", "model.weights.h5", "latest.weights.h5"):
            cand = os.path.join(run, name)
            if os.path.isfile(cand):
                print(f"[model] no top-k checkpoints; falling back to {name}")
                return cand
    raise FileNotFoundError(
        f"No CycleGAN checkpoint found under {os.path.join(CYCLEGAN_ROOT, 'Models')}"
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
    """Write readme.txt into `out_dir` with the checkpoint path and the config.yaml found next to it."""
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
    """Post-process the generated SEM images in `out_dir` using the masks in `mask_dir`.

    Writes `postproc/<stem>.png` (soft background wash outside the dilated mask)
    and `overlay/<stem>_overlay.png` (mask outline on the SEM). Images without a
    matching mask are skipped.
    """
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


def parse_args():
    """Parse the command line (--mask-dir, --out-dir, --model, --min-overlap, --cpu, --no-postproc)."""
    ap = argparse.ArgumentParser(
        description="CycleGAN B->A inference: binary masks -> synthetic SEM.")
    ap.add_argument("--mask-dir", default=MASK_DIR,
                    help="Folder of binary mask images (repo-relative or absolute)")
    ap.add_argument("--out-dir", default=OUT_DIR,
                    help="Output folder for the generated SEM images")
    ap.add_argument("--model", default=MODEL_PATH,
                    help="Checkpoint (.weights.h5/.h5/.keras). Default: newest under CycleGAN/Models")
    ap.add_argument("--min-overlap", type=float, default=0.0,
                    help="Tile overlap fraction during inference. Default 0: the "
                         "1024x1536 masks are exactly 2x3 tiles of 512, so there is "
                         "nothing to blend. At 0.5 every interior pixel was the "
                         "Hanning-weighted mean of 4 independently generated tiles, "
                         "which low-passes exactly the texture nnU-Net needs.")
    ap.add_argument("--cpu", action="store_true", help="Force CPU inference")
    ap.add_argument("--no-postproc", action="store_true",
                    help="Skip the background wash / overlay pass")
    return ap.parse_args()


def main():
    """Generate synthetic SEM from masks (B -> A) with a trained checkpoint, then optionally post-process and write overlays."""
    args = parse_args()

    mask_dir = _abs_from_root(args.mask_dir)
    out_dir = _abs_from_root(args.out_dir)
    model_path = _abs_from_root(args.model) if args.model else _newest_model()

    if not os.path.isdir(mask_dir):
        raise FileNotFoundError(f"MASK_DIR does not exist: {mask_dir}")
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"MODEL_PATH does not exist: {model_path}")

    print("MASK_DIR   :", mask_dir)
    print("OUT_DIR    :", out_dir)
    print("MODEL_PATH :", model_path)

    os.makedirs(out_dir, exist_ok=True)
    write_readme_with_model_config(out_dir, model_path)

    infer_fn = _select_infer_fn(model_path)

    infer_fn(
        files=mask_dir,
        output_directory=out_dir,
        source_domain="B",      # B → A
        model_path=model_path,
        tile_images=True,
        min_overlap=float(args.min_overlap),
        use_gpu=not args.cpu,
        invert_images=False,
    )

    if not args.no_postproc:
        postproc_and_overlays(mask_dir, out_dir)
    print("DONE.")


if __name__ == "__main__":
    main()