# .\.venv_sem\Scripts\activate
try:
    import torch
    torch.set_float32_matmul_precision('medium')
    from keras import mixed_precision
    # mixed_precision.set_global_policy('mixed_float16')  # enable later if needed
    print("Using float32 (no Keras mixed precision).")

    # optional: force CUDA context creation to avoid cuBLAS warning
    if torch.cuda.is_available():
        _ = torch.zeros(1, device="cuda")
        del _
except Exception:
    print("Mixed precision not enabled (safe to ignore).")


import os
import sys
os.environ["KERAS_BACKEND"] = "torch"  # Use pytorch backend via Keras

from datetime import datetime
import multiprocessing as mp
import glob, shutil, random, math
import yaml
from types import SimpleNamespace

import CycleGAN
import HelperFunctions

try:
    import UNet_Segmentation
except ImportError:
    UNet_Segmentation = None


# =========================
# PATH SETUP (PORTABLE)
# =========================
REPO_ROOT = os.getcwd()                                # CNT_SEM working directory
CYCLEGAN_ROOT = os.path.join(REPO_ROOT, "CycleGAN")
ROOT_DIR = CYCLEGAN_ROOT
SCRIPT_DIR = os.path.join(CYCLEGAN_ROOT, "keras")
WGAN_DIR = os.path.join(REPO_ROOT, "WGAN")

for p in (REPO_ROOT, WGAN_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

# Path to the active config file (for archiving into model dirs)
CONFIG_PATH = os.path.join(SCRIPT_DIR, "config.yaml")

def _split_quota(total):
    """
    Split `total` into (input_mask_quota, wgan_quota) as evenly as possible.
    If total is odd, input gets the extra one.
    """
    total = int(total)
    if total <= 0:
        return 0, 0
    wgan = total // 2
    input_q = total - wgan
    return input_q, wgan

def load_config(cfg_name="config.yaml"):
    cfg_path = os.path.join(SCRIPT_DIR, cfg_name)
    with open(cfg_path, "r") as f:
        return yaml.safe_load(f) or {}


CFG = load_config()

# Raw dict (for path joins)
P = CFG["paths"]

# Section objects for nicer access
pipeline_cfg = SimpleNamespace(**CFG["pipeline"])
modes_cfg    = SimpleNamespace(**CFG["modes"])
tiling_cfg   = SimpleNamespace(**CFG["tiling"])
PURGE_SEM_TILES = getattr(tiling_cfg, "purge_sem_tiles", False)
seg_cfg      = SimpleNamespace(**CFG["segmentation"])
gpu_cfg      = SimpleNamespace(**CFG["gpu"])
wgan_cfg     = SimpleNamespace(**CFG["wgan"])

# CycleGAN config: make a copy and inject defaults
cyc_cfg = CFG["cyclegan"].copy()
cyc_cfg.setdefault("num_simulated_masks", 5)
cyc_cfg.setdefault("use_limiter", True)
cyc_cfg.setdefault("max_full_b2a", None)
cyc_cfg.setdefault("max_full_a2b", None)
cyc_cfg.setdefault("run_full_b2a", True)  # controls full-size B->A in step 4

# NEW: callback-related knobs (safe defaults)
cyc_cfg.setdefault("cyclegan_early_stop", 0)
cyc_cfg.setdefault("cyclegan_topk_k", 10)

cyc = SimpleNamespace(**cyc_cfg)
cyc_cfg.setdefault("cyclegan_reset_input_images", False)


# UNet-binary config: copy + add inference knobs (with safe defaults)
unet_cfg = CFG["unet_binary"].copy()
unet_cfg.setdefault("max_train_samples", None)
unet_cfg.setdefault("inference_use_gpu", False)
unet_cfg.setdefault("inference_threshold", -1)
unet_cfg.setdefault("inference_watershed_lines", True)
unet_cfg.setdefault("inference_min_distance", 9)
unet_cfg.setdefault("inference_min_overlap", 2)
unet_cfg.setdefault("inference_manage_overlap_mode", 2)
unet_cfg.setdefault("inference_max_images", None)
unet_cfg.setdefault("preview_every_n_epochs", 1)
unet_cfg.setdefault("num_preview_images", 3)
unet_cfg.setdefault("early_stop_patience", 0)   # UNet early-stop
unet = SimpleNamespace(**unet_cfg)


# ---- Base dataset root ----
DATA_ROOT = os.path.join(REPO_ROOT, P["data_root"])

# ---- Annotator runs (intermediate) ----
ANNOTATOR_ROOT = os.path.join(DATA_ROOT, P.get("annotator_root", "interm/annotator"))

# ---- Intermediates ----
SEM_TILES_DIR      = os.path.join(DATA_ROOT, P["sem_tiles"])
MASKS_TILED_BW_DIR = os.path.join(DATA_ROOT, P["mask_tiles_bw"])

# ---- Raw inputs ----
INPUT_DIR_IMAGES   = os.path.join(DATA_ROOT, P["raw_sem"])
INPUT_DIR_MASKS_BW = os.path.join(DATA_ROOT, P["raw_masks_bw"])

# ---- WGAN ----
# Training input root: WGAN will look for Annotate_*/masks_cnt under this.
WGAN_INPUT_DIR = os.path.join(DATA_ROOT, P["wgan_input_root"])
# Flat folder that will actually contain the training images for WGAN
WGAN_TRAIN_DIR = os.path.join(DATA_ROOT, "interm", "masks", "wgan_train")
# Where WGAN will dump preview images (config is relative to REPO_ROOT)
WGAN_OUTPUT_DIR = os.path.join(REPO_ROOT, P["wgan_previews"])
# Where WGAN-generated masks are staged for the pipeline
WGAN_GENERATED_DIR = os.path.join(DATA_ROOT, P["wgan_generated_masks"])

# ---- CycleGAN internal folders ----
CYC_DATA_DIR = os.path.join(REPO_ROOT, P["cyclegan_data"])
TRAINA_DIR   = os.path.join(REPO_ROOT, P["trainA"])
TESTA_DIR    = os.path.join(REPO_ROOT, P["testA"])
TRAINB_DIR   = os.path.join(REPO_ROOT, P["trainB"])
TESTB_DIR    = os.path.join(REPO_ROOT, P["testB"])

# ---- Processed outputs ----
CYC_PROCESSED_DIR      = os.path.join(DATA_ROOT, P["cyclegan_processed"])
SYNTH_SEM_DIR          = os.path.join(DATA_ROOT, P["synth_sem_tiles"])
SYNTH_SEM_FULL_DIR     = os.path.join(DATA_ROOT, P["synth_sem_full"])
OUTPUT_DIR_UNET_BINARY = os.path.join(DATA_ROOT, P["unet_binary_out"])
CYC_REAL_MASKS_RAW_DIR = os.path.join(DATA_ROOT, P["cyclegan_mask_out"])


# =========================
# PIPELINE SWITCHES (from config)
# =========================
USE_WGAN        = bool(pipeline_cfg.use_wgan)
USE_INPUT_MASKS = bool(pipeline_cfg.use_input_masks)
RUN_CYCLEGAN    = bool(pipeline_cfg.run_cyclegan)
RUN_UNET_BINARY = bool(pipeline_cfg.run_unet_binary)

# TRAINING MODES
CYCLEGAN_TRAIN_MODE     = modes_cfg.cyclegan_train_mode        # "fresh" or "resume"
CYCLEGAN_RESUME_RUN_DIR = modes_cfg.cyclegan_resume_run_dir
CYCLEGAN_RESUME_CKPT    = modes_cfg.cyclegan_resume_ckpt

UNET_BINARY_TRAIN_MODE  = modes_cfg.unet_binary_train_mode     # "fresh" or "resume"
UNET_BINARY_RESUME_CKPT = modes_cfg.unet_binary_resume_ckpt


# =========================
# General Setup (tiling, segmentation)
# =========================
# tile_size is [H, W] in config
TILE_SIZE_H, TILE_SIZE_W = tiling_cfg.tile_size
RUN_INFERENCE_ON_WHOLE_IMAGE = bool(tiling_cfg.run_inference_on_whole_image)
DARK_BACKGROUND = bool(tiling_cfg.dark_background)

SKIP_REAL_SEM_SEGMENTATION = bool(seg_cfg.skip_real_sem_segmentation)


# =========================
# GPU / memory
# =========================
USE_GPUS_NO = gpu_cfg.use_gpus_no  # list, e.g. [0] or [0,1]
USE_GPU_FOR_WHOLE_IMAGE_INFERENCE = bool(gpu_cfg.use_gpu_for_whole_image_inference)
ALLOW_MEMORY_GROWTH = bool(gpu_cfg.allow_memory_growth)

use_gpu_for_inference = (
    (not RUN_INFERENCE_ON_WHOLE_IMAGE)
    or (USE_GPU_FOR_WHOLE_IMAGE_INFERENCE and RUN_INFERENCE_ON_WHOLE_IMAGE)
)

if not isinstance(USE_GPUS_NO, (list, tuple)):
    USE_GPUS_NO = (USE_GPUS_NO,)


# =========================
# Training knobs (from config)
# =========================
# WGAN only – CycleGAN + UNet knobs are taken directly from `cyc` and `unet`
WGAN_BATCH_SIZE      = wgan_cfg.batch_size
WGAN_EPOCHS          = wgan_cfg.epochs
MAX_PARTICLE_OVERLAP = wgan_cfg.max_particle_overlap


# =========================
# Helpers
# =========================
def _copy_config_to_run_dir(models_root, cfg_path=CONFIG_PATH):
    """
    Copy config.yaml into the *latest run subfolder* of models_root.

    Expected layout (example):
        models_root = .../CycleGAN/Models
        run dirs  = .../CycleGAN/Models/2025-12-04_18-35-44, ...

    If no subdirs exist yet, do nothing.
    """
    if not cfg_path or not os.path.isfile(cfg_path):
        return

    if not os.path.isdir(models_root):
        return

    try:
        subdirs = [
            os.path.join(models_root, d)
            for d in os.listdir(models_root)
            if os.path.isdir(os.path.join(models_root, d))
        ]
        if not subdirs:
            return

        # Pick the most recently modified run dir
        target_dir = max(subdirs, key=os.path.getmtime)
        os.makedirs(target_dir, exist_ok=True)

        dst = os.path.join(target_dir, os.path.basename(cfg_path))
        shutil.copy2(cfg_path, dst)
        print(f"[config-archive] Copied {cfg_path} -> {dst}")
    except Exception as e:
        print(f"[config-archive] WARNING: could not copy config to run dir under {models_root}: {e}")


def _start_config_watcher(models_root, cfg_path=CONFIG_PATH,
                          poll_seconds=2.0, max_wait_seconds=3600):
    """
    In a background thread, wait for a run subfolder to appear under models_root,
    then drop config.yaml into that run directory.

    This way, even if training is interrupted mid-run, as long as the run folder
    is created, the config gets archived.
    """
    import threading, time

    if not isinstance(models_root, str) or not models_root:
        return

    def _worker():
        deadline = time.time() + max_wait_seconds
        already_copied = False

        while time.time() < deadline and not already_copied:
            try:
                if os.path.isdir(models_root):
                    subdirs = [
                        os.path.join(models_root, d)
                        for d in os.listdir(models_root)
                        if os.path.isdir(os.path.join(models_root, d))
                    ]
                    if subdirs:
                        _copy_config_to_run_dir(models_root, cfg_path)
                        already_copied = True
                        break
            except Exception as e:
                print(f"[config-archive watcher] WARNING: {e}")
            time.sleep(poll_seconds)

    t = threading.Thread(target=_worker, daemon=True)
    t.start()


def _attach_config_to_model(model_obj):
    """
    Inspect the model object for a base 'models/output/checkpoint' directory
    and start a watcher that will copy config.yaml into the next run dir.
    """
    candidate_attrs = [
        "model_dir",
        "models_dir",
        "checkpoint_dir",
        "checkpoints_dir",
        "output_dir",
        "log_dir",
        "save_dir",
    ]
    for name in candidate_attrs:
        d = getattr(model_obj, name, None)
        if isinstance(d, str) and d:
            _start_config_watcher(d)
            break


def _clear_and_copy(src_dir, dst_dir):
    """Clear dst_dir and copy all files from src_dir."""
    os.makedirs(dst_dir, exist_ok=True)
    for f in glob.glob(os.path.join(dst_dir, "*")):
        os.remove(f)
    for f in glob.glob(os.path.join(src_dir, "*")):
        shutil.copy2(f, os.path.join(dst_dir, os.path.basename(f)))

def collect_annotator_masks_cnt():
    """
    Collect all masks from:
      Datasets/interm/annotator/Annotate_*/masks_cnt/*
    Returns sorted list of paths (deduplicated).
    """
    patterns = [
        os.path.join(ANNOTATOR_ROOT, "Annotate_*", "masks_cnt", "*.png"),
        os.path.join(ANNOTATOR_ROOT, "Annotate_*", "masks_cnt", "*.tif"),
        os.path.join(ANNOTATOR_ROOT, "Annotate_*", "masks_cnt", "*.tiff"),
        os.path.join(ANNOTATOR_ROOT, "Annotate_*", "masks_cnt", "*.jpg"),
        os.path.join(ANNOTATOR_ROOT, "Annotate_*", "masks_cnt", "*.jpeg"),
    ]
    files = []
    for pat in patterns:
        files.extend(glob.glob(pat))
    # Deduplicate + sort
    return sorted(set(files))

def prepare_wgan_train_dir():
    """
    Collect all masks from Annotate_*/masks_cnt into a flat folder
    that WGAN can train on.
    """
    os.makedirs(WGAN_TRAIN_DIR, exist_ok=True)
    # Clear any old files
    for f in glob.glob(os.path.join(WGAN_TRAIN_DIR, "*")):
        os.remove(f)

    src_masks = collect_annotator_masks_cnt()
    if not src_masks:
        raise RuntimeError(
            f"[WGAN] No masks found under {ANNOTATOR_ROOT}/Annotate_*/masks_cnt; "
            f"cannot prepare WGAN training set."
        )

    for src in src_masks:
        shutil.copy2(src, os.path.join(WGAN_TRAIN_DIR, os.path.basename(src)))

    print(f"[WGAN] Prepared train dir with {len(src_masks)} masks -> {WGAN_TRAIN_DIR}")


def trim_train_sets():
    """
    Physically cap trainA and trainB to at most cyc.num_simulated_masks tiles.
    This directly limits CycleGAN steps_per_epoch via dataset size.
    """
    max_tiles = cyc.num_simulated_masks
    for d in [TRAINA_DIR, TRAINB_DIR]:
        if not os.path.isdir(d):
            continue
        files = sorted(glob.glob(os.path.join(d, "*")))
        if len(files) <= max_tiles:
            print(f"[trim] {d}: {len(files)} tiles (<= {max_tiles}), no trimming.")
            continue
        keep = set(random.sample(files, max_tiles))
        removed = 0
        for f in files:
            if f not in keep:
                os.remove(f)
                removed += 1
        print(f"[trim] {d}: kept {len(keep)} tiles, removed {removed}")


# =========================
# Step 0 – SEM prep (trainA/testA)
# =========================
def start_step_0():
    print('Step 0: Initializing directories and preparing SEM images for CycleGAN...')

    # Optional hard reset of CycleGAN input dirs
    if getattr(cyc, "cyclegan_reset_input_images", False):
        print("[Step0] Reset: clearing trainA/trainB/testA/testB + intermediates...")

        # Primary A/B dirs
        for d in [TRAINA_DIR, TRAINB_DIR, TESTA_DIR, TESTB_DIR]:
            if os.path.isdir(d):
                for f in glob.glob(os.path.join(d, "*")):
                    try:
                        if os.path.isfile(f):
                            os.remove(f)
                    except PermissionError as e:
                        print(f"[Step0] WARNING: cannot delete {f}: {e}")

        # Intermediates: tiles_bw, wgan_train, wgan_bw
        interm_dirs = [
            MASKS_TILED_BW_DIR,
            os.path.join(DATA_ROOT, "interm", "masks", "wgan_train"),
            os.path.join(DATA_ROOT, "interm", "masks", "wgan_bw"),
        ]
        for d in interm_dirs:
            if os.path.isdir(d):
                for f in glob.glob(os.path.join(d, "*")):
                    try:
                        if os.path.isfile(f):
                            os.remove(f)
                    except PermissionError as e:
                        print(f"[Step0] WARNING: cannot delete {f}: {e}")

        print("[Step0] Reset complete.")
    # Optional purge of cached SEM tiles
    if PURGE_SEM_TILES and os.path.isdir(SEM_TILES_DIR):
        print(f"[Step0] purge_sem_tiles=True -> clearing cached SEM tiles in {SEM_TILES_DIR}")
        for f in glob.glob(os.path.join(SEM_TILES_DIR, "*")):
            try:
                if os.path.isfile(f):
                    os.remove(f)
            except PermissionError as e:
                print(f"[Step0] WARNING: cannot delete {f}: {e}")

    HelperFunctions.initialize_directories(
        root_dir=REPO_ROOT,
        output_dir_cyclegan=CYC_REAL_MASKS_RAW_DIR,
        output_dir_unet=OUTPUT_DIR_UNET_BINARY,
    )  
    existing_sem_tiles = (
        glob.glob(os.path.join(SEM_TILES_DIR, "*.png")) +
        glob.glob(os.path.join(SEM_TILES_DIR, "*.tif")) +
        glob.glob(os.path.join(SEM_TILES_DIR, "*.tiff")) +
        glob.glob(os.path.join(SEM_TILES_DIR, "*.jpg")) +
        glob.glob(os.path.join(SEM_TILES_DIR, "*.jpeg"))
    )
    
    if os.path.isdir(SEM_TILES_DIR) and len(existing_sem_tiles) > 0:
        print(f"[Step0] Using existing SEM tiles from {SEM_TILES_DIR} to populate trainA.")
        _clear_and_copy(SEM_TILES_DIR, TRAINA_DIR)
        os.makedirs(TESTA_DIR, exist_ok=True)
        for f in glob.glob(os.path.join(TESTA_DIR, "*")):
            os.remove(f)
        trainA_files = sorted(glob.glob(os.path.join(TRAINA_DIR, "*")))
        for f in random.sample(trainA_files, min(10, len(trainA_files))):
            shutil.copy2(f, os.path.join(TESTA_DIR, os.path.basename(f)))
    else:
        print(f"[Step0] No SEM tiles found in {SEM_TILES_DIR}, tiling from raw SEM.")
        HelperFunctions.prepare_images_cycle_gan(
            root_dir=REPO_ROOT,
            input_dir_images=INPUT_DIR_IMAGES,
            tile_size_w=TILE_SIZE_W,
            tile_size_h=TILE_SIZE_H,
            num_simulated_masks=cyc.num_simulated_masks,
            dark_background=DARK_BACKGROUND,
        )
        os.makedirs(SEM_TILES_DIR, exist_ok=True)
        for f in glob.glob(os.path.join(TRAINA_DIR, "*")):
            shutil.copy2(f, os.path.join(SEM_TILES_DIR, os.path.basename(f)))

    print(f"[Step0] trainA has {len(os.listdir(TRAINA_DIR))} tiles; SEM tiles stored in {SEM_TILES_DIR}")


# =========================
# WGAN (optional)
# =========================
def start_step_1():
    print('Step 1: Training WGAN...')
    import WGAN

    # Prepare flat training folder for WGAN
    prepare_wgan_train_dir()
    wgan = WGAN.WGAN(
        root_dir=REPO_ROOT,
        allow_memory_growth=ALLOW_MEMORY_GROWTH,
        use_gpus_no=USE_GPUS_NO,
        input_dir=WGAN_TRAIN_DIR,        # flat folder with images
        output_dir=WGAN_OUTPUT_DIR,      # previews
        generate_dir=WGAN_GENERATED_DIR, # simulated masks
    )

    # Start watcher: when WGAN creates a new run folder under its Models dir,
    # config.yaml will be copied into that folder.
    _attach_config_to_model(wgan)

    wgan.batch_size = WGAN_BATCH_SIZE
    wgan.epochs = WGAN_EPOCHS
    wgan.start_training()



def start_step_2():
    print('Step 2: Simulating fake masks with WGAN...')
    import WGAN

    n_trainA = len(os.listdir(TRAINA_DIR)) if os.path.isdir(TRAINA_DIR) else 0
    num_masks = max(cyc.num_simulated_masks, n_trainA)

    os.makedirs(WGAN_GENERATED_DIR, exist_ok=True)

    # Reuse the same training images; ensure folder exists/populated
    prepare_wgan_train_dir()

    w_gan = WGAN.WGAN(
        root_dir=REPO_ROOT,
        allow_memory_growth=ALLOW_MEMORY_GROWTH,
        use_gpus_no=USE_GPUS_NO,
        input_dir=WGAN_TRAIN_DIR,
        output_dir=WGAN_OUTPUT_DIR,
        generate_dir=WGAN_GENERATED_DIR,
    )
    w_gan.n_z = 128
    w_gan.simulate_masks(
        no_of_images=num_masks,
        min_no_of_particles=100,
        max_no_of_particles=150,
        use_perlin_noise=True,
        perlin_noise_threshold=0.5,
        perlin_noise_frequency=4,
        use_normal_distribution=True,
        use_random_rotation='DISABLE',
        grid_type='DISABLE',
        max_overlap=MAX_PARTICLE_OVERLAP,
        img_width=TILE_SIZE_W,
        img_height=TILE_SIZE_H,
    )

    print(f"[WGAN] simulate_masks complete -> synthetic masks in {WGAN_GENERATED_DIR}.")

    # ------------------------------------------------------------------
    # Merge WGAN synthetic tiles into:
    #   - TRAINB_DIR  (CycleGAN trainB)
    #   - MASKS_TILED_BW_DIR (for UNet training consistency)
    # respecting the total budget and half/half split when USE_WGAN & USE_INPUT_MASKS.
    # ------------------------------------------------------------------
    os.makedirs(TRAINB_DIR, exist_ok=True)
    os.makedirs(MASKS_TILED_BW_DIR, exist_ok=True)

    generated = sorted(glob.glob(os.path.join(WGAN_GENERATED_DIR, "*")))

    max_total = int(getattr(cyc, "num_simulated_masks", 0) or 0)
    existing_trainB = len(glob.glob(os.path.join(TRAINB_DIR, "*")))

    if max_total > 0:
        # Nominal quotas
        input_q, wgan_q_nominal = _split_quota(max_total)

        # How many slots remain in the global budget?
        remaining_capacity = max(0, max_total - existing_trainB)

        # WGAN quota cannot exceed remaining capacity nor nominal quota
        wgan_quota = min(remaining_capacity, wgan_q_nominal)
        if wgan_quota <= 0:
            print(f"[WGAN] No remaining capacity in budget ({max_total}); "
                  f"skipping merge into trainB.")
            wgan_quota = 0
    else:
        # No explicit budget; just copy everything as before
        wgan_quota = len(generated)

    n_copy = 0
    for src in generated:
        if n_copy >= wgan_quota and max_total > 0:
            break
        if not os.path.isfile(src):
            continue
        bn = os.path.basename(src)
        shutil.copy2(src, os.path.join(TRAINB_DIR, bn))
        shutil.copy2(src, os.path.join(MASKS_TILED_BW_DIR, bn))
        n_copy += 1

    print(f"[WGAN] Merged {n_copy} WGAN tiles into:")
    print(f"  trainB:   {TRAINB_DIR}")
    print(f"  tiles_bw: {MASKS_TILED_BW_DIR}")
    if max_total > 0:
        final_trainB = len(glob.glob(os.path.join(TRAINB_DIR, "*")))
        print(f"[WGAN] Final trainB size = {final_trainB} (budget={max_total}).")
    else:
        print(f"[WGAN] CycleGAN trainB now contains both real tiles and WGAN-simulated masks (no hard cap).")



# =========================
# Step 0b – mask tiling (binary only)
# =========================
def start_step_0b():
    """
    Tile binary masks into:
      - TRAINB_DIR: (real) CycleGAN trainB domain
      - MASKS_TILED_BW_DIR: cached tiles for UNet-binary

    Diversity logic:
      * Collect all source masks from:
          - raw/masks/bw_full
          - interm/annotator/Annotate_*/masks_cnt
      * Shuffle the mask list.
      * For each source mask, choose ONE random tile (if possible).
      * Stop as soon as we reach cyc.num_simulated_masks tiles.
    """
    import cv2
    import numpy as np

    # Reuse existing tiles if available
    existing_mask_tiles = (
    glob.glob(os.path.join(MASKS_TILED_BW_DIR, "*.png")) +
    glob.glob(os.path.join(MASKS_TILED_BW_DIR, "*.tif")) +
    glob.glob(os.path.join(MASKS_TILED_BW_DIR, "*.tiff")) +
    glob.glob(os.path.join(MASKS_TILED_BW_DIR, "*.jpg")) +
    glob.glob(os.path.join(MASKS_TILED_BW_DIR, "*.jpeg"))
    )
    
    if os.path.isdir(MASKS_TILED_BW_DIR) and len(existing_mask_tiles) > 0:
        print(f"[Step0b] Using existing mask tiles from {MASKS_TILED_BW_DIR} to populate trainB.")
        _clear_and_copy(MASKS_TILED_BW_DIR, TRAINB_DIR)
        print(f"[Step0b] trainB has {len(os.listdir(TRAINB_DIR))} tiles; bw tiles stored in {MASKS_TILED_BW_DIR}")
        return

    print("[Step0b] No pre-tiled masks found; collecting raw masks for tiling...")

    # 1) masks from raw/masks/bw_full
    src_masks = []
    if os.path.isdir(INPUT_DIR_MASKS_BW):
        src_masks.extend(sorted(glob.glob(os.path.join(INPUT_DIR_MASKS_BW, '*'))))

    # Deduplicate and shuffle for diversity
    src_masks = list(sorted(set(src_masks)))
    if not src_masks:
        raise RuntimeError(
            "[Step0b] No source masks found in bw_full or annotator/masks_cnt. "
            "Nothing to tile for trainB / tiles_bw."
        )

    random.shuffle(src_masks)

    os.makedirs(TRAINB_DIR, exist_ok=True)
    os.makedirs(MASKS_TILED_BW_DIR, exist_ok=True)

    TILE_H, TILE_W = TILE_SIZE_H, TILE_SIZE_W
    STRIDE_H, STRIDE_W = TILE_H, TILE_W  # non-overlapping tiles

    # -----------------------------
    # Decide how many *input* tiles
    # -----------------------------
    max_total = int(getattr(cyc, "num_simulated_masks", 0) or 0)
    if max_total <= 0:
        # Fallback: 1 tile per mask as before
        max_tiles_input = len(src_masks)
    else:
        if USE_WGAN:
            # Reserve part of the budget for WGAN; input gets its share
            max_tiles_input, _ = _split_quota(max_total)
            if max_tiles_input <= 0:
                max_tiles_input = 1
        else:
            max_tiles_input = max_total

    n_tiles = 0
    round_idx = 0

    # ----------------------------------------------
    # Rounds: 1st → at most 1 tile per mask, 2nd → 2,
    # etc., until we reach max_tiles_input or run out
    # ----------------------------------------------
    while n_tiles < max_tiles_input:
        added_this_round = 0

        for pmask in src_masks:
            if n_tiles >= max_tiles_input:
                break

            mask = cv2.imread(pmask, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                print(f"[warn] unreadable mask: {pmask}")
                continue

            # Binarize
            mask = (mask > 127).astype(np.uint8) * 255
            H, W = mask.shape[:2]

            # Pad to at least one tile
            pad_h = max(0, TILE_H - H)
            pad_w = max(0, TILE_W - W)
            if pad_h or pad_w:
                mask = cv2.copyMakeBorder(
                    mask, 0, pad_h, 0, pad_w,
                    cv2.BORDER_CONSTANT, value=0
                )
                H, W = mask.shape[:2]

            base_name = os.path.splitext(os.path.basename(pmask))[0]

            ys = list(range(0, H - TILE_H + 1, STRIDE_H))
            xs = list(range(0, W - TILE_W + 1, STRIDE_W))
            if not ys or not xs:
                ys, xs = [0], [0]

            coords = [(y, x) for y in ys for x in xs]

            # If this mask does not have enough distinct tiles for this round, skip it
            if round_idx >= len(coords):
                continue

            # Take the tile index corresponding to this round
            y, x = coords[round_idx]

            mpatch = mask[y:y+TILE_H, x:x+TILE_W]
            out_name = f"{base_name}_y{y:04d}_x{x:04d}_r{round_idx:02d}.png"

            cv2.imwrite(os.path.join(TRAINB_DIR, out_name), mpatch)
            cv2.imwrite(os.path.join(MASKS_TILED_BW_DIR, out_name), mpatch)
            n_tiles += 1
            added_this_round += 1

            if n_tiles >= max_tiles_input:
                break

        if added_this_round == 0:
            # No mask had any new coords for this round → stop
            break

        round_idx += 1

    print(f"[start_step_0b] Diversity tiling -> {n_tiles} input-mask tiles in:")
    print(f"  trainB:   {TRAINB_DIR}")
    print(f"  tiles_bw: {MASKS_TILED_BW_DIR}")
    if max_total > 0 and n_tiles < max_tiles_input:
        print(f"[start_step_0b] NOTE: requested up to {max_tiles_input} input tiles "
              f"(from total budget={max_total}), but only {n_tiles} could be created.")



def start_step_0c():
    """Sanitize CycleGAN datasets: enforce grayscale uint8 and TILE_SIZE."""
    import cv2
    for d in [TRAINA_DIR, TESTA_DIR, TRAINB_DIR, TESTB_DIR]:
        os.makedirs(d, exist_ok=True)
        files = sorted(glob.glob(os.path.join(d, '*')))
        for f in files:
            im = cv2.imread(f, cv2.IMREAD_UNCHANGED)
            if im is None:
                continue
            if im.ndim == 3:
                im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            im = im.astype('uint8')
            if im.shape[:2] != (TILE_SIZE_H, TILE_SIZE_W):
                im = cv2.resize(im, (TILE_SIZE_W, TILE_SIZE_H), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(f, im)
    print("Sanitized CycleGAN datasets (trainA/testA/trainB/testB).")


# =========================
# CycleGAN training
# =========================
def start_step_3():
    print(f'Step 3: Training CycleGAN... mode={CYCLEGAN_TRAIN_MODE}')

    # Instantiate CycleGAN with config-driven parameters
    cycle_gan = CycleGAN.CycleGAN(
        root_dir=ROOT_DIR,
        image_shape=(TILE_SIZE_H, TILE_SIZE_W, 1),
        allow_memory_growth=ALLOW_MEMORY_GROWTH,
        use_gpus_no=USE_GPUS_NO,
        config=cyc.__dict__,  # all hyperparameters from config.yaml
    )

    # Start watcher for CycleGAN Models dir
    _attach_config_to_model(cycle_gan)

    # ---- Compute steps_per_epoch based on trainB ----
    n_trainB = len(os.listdir(TRAINB_DIR)) if os.path.isdir(TRAINB_DIR) else 0


    theoretical_steps = max(1, n_trainB // cyc.batch_size) if n_trainB > 0 else 1

    if cyc.use_limiter:
        limit_steps = max(1, math.ceil(cyc.num_simulated_masks / cyc.batch_size))
        steps_per_epoch = min(theoretical_steps, limit_steps)
    else:
        limit_steps = theoretical_steps
        steps_per_epoch = theoretical_steps

    cycle_gan.steps_per_epoch = steps_per_epoch

    print(
        f"[CycleGAN] n_trainB={n_trainB}, batch_size={cyc.batch_size}, "
        f"theoretical={theoretical_steps}, limit={limit_steps}, "
        f"steps_per_epoch={steps_per_epoch}"
    )

    # ---- Resume mode (optional) ----
    if CYCLEGAN_TRAIN_MODE == "resume":
        if CYCLEGAN_RESUME_RUN_DIR or CYCLEGAN_RESUME_CKPT:
            cycle_gan.resume_run_dir = CYCLEGAN_RESUME_RUN_DIR
            cycle_gan.resume_checkpoint = CYCLEGAN_RESUME_CKPT
            print(f"[CycleGAN] RESUME from {CYCLEGAN_RESUME_RUN_DIR}, ckpt={CYCLEGAN_RESUME_CKPT}")
        else:
            print("[CycleGAN] WARNING: resume mode selected but no resume paths set.")

    cycle_gan.start_training()


# =========================
# CycleGAN inference
# =========================
def start_step_4():
    print('Step 4: CycleGAN inference')

    # Instantiate CycleGAN with same config for inference
    cycle_gan = CycleGAN.CycleGAN(
        root_dir=ROOT_DIR,
        image_shape=(TILE_SIZE_H, TILE_SIZE_W, 1),
        allow_memory_growth=ALLOW_MEMORY_GROWTH,
        use_gpus_no=USE_GPUS_NO,
        config=cyc.__dict__,
    )

    # ----------------------
    # (1) B->A on tile masks
    # ----------------------
    print("[Step4] B->A on TRAINB tiles -> synthetic SEM tiles.")
    os.makedirs(SYNTH_SEM_DIR, exist_ok=True)
    cycle_gan.run_inference(
        files=TRAINB_DIR,
        output_directory=SYNTH_SEM_DIR,
        source_domain='B',
        tile_images=True,
        use_gpu=True,
    )

    # --------------------------
    # (2) B->A on full BW masks
    # --------------------------
    print("[Step4] B->A on full BW masks -> synthetic full-size SEM.")
    os.makedirs(SYNTH_SEM_FULL_DIR, exist_ok=True)
    full_mask_files = sorted(
        glob.glob(os.path.join(INPUT_DIR_MASKS_BW, "*.png"))
        + glob.glob(os.path.join(INPUT_DIR_MASKS_BW, "*.tif"))
        + glob.glob(os.path.join(INPUT_DIR_MASKS_BW, "*.tiff"))
        + glob.glob(os.path.join(INPUT_DIR_MASKS_BW, "*.jpg"))
        + glob.glob(os.path.join(INPUT_DIR_MASKS_BW, "*.jpeg"))
    )
    total_b2a = len(full_mask_files)

    if cyc.max_full_b2a and total_b2a > cyc.max_full_b2a:
        full_mask_files = full_mask_files[:cyc.max_full_b2a]
        print(f"[CycleGAN B->A full] Capped to {len(full_mask_files)} of {total_b2a} masks.")

        tmp_b2a_dir = os.path.join(CYC_PROCESSED_DIR, "_tmp_fullB2A")
        os.makedirs(tmp_b2a_dir, exist_ok=True)
        for f in glob.glob(os.path.join(tmp_b2a_dir, "*")):
            os.remove(f)
        for src in full_mask_files:
            shutil.copy2(src, os.path.join(tmp_b2a_dir, os.path.basename(src)))
        b2a_dir_for_inference = tmp_b2a_dir
    else:
        b2a_dir_for_inference = INPUT_DIR_MASKS_BW

    if cyc.run_full_b2a:
        cycle_gan.run_inference(
            files=b2a_dir_for_inference,
            output_directory=SYNTH_SEM_FULL_DIR,
            source_domain='B',
            tile_images=True,
            use_gpu=True,
        )
    else:
        print("[Step4] Skipping full B->A generation.")


    # --------------------------
    # (3) A->B on raw SEM images
    # --------------------------
    if not SKIP_REAL_SEM_SEGMENTATION:
        print("[Step4] A->B on real SEM -> raw mask predictions.")
        os.makedirs(CYC_REAL_MASKS_RAW_DIR, exist_ok=True)
        real_sem_files = sorted(
            glob.glob(os.path.join(INPUT_DIR_IMAGES, "*.png"))
            + glob.glob(os.path.join(INPUT_DIR_IMAGES, "*.tif"))
            + glob.glob(os.path.join(INPUT_DIR_IMAGES, "*.tiff"))
            + glob.glob(os.path.join(INPUT_DIR_IMAGES, "*.jpg"))
            + glob.glob(os.path.join(INPUT_DIR_IMAGES, "*.jpeg"))
        )
        total_a2b = len(real_sem_files)

        if cyc.max_full_a2b and total_a2b > cyc.max_full_a2b:
            real_sem_files = real_sem_files[:cyc.max_full_a2b]
            print(f"[CycleGAN A->B full] Capped {len(real_sem_files)} of {total_a2b} SEMs.")

            tmp_a2b_dir = os.path.join(CYC_PROCESSED_DIR, "_tmp_fullA2B")
            os.makedirs(tmp_a2b_dir, exist_ok=True)
            for f in glob.glob(os.path.join(tmp_a2b_dir, "*")):
                os.remove(f)
            for src in real_sem_files:
                shutil.copy2(src, os.path.join(tmp_a2b_dir, os.path.basename(src)))
            a2b_dir_for_inference = tmp_a2b_dir
        else:
            a2b_dir_for_inference = INPUT_DIR_IMAGES

        cycle_gan.run_inference(
            files=a2b_dir_for_inference,
            output_directory=CYC_REAL_MASKS_RAW_DIR,
            source_domain='A',
            tile_images=not RUN_INFERENCE_ON_WHOLE_IMAGE,
            min_overlap=2,
            manage_overlap_mode=2,
            use_gpu=use_gpu_for_inference,
        )
    else:
        print("Step 4: Skipping A->B (real SEM segmentation).")


# =========================
# Step 5 – Real SEM postprocessing
# =========================
def start_step_5():
    print('Step 5: Postprocessing real SEM CycleGAN outputs (A->B)...')

    if not SKIP_REAL_SEM_SEGMENTATION:
        if not os.path.isdir(CYC_REAL_MASKS_RAW_DIR) or not os.listdir(CYC_REAL_MASKS_RAW_DIR):
            print("[Step5] No A->B predictions found; skipping real SEM postprocessing.")
            return

        HelperFunctions.filter_gan_masks(
            img_path=INPUT_DIR_IMAGES,
            msk_path=CYC_REAL_MASKS_RAW_DIR,
            out_path=CYC_REAL_MASKS_RAW_DIR,
            do_watershed_and_four_connectivity=False,
            dark_background=DARK_BACKGROUND,
        )
    else:
        print("[Step5] SKIP_REAL_SEM_SEGMENTATION=True → nothing to do here.")


# =========================
# Binary UNet – training
# =========================
def start_step_6a_binary():
    if UNet_Segmentation is None:
        raise RuntimeError("UNet_Segmentation.py is not present in the current CNT_SEM tree.")

    print(f'Step 6.a: Train UNet (binary) on synthetic pairs... mode={UNET_BINARY_TRAIN_MODE}')

    # 1) Collect all current files
    img_files = sorted(glob.glob(os.path.join(SYNTH_SEM_DIR, "*")))
    msk_files = sorted(glob.glob(os.path.join(MASKS_TILED_BW_DIR, "*")))

    img_stems = {os.path.splitext(os.path.basename(p))[0]: p for p in img_files}
    msk_stems = {os.path.splitext(os.path.basename(p))[0]: p for p in msk_files}

    common_stems = sorted(set(img_stems.keys()) & set(msk_stems.keys()))
    if not common_stems:
        raise RuntimeError(
            "No common stems between synthetic SEM tiles and mask tiles. "
            "Check SYNTH_SEM_DIR and MASKS_TILED_BW_DIR."
        )

    # 2) Optional cap via config: unet.max_train_samples
    if unet.max_train_samples is not None and len(common_stems) > unet.max_train_samples:
        selected_stems = random.sample(common_stems, unet.max_train_samples)
        print(f"[UNet-binary] Capping from {len(common_stems)} to {len(selected_stems)} pairs "
              f"via max_train_samples={unet.max_train_samples}.")
    else:
        selected_stems = common_stems
        print(f"[UNet-binary] Using all {len(selected_stems)} matched pairs.")

    selected_set = set(selected_stems)

    # 3) Physically remove any files that are not in selected_set
    #    so UNet (which scans directories) only sees matched pairs.
    removed_imgs = 0
    for stem, path in img_stems.items():
        if stem not in selected_set:
            try:
                os.remove(path)
                removed_imgs += 1
            except FileNotFoundError:
                pass

    removed_msks = 0
    for stem, path in msk_stems.items():
        if stem not in selected_set:
            try:
                os.remove(path)
                removed_msks += 1
            except FileNotFoundError:
                pass

    print(f"[UNet-binary] Trimmed SEM tiles: removed {removed_imgs} unmatched/extra files.")
    print(f"[UNet-binary] Trimmed mask tiles: removed {removed_msks} unmatched/extra files.")
    print(f"[UNet-binary] Final training pairs: {len(selected_stems)}")

    # 4) Now both dirs contain only matched pairs; UNet can safely scan them
    u_net = UNet_Segmentation.UNet(
        root_dir=ROOT_DIR,
        image_dir=SYNTH_SEM_DIR,
        mask_dir=MASKS_TILED_BW_DIR,
        allow_memory_growth=ALLOW_MEMORY_GROWTH,
        use_gpus_no=USE_GPUS_NO,
    )
    # Start watcher for UNet Models/checkpoints dir
    _attach_config_to_model(u_net)
    
    u_net.batch_size = unet.batch_size
    u_net.epochs = unet.epochs
    u_net.use_dataloader = unet.use_dataloader
    u_net.filters = unet.filters
    u_net.contrast_optimization_range = tuple(unet.contrast_optimization_range)
    # Preview config (from YAML, with safe defaults)
    u_net.preview_every_n_epochs = getattr(unet, "preview_every_n_epochs", 1)
    u_net.num_preview_images = getattr(unet, "num_preview_images", 3)
    # Early-stop config (from YAML, with safe default)
    u_net.early_stop_patience = getattr(unet, "early_stop_patience", 0) 


    if UNET_BINARY_TRAIN_MODE == "resume" and UNET_BINARY_RESUME_CKPT:
        u_net.resume_checkpoint = UNET_BINARY_RESUME_CKPT
        print(f"[UNet-binary] RESUME from {UNET_BINARY_RESUME_CKPT}")

    print(f"Synthetic pairs (for UNet-binary): {len(selected_stems)}")
    u_net.run_training()

# =========================
# Binary UNet – inference
# =========================
def start_step_6b_binary():
    print('Step 6.b: Run UNet (binary) on real SEMs...')
    if UNet_Segmentation is None:
        raise RuntimeError("UNet_Segmentation.py is not present in the current CNT_SEM tree.")

    os.makedirs(OUTPUT_DIR_UNET_BINARY, exist_ok=True)

    u_net = UNet_Segmentation.UNet(
        root_dir=ROOT_DIR,
        image_dir=SYNTH_SEM_DIR,
        mask_dir=MASKS_TILED_BW_DIR,
        allow_memory_growth=ALLOW_MEMORY_GROWTH,
        use_gpus_no=USE_GPUS_NO,
    )
    u_net.use_dataloader = unet.use_dataloader
    u_net.filters = unet.filters
    u_net.image_shape = (TILE_SIZE_W, TILE_SIZE_H)
    u_net.contrast_optimization_range = tuple(unet.contrast_optimization_range)

    # -------------------------
    # Build capped inference set
    # -------------------------
    max_imgs = getattr(unet, "inference_max_images", None)
    infer_source_dir = INPUT_DIR_IMAGES

    if max_imgs is not None and max_imgs > 0:
        # Collect all SEM files
        sem_files = sorted(
            glob.glob(os.path.join(INPUT_DIR_IMAGES, "*.png")) +
            glob.glob(os.path.join(INPUT_DIR_IMAGES, "*.tif")) +
            glob.glob(os.path.join(INPUT_DIR_IMAGES, "*.tiff")) +
            glob.glob(os.path.join(INPUT_DIR_IMAGES, "*.jpg")) +
            glob.glob(os.path.join(INPUT_DIR_IMAGES, "*.jpeg"))
        )
        total = len(sem_files)
        if total == 0:
            print("[UNet-binary] No SEM files found for inference; skipping.")
            return

        if total > max_imgs:
            sem_files = sem_files[:max_imgs]
            print(f"[UNet-binary] Capping inference to {len(sem_files)} of {total} SEM images "
                  f"(inference_max_images={max_imgs}).")

            # Use a temporary capped folder as inference source
            tmp_infer_dir = os.path.join(CYC_PROCESSED_DIR, "_tmp_unet_infer")
            os.makedirs(tmp_infer_dir, exist_ok=True)
            for f in glob.glob(os.path.join(tmp_infer_dir, "*")):
                os.remove(f)
            for src in sem_files:
                shutil.copy2(src, os.path.join(tmp_infer_dir, os.path.basename(src)))
            infer_source_dir = tmp_infer_dir
        else:
            print(f"[UNet-binary] Total SEM images ({total}) <= inference_max_images ({max_imgs}); "
                  f"using all.")

    # -------------------------
    # Run inference
    # -------------------------
    u_net.run_inference(
        files=infer_source_dir,
        output_directory=OUTPUT_DIR_UNET_BINARY,
        tile_images=not RUN_INFERENCE_ON_WHOLE_IMAGE,
        threshold=unet.inference_threshold,
        watershed_lines=unet.inference_watershed_lines,
        min_distance=unet.inference_min_distance,
        min_overlap=unet.inference_min_overlap,
        manage_overlap_mode=unet.inference_manage_overlap_mode,
        use_gpu=unet.inference_use_gpu,
    )


# =========================
# Main
# =========================
if __name__ == '__main__':
    print(f'Start: {datetime.now()}')
    mp.set_start_method('spawn')

    if RUN_CYCLEGAN:
        # Step 0: SEM tiling, dirs (reuses tiles_raw if present)
        p0 = mp.Process(target=start_step_0);  p0.start();  p0.join()

        # Step 0b: tile your masks (binary) into trainB + tiles_bw
        if USE_INPUT_MASKS:
            p0b = mp.Process(target=start_step_0b); p0b.start(); p0b.join()

        # Step 0c: sanitize all A/B datasets
        p0c = mp.Process(target=start_step_0c); p0c.start(); p0c.join()

        # Physically trim trainA/trainB to cyc.num_simulated_masks
        trim_train_sets()

        # Optional WGAN
        if USE_WGAN:
            p1 = mp.Process(target=start_step_1); p1.start(); p1.join()
            p2 = mp.Process(target=start_step_2); p2.start(); p2.join()

        # Ensure testB has a few samples
        os.makedirs(TESTB_DIR, exist_ok=True)
        if not glob.glob(os.path.join(TESTB_DIR, "*")):
            src = glob.glob(os.path.join(TRAINB_DIR, "*"))
            if not src:
                raise RuntimeError("trainB is empty; cannot populate testB.")
            for f in random.sample(src, min(5, len(src))):
                shutil.copy2(f, os.path.join(TESTB_DIR, os.path.basename(f)))
        print(f"testB ready with {len(glob.glob(os.path.join(TESTB_DIR, '*')))} files (sourced from trainB).")

        # CycleGAN train
        p3 = mp.Process(target=start_step_3); p3.start(); p3.join()

        # CycleGAN inference (B->A tiles & full masks, A->B full SEM)
        p4 = mp.Process(target=start_step_4); p4.start(); p4.join()

        # Real SEM postprocessing (A->B)
        p5 = mp.Process(target=start_step_5); p5.start(); p5.join()
    else:
        print("[Main] RUN_CYCLEGAN=False -> skipping Steps 0-5. "
              "Expecting CycleGAN outputs and tiles to already exist.")

    # ---- WGAN-only mode ----
    if USE_WGAN and not RUN_CYCLEGAN:
        p1 = mp.Process(target=start_step_1); p1.start(); p1.join()
        p2 = mp.Process(target=start_step_2); p2.start(); p2.join()

    # Binary UNet
    if RUN_UNET_BINARY:
        p6a_bin = mp.Process(target=start_step_6a_binary); p6a_bin.start(); p6a_bin.join()
        p6b_bin = mp.Process(target=start_step_6b_binary); p6b_bin.start(); p6b_bin.join()

    print(f'Finished: {datetime.now()}')
