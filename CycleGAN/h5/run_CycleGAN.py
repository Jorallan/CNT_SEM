"""
CycleGAN training launcher.

This script performs the following steps:

1. Load configuration
2. Build CycleGAN dataset
    - trainA / testA from SEM images
    - trainB / testB from mask images
3. Optionally sanitize dataset
4. Launch CycleGAN training

Important design decision:
    • This script ONLY supports fresh runs.
    • Resume functionality has been completely removed.
"""

# --------------------------------------------------
# Backend MUST be set before importing keras
# --------------------------------------------------

import os

os.environ["KERAS_BACKEND"] = "torch"      # or "tensorflow"

# --------------------------------------------------
# Now import everything else
# --------------------------------------------------

import glob
import random
import shutil
import time
from types import SimpleNamespace

import yaml
import numpy as np
from PIL import Image

import HelperFunctions
import CycleGAN


# -----------------------------------------------------------
# Optional: safer torch initialization
# -----------------------------------------------------------

try:
    import torch
    torch.set_float32_matmul_precision("medium")

    if torch.cuda.is_available():
        _ = torch.zeros(1, device="cuda")
        del _
except Exception:
    pass


# -----------------------------------------------------------
# Script Paths
# -----------------------------------------------------------

REPO_ROOT    = os.getcwd()                                 # CNT_SEM working directory
CYCLEGAN_DIR = os.path.join(REPO_ROOT, "CycleGAN")
THIS_DIR     = os.path.join(CYCLEGAN_DIR, "h5")

CONFIG_PATH = os.environ.get("CYCLEGAN_CONFIG_PATH") or os.path.join(THIS_DIR, "config.yaml")
if not os.path.isabs(CONFIG_PATH):
    CONFIG_PATH = os.path.join(REPO_ROOT, CONFIG_PATH)


# -----------------------------------------------------------
# Load configuration
# -----------------------------------------------------------

def load_config(path: str):
    """Read the YAML config at `path` and return it as a dict (raises if the file is missing)."""

    if not os.path.isfile(path):
        raise FileNotFoundError(f"config.yaml not found at: {path}")

    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    print(f"[config] Loaded: {path}")
    return cfg


CFG = load_config(CONFIG_PATH)

backend_cfg = SimpleNamespace(**CFG.get("backend", {}))
gpu_cfg = SimpleNamespace(**CFG.get("gpu", {}))
tiling_cfg = SimpleNamespace(**CFG.get("tiling", {}))
cyc_cfg = SimpleNamespace(**CFG.get("cyclegan", {}))
paths_cfg = CFG.get("paths", {})


_job_id = os.environ.get("SLURM_JOB_ID", "")
_suffix = _job_id[-2:] if _job_id else time.strftime("%S")
RUN_PREFIX = time.strftime("%Y-%m-%d_%H-%M-") + _suffix


# -----------------------------------------------------------
# Backend selection
# -----------------------------------------------------------

os.environ["KERAS_BACKEND"] = getattr(backend_cfg, "keras_backend", "torch")

import keras


# -----------------------------------------------------------
# GPU configuration
# -----------------------------------------------------------

USE_GPUS = getattr(gpu_cfg, "use_gpus_no", [0])
ALLOW_MEMORY_GROWTH = bool(getattr(gpu_cfg, "allow_memory_growth", True))

if not isinstance(USE_GPUS, (list, tuple)):
    USE_GPUS = [USE_GPUS]

if os.environ["KERAS_BACKEND"] == "tensorflow":

    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")

    if gpus and ALLOW_MEMORY_GROWTH:
        for g in gpus:
            tf.config.experimental.set_memory_growth(g, True)


# -----------------------------------------------------------
# Dataset parameters
# -----------------------------------------------------------

tile_h, tile_w = getattr(tiling_cfg, "tile_size", [512, 512])

DARK_BACKGROUND = bool(getattr(tiling_cfg, "dark_background", True))
SEM_BG_KEEP_PROB = float(getattr(tiling_cfg, "sem_bg_keep_prob", 0.25))
SEM_FG_RATIO = float(getattr(tiling_cfg, "sem_fg_mean_ratio", 1.10))
SANITIZE_TILE_SIZE = bool(getattr(tiling_cfg, "sanitize_tile_size", False))

MAX_TRAIN_TILES = int(getattr(cyc_cfg, "num_simulated_masks", 0))


# -----------------------------------------------------------
# Dataset paths
# -----------------------------------------------------------

RANDOM_SEED = CFG.get("run", {}).get("seed", None)
if RANDOM_SEED is not None:
    # trainA/testA membership is drawn with random.*; without a seed the real
    # SEM domain differs on every run and two runs are not comparable.
    random.seed(int(RANDOM_SEED))
    np.random.seed(int(RANDOM_SEED))
    print(f"[config] RNG seeded with {int(RANDOM_SEED)}")

RAW_SEM_DIR = os.path.join(REPO_ROOT, paths_cfg["raw_sem"])
RAW_MASK_DIR = os.path.join(REPO_ROOT, paths_cfg["raw_masks_bw"])

DATA_ROOT = os.path.join(REPO_ROOT, f"CycleGAN/data/{RUN_PREFIX}")

TRAINA_DIR = os.path.join(DATA_ROOT, "trainA")
TESTA_DIR = os.path.join(DATA_ROOT, "testA")

TRAINB_DIR = os.path.join(DATA_ROOT, "trainB")
TESTB_DIR = os.path.join(DATA_ROOT, "testB")

for d in [TRAINA_DIR, TESTA_DIR, TRAINB_DIR, TESTB_DIR]:
    os.makedirs(d, exist_ok=True)


# -----------------------------------------------------------
# Image helpers
# -----------------------------------------------------------

IMG_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def list_images(directory):
    """Return the sorted image files (png, jpg, tif, bmp) directly inside `directory`."""

    return [
        f for f in sorted(glob.glob(os.path.join(directory, "*")))
        if os.path.isfile(f) and f.lower().endswith(IMG_EXT)
    ]


def clear_directory(directory):
    """Delete all regular files directly inside `directory`."""

    for f in glob.glob(os.path.join(directory, "*")):
        if os.path.isfile(f):
            os.remove(f)


def ensure_test_set(train_dir, test_dir, k=20):
    """Move k tiles out of train into test, so test is a genuine hold-out.

    Moving (not copying) keeps testA disjoint from trainA. testA is also the
    reference set for the KID checkpoint score, so it must not contain images
    the model trained on.
    """
    clear_directory(test_dir)
    files = list_images(train_dir)
    for f in random.sample(files, min(k, len(files))):
        shutil.move(f, os.path.join(test_dir, os.path.basename(f)))


# -----------------------------------------------------------
# Build SEM dataset (trainA)
# -----------------------------------------------------------

def build_trainA():
    """Tile the real SEM images into trainA (and a held-out testA).

    Tiles brighter than SEM_FG_RATIO x the image mean are kept; darker
    background tiles are kept with probability SEM_BG_KEEP_PROB.
    """

    print("[dataset] Building trainA from SEM images")

    sem_files = list_images(RAW_SEM_DIR)

    if not sem_files:
        raise RuntimeError("No SEM images found")

    filenames = HelperFunctions.get_image_file_paths_from_directory(RAW_SEM_DIR)

    clear_directory(TRAINA_DIR)

    written = 0

    for i, path in enumerate(filenames):

        img = np.array(Image.open(path).convert("L"), dtype="float32")[:, :, np.newaxis]
        base = os.path.splitext(os.path.basename(path))[0]

        tiles = HelperFunctions.tile_image(
            img,
            tile_size_w=tile_w,
            tile_size_h=tile_h,
            normalization_range=(0, 255),
            min_overlap=0
        )

        # tile_image min-max stretches each tile to (0,255), so a tile mean is not
        # on the same scale as the mean of the source image. The foreground test
        # therefore compares tile means with the mean of the tile means.
        tile_means = [float(np.mean(t)) for t in tiles]
        img_mean = float(np.mean(tile_means)) if tile_means else 0.0

        for j, tile in enumerate(tiles):

            t_mean = tile_means[j]

            is_fg = (
                (DARK_BACKGROUND and t_mean >= SEM_FG_RATIO * img_mean) or
                (not DARK_BACKGROUND and t_mean <= (2.0 - SEM_FG_RATIO) * img_mean)
            )

            if not (is_fg or random.random() < SEM_BG_KEEP_PROB):
                continue

            name = f"{base}-{j:04d}.png"

            Image.fromarray(tile[:, :, 0].astype(np.uint8)).save(
                os.path.join(TRAINA_DIR, name)
            )

            written += 1

    if written == 0:
        raise RuntimeError("All SEM tiles rejected by filter.")

    ensure_test_set(TRAINA_DIR, TESTA_DIR)

    print(f"[dataset] trainA created ({written} tiles)")


# -----------------------------------------------------------
# Build mask dataset (trainB)
# -----------------------------------------------------------

def build_trainB():
    """Cut the binary masks (threshold > 127) into non-overlapping tiles for trainB, up to `num_simulated_masks`, and hold out a testB set."""

    print("[dataset] Building trainB from masks")

    mask_files = list_images(RAW_MASK_DIR)

    clear_directory(TRAINB_DIR)

    TILE_H = tile_h
    TILE_W = tile_w

    tile_counter = 0

    for path in mask_files:

        img = Image.open(path).convert("L")
        mask = (np.array(img) > 127).astype(np.uint8) * 255

        H, W = mask.shape

        ys = range(0, H - TILE_H + 1, TILE_H)
        xs = range(0, W - TILE_W + 1, TILE_W)

        for y in ys:
            for x in xs:
                tile = mask[y:y+TILE_H, x:x+TILE_W]  # always exact (TILE_H, TILE_W)

                name = f"{os.path.basename(path)}_{tile_counter:06d}.png"
                Image.fromarray(tile).save(os.path.join(TRAINB_DIR, name))

                tile_counter += 1
                if MAX_TRAIN_TILES and tile_counter >= MAX_TRAIN_TILES:
                    break
            if MAX_TRAIN_TILES and tile_counter >= MAX_TRAIN_TILES:
                break

    ensure_test_set(TRAINB_DIR, TESTB_DIR)

    print(f"[dataset] trainB created ({tile_counter} tiles)")


# -----------------------------------------------------------
# Optional dataset sanitization
# -----------------------------------------------------------

def sanitize_dataset():
    """If `tiling.sanitize_tile_size` is set, resize every tile in the four dataset folders to the configured tile size (nearest neighbour)."""

    if not SANITIZE_TILE_SIZE:
        return

    try:
        import cv2
    except Exception:
        print("[sanitize] OpenCV missing – skipping")
        return

    for folder in [TRAINA_DIR, TESTA_DIR, TRAINB_DIR, TESTB_DIR]:

        for path in list_images(folder):

            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

            if img.shape != (tile_h, tile_w):
                img = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_NEAREST)

            cv2.imwrite(path, img)

    print("[sanitize] Dataset sanitized")


# -----------------------------------------------------------
# Build dataset
# -----------------------------------------------------------

build_trainA()
build_trainB()
sanitize_dataset()

print(
    f"[dataset] trainA={len(list_images(TRAINA_DIR))} "
    f"trainB={len(list_images(TRAINB_DIR))}"
)


# -----------------------------------------------------------
# Launch CycleGAN
# -----------------------------------------------------------

cycle_gan = CycleGAN.CycleGAN(
    root_dir=REPO_ROOT,
    image_shape=(tile_h, tile_w, 1),
    allow_memory_growth=ALLOW_MEMORY_GROWTH,
    use_gpus_no=tuple(USE_GPUS),
    config={
        **cyc_cfg.__dict__,
        # `use_limiter` / `num_simulated_masks` live under `run:`, not
        # `cyclegan:`, so they are merged in from CFG["run"] here.
        **CFG.get("run", {}),
        "dataset_root": DATA_ROOT,
        "config_yaml_path": CONFIG_PATH,   # copied into Models/<run>/
        "run_prefix": RUN_PREFIX,          # run id, stored in the saved config
    }
)

cycle_gan.train_a = HelperFunctions.get_image_file_paths_from_directory(TRAINA_DIR)
cycle_gan.test_a = HelperFunctions.get_image_file_paths_from_directory(TESTA_DIR)

cycle_gan.train_b = HelperFunctions.get_image_file_paths_from_directory(TRAINB_DIR)
cycle_gan.test_b = HelperFunctions.get_image_file_paths_from_directory(TESTB_DIR)

print("[CycleGAN] Starting fresh training run")

cycle_gan.start_training()
