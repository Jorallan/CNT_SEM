# run_CycleGAN.py
#
# CycleGAN TRAINING ONLY (extracted from MasterPipeline).
# Assumptions:
#   - Working directory is always: CNT_SEM
#   - config.yaml lives in:       CycleGAN/keras/config.yaml
#   - dataset/output folders remain exactly as configured (paths in config are relative to CNT_SEM)

from __future__ import annotations

import os
os.environ["KERAS_BACKEND"] = "torch"

import sys
import copy
import math
import random
import shutil
import time
import yaml
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image


# -------------------------
# Paths (anchored on CWD = CNT_SEM)
# -------------------------
CNT_SEM_ROOT = Path.cwd().resolve()
CYCLEGAN_ROOT = CNT_SEM_ROOT / "CycleGAN"
V0_DIR = CYCLEGAN_ROOT / "keras"
DEFAULT_CONFIG_PATH = V0_DIR / "config.yaml"

# Ensure imports find CycleGAN.py (prefer keras/ first)
for p in (str(V0_DIR), str(CYCLEGAN_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import HelperFunctions
import CycleGAN  # relies on sys.path insertion above


# -------------------------
# Config utilities
# -------------------------
def load_config(cfg_path: Path) -> dict:
    """Read the YAML config at `cfg_path` and return it as a dict."""
    if not cfg_path.is_file():
        raise FileNotFoundError(f"config.yaml not found at: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


# -------------------------
# Config-archive helper (copy config.yaml into newest run dir under Models)
# -------------------------
def _copy_config_to_run_dir(models_root: str, cfg_path: str) -> None:
    if not cfg_path or not os.path.isfile(cfg_path):
        return
    if not models_root or not os.path.isdir(models_root):
        return

    try:
        subdirs = [
            os.path.join(models_root, d)
            for d in os.listdir(models_root)
            if os.path.isdir(os.path.join(models_root, d))
        ]
        if not subdirs:
            return
        target_dir = max(subdirs, key=os.path.getmtime)
        os.makedirs(target_dir, exist_ok=True)

        dst = os.path.join(target_dir, os.path.basename(cfg_path))
        shutil.copy2(cfg_path, dst)
        print(f"[config-archive] Copied {cfg_path} -> {dst}")
    except Exception as e:
        print(f"[config-archive] WARNING: could not copy config into run dir under {models_root}: {e}")


def _start_config_watcher(models_root: str, cfg_path: str,
                          poll_seconds: float = 2.0, max_wait_seconds: float = 3600.0) -> None:
    import threading
    import time

    if not models_root:
        return

    def _worker() -> None:
        deadline = time.time() + max_wait_seconds
        while time.time() < deadline:
            try:
                if os.path.isdir(models_root):
                    subdirs = [
                        os.path.join(models_root, d)
                        for d in os.listdir(models_root)
                        if os.path.isdir(os.path.join(models_root, d))
                    ]
                    if subdirs:
                        _copy_config_to_run_dir(models_root, cfg_path)
                        return
            except Exception as e:
                print(f"[config-archive watcher] WARNING: {e}")
            time.sleep(poll_seconds)

    threading.Thread(target=_worker, daemon=True).start()


def _attach_config_to_model(model_obj, cfg_path: str) -> None:
    # Probe common attrs where the model writes outputs/checkpoints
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
            _start_config_watcher(d, cfg_path)
            return



# -------------------------
# Dataset preparation
# -------------------------
IMG_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def _repo_path(path_value: str | os.PathLike | None, *, data_root: str | None = None) -> Path:
    if path_value is None:
        raise ValueError("Missing path value")
    p = Path(path_value)
    if p.is_absolute():
        return p
    s = str(p).replace("\\", "/")
    if data_root and not s.startswith("Datasets/") and not s.startswith("CycleGAN/"):
        return CNT_SEM_ROOT / data_root / p
    return CNT_SEM_ROOT / p


def _list_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return [
        p for p in sorted(directory.iterdir())
        if p.is_file() and p.suffix.lower() in IMG_EXT
    ]


def _clear_directory(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for path in directory.iterdir():
        if path.is_file():
            path.unlink()


def _ensure_test_set(train_dir: Path, test_dir: Path, count: int = 10) -> None:
    files = _list_images(train_dir)
    _clear_directory(test_dir)
    for src in random.sample(files, min(count, len(files))):
        shutil.copy2(src, test_dir / src.name)


def _build_train_a(cfg: dict) -> None:
    paths = cfg["paths"]
    data_root = paths.get("data_root")
    raw_sem_dir = _repo_path(paths["raw_sem"], data_root=data_root)
    train_a_dir = _repo_path(paths["trainA"])
    test_a_dir = _repo_path(paths["testA"])

    tile_h, tile_w = cfg["tiling"].get("tile_size", [512, 512])
    dark_background = bool(cfg["tiling"].get("dark_background", True))
    max_tiles = int(cfg["cyclegan"].get("num_simulated_masks", 0) or 0)

    sem_files = _list_images(raw_sem_dir)
    if not sem_files:
        raise RuntimeError(f"No SEM images found in {raw_sem_dir}")

    _clear_directory(train_a_dir)
    _clear_directory(test_a_dir)

    sem_stack = HelperFunctions.load_and_preprocess_images(
        str(raw_sem_dir),
        normalization_range=None,
        output_channels=1,
    )

    written = 0
    for i, img in enumerate(sem_stack):
        img_mean = float(np.mean(img))
        base = sem_files[i].stem
        tiles = HelperFunctions.tile_image(
            img,
            tile_size_w=tile_w,
            tile_size_h=tile_h,
            normalization_range=(0, 255),
            min_overlap=0,
        )

        for j, tile in enumerate(tiles):
            tile_mean = float(np.mean(tile))
            keep = (
                (dark_background and tile_mean >= 1.1 * img_mean)
                or ((not dark_background) and tile_mean <= 0.9 * img_mean)
            )
            if not keep:
                continue

            Image.fromarray(tile[:, :, 0].astype(np.uint8)).save(train_a_dir / f"{base}-{j:04d}.png")
            written += 1
            if max_tiles and written >= max_tiles:
                break
        if max_tiles and written >= max_tiles:
            break

    if written == 0:
        raise RuntimeError("No trainA SEM tiles were written.")

    _ensure_test_set(train_a_dir, test_a_dir)
    print(f"[dataset] trainA created from {raw_sem_dir} ({written} tiles)")


def _build_train_b(cfg: dict) -> None:
    paths = cfg["paths"]
    data_root = paths.get("data_root")
    raw_mask_dir = _repo_path(paths["raw_masks_bw"], data_root=data_root)
    train_b_dir = _repo_path(paths["trainB"])
    test_b_dir = _repo_path(paths["testB"])

    tile_h, tile_w = cfg["tiling"].get("tile_size", [512, 512])
    max_tiles = int(cfg["cyclegan"].get("num_simulated_masks", 0) or 0)

    mask_files = _list_images(raw_mask_dir)
    if not mask_files:
        raise RuntimeError(f"No mask images found in {raw_mask_dir}")

    _clear_directory(train_b_dir)
    _clear_directory(test_b_dir)

    written = 0
    for path in mask_files:
        mask = (np.array(Image.open(path).convert("L")) > 127).astype(np.uint8) * 255
        h, w = mask.shape[:2]
        if h < tile_h or w < tile_w:
            padded = np.zeros((max(h, tile_h), max(w, tile_w)), dtype=np.uint8)
            padded[:h, :w] = mask
            mask = padded
            h, w = mask.shape[:2]

        for y in range(0, h - tile_h + 1, tile_h):
            for x in range(0, w - tile_w + 1, tile_w):
                tile = mask[y:y + tile_h, x:x + tile_w]
                Image.fromarray(tile).save(train_b_dir / f"{path.stem}_y{y:04d}_x{x:04d}.png")
                written += 1
                if max_tiles and written >= max_tiles:
                    break
            if max_tiles and written >= max_tiles:
                break
        if max_tiles and written >= max_tiles:
            break

    if written == 0:
        raise RuntimeError("No trainB mask tiles were written.")

    _ensure_test_set(train_b_dir, test_b_dir)
    print(f"[dataset] trainB created from {raw_mask_dir} ({written} tiles)")


def build_cyclegan_dataset(cfg: dict) -> None:
    """Build trainA/testA (SEM tiles) and trainB/testB (mask tiles) from the raw folders named in the config."""
    _build_train_a(cfg)
    _build_train_b(cfg)

# -------------------------
# CycleGAN training (extracted from MasterPipeline's CycleGAN block)
# -------------------------
def run_cyclegan_training(cfg: dict, cfg_path: Path) -> None:
    """Build the dataset, create the CycleGAN trainer from the config sections and run `start_training`."""
    # Required sections (match MasterPipeline expectations)
    for k in ("paths", "cyclegan", "tiling", "gpu", "modes"):
        if k not in cfg:
            raise KeyError(f"config.yaml missing required section: '{k}'")

    P = cfg["paths"]
    tiling_cfg = SimpleNamespace(**cfg["tiling"])
    gpu_cfg = SimpleNamespace(**cfg["gpu"])
    modes_cfg = SimpleNamespace(**cfg["modes"])

    # CycleGAN config: inject defaults used in the pipeline
    cyc_cfg = cfg["cyclegan"].copy()
    cyc_cfg.setdefault("num_simulated_masks", 5)
    cyc_cfg.setdefault("use_limiter", True)
    cyc_cfg.setdefault("max_full_b2a", None)
    cyc_cfg.setdefault("max_full_a2b", None)
    cyc_cfg.setdefault("run_full_b2a", True)
    cyc_cfg.setdefault("cyclegan_early_stop", 0)
    cyc_cfg.setdefault("cyclegan_topk_k", 10)
    cyc_cfg.setdefault("cyclegan_reset_input_images", False)
    cyc = SimpleNamespace(**cyc_cfg)

    # Tile size is [H, W] in config
    TILE_SIZE_H, TILE_SIZE_W = tiling_cfg.tile_size

    # GPU config
    USE_GPUS_NO = gpu_cfg.use_gpus_no
    ALLOW_MEMORY_GROWTH = bool(gpu_cfg.allow_memory_growth)
    if not isinstance(USE_GPUS_NO, (list, tuple)):
        USE_GPUS_NO = (USE_GPUS_NO,)

    # Training mode
    train_mode = str(getattr(modes_cfg, "cyclegan_train_mode", "fresh")).lower()
    resume_run_dir = getattr(modes_cfg, "cyclegan_resume_run_dir", None)
    resume_ckpt = getattr(modes_cfg, "cyclegan_resume_ckpt", None)

    # Stamp this run and redirect data to a dated subfolder (mirrors h5 behaviour)
    RUN_PREFIX = time.strftime("%Y-%m-%d_%H-%M-%S")
    dated_base = f"CycleGAN/data/{RUN_PREFIX}"
    cfg_run = copy.deepcopy(cfg)
    cfg_run["paths"]["trainA"] = f"{dated_base}/trainA"
    cfg_run["paths"]["testA"]  = f"{dated_base}/testA"
    cfg_run["paths"]["trainB"] = f"{dated_base}/trainB"
    cfg_run["paths"]["testB"]  = f"{dated_base}/testB"

    build_cyclegan_dataset(cfg_run)

    # Paths in the config are relative to the repo root
    REPO_ROOT = str(CNT_SEM_ROOT)
    TRAINA_DIR = os.path.join(REPO_ROOT, cfg_run["paths"]["trainA"])
    TRAINB_DIR = os.path.join(REPO_ROOT, cfg_run["paths"]["trainB"])

    print(f"[run_CycleGAN] CWD        : {CNT_SEM_ROOT}")
    print(f"[run_CycleGAN] CONFIG_YML  : {cfg_path}")
    print(f"[run_CycleGAN] train_mode  : {train_mode}")

    # Instantiate CycleGAN
    cycle_gan = CycleGAN.CycleGAN(
        root_dir=str(CYCLEGAN_ROOT),  # expects the CycleGAN folder (Models/data/images are resolved from here)
        image_shape=(TILE_SIZE_H, TILE_SIZE_W, 1),
        allow_memory_growth=ALLOW_MEMORY_GROWTH,
        use_gpus_no=USE_GPUS_NO,
        config=cyc.__dict__,
    )

    # Archive config into created run dir when it appears
    _attach_config_to_model(cycle_gan, str(cfg_path))

    # steps_per_epoch limiter based on trainB size
    n_trainB = len(os.listdir(TRAINB_DIR)) if os.path.isdir(TRAINB_DIR) else 0
    theoretical_steps = max(1, n_trainB // int(cyc.batch_size)) if n_trainB > 0 else 1

    if bool(cyc.use_limiter):
        limit_steps = max(1, math.ceil(int(cyc.num_simulated_masks) / int(cyc.batch_size)))
        steps_per_epoch = min(theoretical_steps, limit_steps)
    else:
        limit_steps = theoretical_steps
        steps_per_epoch = theoretical_steps

    cycle_gan.steps_per_epoch = steps_per_epoch

    print(
        f"[CycleGAN] trainA={TRAINA_DIR}\n"
        f"[CycleGAN] trainB={TRAINB_DIR}\n"
        f"[CycleGAN] n_trainB={n_trainB}, batch_size={cyc.batch_size}, "
        f"theoretical={theoretical_steps}, limit={limit_steps}, steps_per_epoch={steps_per_epoch}"
    )

    # Resume wiring (attributes are read by the CycleGAN class when present)
    if train_mode == "resume":
        if resume_run_dir or resume_ckpt:
            setattr(cycle_gan, "resume_run_dir", resume_run_dir)
            setattr(cycle_gan, "resume_checkpoint", resume_ckpt)
            print(f"[CycleGAN] RESUME from run_dir={resume_run_dir}, ckpt={resume_ckpt}")
        else:
            print("[CycleGAN] WARNING: resume mode selected but no resume paths set in config.yaml")

    # Train
    cycle_gan.start_training()


def main() -> None:
    """Command-line entry point: parse --config and start a CycleGAN training run."""
    ap = argparse.ArgumentParser(description="Run CycleGAN TRAINING ONLY (config lives in keras/).")
    ap.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to config.yaml (default: CNT_SEM/CycleGAN/keras/config.yaml).",
    )
    args = ap.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = CNT_SEM_ROOT / cfg_path
    cfg_path = cfg_path.resolve()
    cfg = load_config(cfg_path)
    run_cyclegan_training(cfg, cfg_path)


if __name__ == "__main__":
    main()