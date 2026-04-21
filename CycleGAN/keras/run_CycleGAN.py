# run_CycleGAN.py
# Location: C:\Repos\CNT_SEM\CycleGAN\keras
#
# CycleGAN TRAINING ONLY (extracted from MasterPipeline).
# Assumptions:
#   - Working directory is always: CNT_SEM
#   - config.yaml lives in:       C:\Repos\CNT_SEM\CycleGAN\keras\config.yaml
#   - dataset/output folders remain exactly as configured (paths in config are relative to CNT_SEM)

from __future__ import annotations

import os
os.environ["KERAS_BACKEND"] = "torch"

import sys
import math
import shutil
import yaml
import argparse
from pathlib import Path
from types import SimpleNamespace


# -------------------------
# Paths (anchored on CWD = CNT_SEM)
# -------------------------
CNT_SEM_ROOT = Path.cwd().resolve()
CYCLEGAN_ROOT = CNT_SEM_ROOT / "CycleGAN"
V0_DIR = CYCLEGAN_ROOT / "keras"

# Ensure imports find CycleGAN.py (prefer keras/ first)
for p in (str(V0_DIR), str(CYCLEGAN_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import CycleGAN  # relies on sys.path insertion above


# -------------------------
# Config utilities
# -------------------------
def load_config(cfg_path: Path) -> dict:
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
# CycleGAN training (extracted from MasterPipeline's CycleGAN block)
# -------------------------
def run_cyclegan_training(cfg: dict, cfg_path: Path) -> None:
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

    # Paths in config are assumed relative to CNT_SEM (your constraint)
    REPO_ROOT = str(CNT_SEM_ROOT)
    TRAINA_DIR = os.path.join(REPO_ROOT, P["trainA"])
    TRAINB_DIR = os.path.join(REPO_ROOT, P["trainB"])

    print(f"[run_CycleGAN] CWD        : {CNT_SEM_ROOT}")
    print(f"[run_CycleGAN] CONFIG_YML  : {cfg_path}")
    print(f"[run_CycleGAN] train_mode  : {train_mode}")

    # Instantiate CycleGAN
    cycle_gan = CycleGAN.CycleGAN(
        root_dir=str(CYCLEGAN_ROOT),  # IMPORTANT: expects CycleGAN root (models/data/images resolved from here)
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

    # Resume wiring (only if your CycleGAN class supports these attrs; this mirrors the pipeline behavior)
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
    ap = argparse.ArgumentParser(description="Run CycleGAN TRAINING ONLY (config lives in keras/).")
    ap.add_argument(
        "--config",
        default=str(V0_DIR / "config.yaml"),
        help="Path to config.yaml (default: CNT_SEM/CycleGAN/keras/config.yaml).",
    )
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    cfg = load_config(cfg_path)
    run_cyclegan_training(cfg, cfg_path)


if __name__ == "__main__":
    main()