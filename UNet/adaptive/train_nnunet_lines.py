# -*- coding: utf-8 -*-
r"""
train_nnunet_lines.py

CNT_SEM nnU-Net v2 LINES training runner.

The bulky nnU-Net folders are written to a temporary work directory, while the
stable run folder under UNet/adaptive/<timestamp>/ is updated during training
with compact artifacts: run.log, README.txt, config.json, best.pth, latest.pth,
final.pth if present, training_log.csv, progress.png, and previews/.

Model modes:
- "standard": nnU-Net default planner/plans
- "resenc"  : ResEnc planner/plans, preset M/L/XL
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

# NumPy 2 compatibility shims (some libs still use old aliases).
if not hasattr(np, "Inf"):
    np.Inf = np.inf
if not hasattr(np, "NaN"):
    np.NaN = np.nan


# =============================================================================
# USER CONFIG (edit here, or override from CLI)
# =============================================================================

MODEL_MODE = "resenc"       # "standard" | "resenc"
# Kept in step with inference_nnunet_lines.py:RESENC_PRESET. Every SLURM job in
# logs/unet_jobs/ passes --resenc-preset XL explicitly, so XL is what has
# actually been trained; the old "L" default here disagreed with inference.
RESENC_PRESET = "XL"        # "M" | "L" | "XL"
NNUNET_TRAINER: Optional[str] = "nnUNetTrainerDA5"

# -----------------------------------------------------------------------------
# Defaults are FOV-locked to 1.66 um.
#
# REL_SEM_TRAIN_DIR must be the CycleGAN B->A output produced from the masks in
# REL_MASK_TRAIN_DIR, and the two are matched by file stem, so they have to come
# from the same generation run. The previous defaults
# ("Datasets/processed/cyclegan/Synthetic SEM/2026-03-03_23-47-38_2086" and
# "Datasets/raw/masks/unet_orientation_7/merge_lines") were from a March run
# that predates the per-FOV split entirely and is not 1.66 um specific.
#
# THE TARGET IS THE BUNDLE AXIS, not the bundle body. The label must be
# merge_lines (1-4 px wide centrelines, coverage ~0.05), never merge_full.
# merge_full is only the CycleGAN's input, because the synthetic SEM has to
# show full-width bundles; the two share file stems so they stay aligned.
# Worth knowing: the set3 run (UNet/adaptive/2026-05-07_16-03-55) was trained
# against merge_full by mistake -- its masks measure coverage 0.465 / width
# 14 px -- so its predictions are not a valid axis baseline.
# Score axis models with:
#   tools/calibration/validate_against_manual_gt.py --target lines --lines-thickness 4
# -----------------------------------------------------------------------------
REL_SEM_TRAIN_DIR = Path("Datasets/nn_UNet_training/set4/SEMs")
REL_MASK_LINES_DIR = Path("Datasets/nn_UNet_training/set4/masks")
REL_IMAGES_TS_SOURCE_DIR: Optional[Path] = None

REL_NNUNET_BASE_DIR = Path("UNet/adaptive")
NNUNET_WORK_BASE_DIR: Optional[Path] = None
CLEAN_NNUNET_WORK_DIR_ON_SUCCESS = True
ARTIFACT_SYNC_INTERVAL_S = 60.0

DATASET_ID = 205
DATASET_NAME = "CNTSEM_1p66_cal"

# Binarisation cut for the LABEL. This directly sets the target width, so it is
# not a bookkeeping detail.
#
# Measured on merge_lines (1.66 um calibrated set):
#     >= 1    coverage 0.1014, width 2.80 px
#     >= 128  coverage 0.0487, width 2.00 px      (2.08x narrower)
# Skeleton length and component count are identical either way, so this changes
# WIDTH only, not connectivity.
#
# It was briefly set to 128 to match the CycleGAN, which binarises masks at >127
# in run_CycleGAN.build_trainB. That argument holds for merge_full, where a 4 px
# discrepancy on a 14 px bundle is a real mismatch -- but the CycleGAN never
# consumes merge_lines, so for the axis target it imposed consistency between
# two things that are never compared, and cost 0.8 px of label width. A 2.8 px
# target is also markedly more tolerant of sub-pixel localisation error than a
# 2.0 px one, which matters for a structure this thin.
MASK_THRESHOLD = 1

NNUNET_CONFIG = "2d"
NNUNET_FOLDS = "all"
NNUNET_MAX_EPOCHS: Optional[int] = None


def apply_cli_overrides() -> None:
    global REL_SEM_TRAIN_DIR, REL_MASK_LINES_DIR, REL_IMAGES_TS_SOURCE_DIR
    global DATASET_ID, DATASET_NAME, MODEL_MODE, RESENC_PRESET, NNUNET_TRAINER
    global NNUNET_WORK_BASE_DIR, CLEAN_NNUNET_WORK_DIR_ON_SUCCESS
    global NNUNET_MAX_EPOCHS, ARTIFACT_SYNC_INTERVAL_S

    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument("--sem-dir", default=None, help="SEM training dir relative to CNT_SEM root")
    parser.add_argument("--mask-dir", default=None, help="Mask dir relative to CNT_SEM root")
    parser.add_argument("--images-ts-dir", default=None, help="Optional imagesTs source dir")
    parser.add_argument("--dataset-id", type=int, default=None, help="nnU-Net dataset ID")
    parser.add_argument("--dataset-name", default=None, help="nnU-Net dataset name")
    parser.add_argument("--model-mode", default=None, help="standard or resenc")
    parser.add_argument("--resenc-preset", default=None, help="M, L, or XL")
    parser.add_argument("--trainer", default=None, help="nnU-Net trainer class name")
    parser.add_argument("--num-epochs", type=int, default=None, help="Optional smoke-test epoch override")
    parser.add_argument("--artifact-sync-interval-s", type=float, default=None, help="Live compact sync interval")
    parser.add_argument("--work-base-dir", default=None, help="Base dir for temporary nnU-Net folders")
    parser.add_argument("--keep-nnunet-work-dir", action="store_true", help="Do not remove temp work dir")
    args, _ = parser.parse_known_args()

    if args.sem_dir is not None:
        REL_SEM_TRAIN_DIR = Path(args.sem_dir)
    if args.mask_dir is not None:
        REL_MASK_LINES_DIR = Path(args.mask_dir)
    if args.images_ts_dir is not None:
        REL_IMAGES_TS_SOURCE_DIR = Path(args.images_ts_dir)
    if args.dataset_id is not None:
        DATASET_ID = args.dataset_id
    if args.dataset_name is not None:
        DATASET_NAME = args.dataset_name
    if args.model_mode is not None:
        MODEL_MODE = args.model_mode
    if args.resenc_preset is not None:
        RESENC_PRESET = args.resenc_preset
    if args.trainer is not None:
        NNUNET_TRAINER = args.trainer.strip() or None
    if args.num_epochs is not None:
        NNUNET_MAX_EPOCHS = int(args.num_epochs)
    if args.artifact_sync_interval_s is not None:
        ARTIFACT_SYNC_INTERVAL_S = float(args.artifact_sync_interval_s)
    if args.work_base_dir is not None:
        NNUNET_WORK_BASE_DIR = Path(args.work_base_dir)
    if args.keep_nnunet_work_dir:
        CLEAN_NNUNET_WORK_DIR_ON_SUCCESS = False

    MODEL_MODE = MODEL_MODE.strip().lower()
    RESENC_PRESET = RESENC_PRESET.strip().upper()


apply_cli_overrides()


# =============================================================================
# UTILS
# =============================================================================

IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
FLOAT_RE = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"


def now_stamp_local() -> str:
    return time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def list_images(d: Path) -> List[Path]:
    if not d.is_dir():
        return []
    return sorted([p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS])


def stem_map(files: List[Path]) -> Dict[str, Path]:
    return {p.stem: p for p in files}


def load_as_uint8_grayscale(path: Path) -> np.ndarray:
    img = Image.open(path)
    if img.mode not in ("L", "I;16", "I", "F"):
        img = img.convert("L")
    arr = np.array(img)

    if arr.dtype == np.uint8:
        return arr

    arr = arr.astype(np.float32)
    mn, mx = float(arr.min()), float(arr.max())
    if mx <= mn:
        return np.zeros(arr.shape, dtype=np.uint8)
    arr = (arr - mn) / (mx - mn)
    return (arr * 255.0).clip(0, 255).astype(np.uint8)


def save_png_uint8(arr_u8: np.ndarray, out_path: Path) -> None:
    Image.fromarray(arr_u8).save(out_path)


def convert_mask_to_label01(mask_path: Path, threshold: int) -> np.ndarray:
    m = load_as_uint8_grayscale(mask_path)
    return (m >= int(threshold)).astype(np.uint8)


def resolve_nnunet_cmd(cmd: str) -> str:
    p = shutil.which(cmd)
    if p:
        return p
    raise RuntimeError(f"{cmd} not found in PATH")


@dataclass(frozen=True)
class Logger:
    path: Path

    def write(self, s: str) -> None:
        print(s)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(s + "\n")


def run_cmd(cmd: str, args: List[str], env: Dict[str, str], log: Logger) -> None:
    argv = [resolve_nnunet_cmd(cmd)] + args
    log.write("\n[cmd] " + " ".join(argv))
    r = subprocess.run(argv, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"Command failed (exit {r.returncode}): {' '.join(argv)}")


def clean_png_dir(d: Path) -> None:
    ensure_dir(d)
    for fp in d.glob("*.png"):
        fp.unlink()


def last_float(text: str) -> Optional[float]:
    matches = re.findall(FLOAT_RE, text)
    return float(matches[-1]) if matches else None


# =============================================================================
# RESENC NAMES
# =============================================================================

def resenc_planner_name(preset: str) -> str:
    p = preset.strip().upper()
    if p not in {"M", "L", "XL"}:
        raise ValueError(f"Invalid RESENC_PRESET '{preset}'. Use one of: M, L, XL.")
    return f"nnUNetPlannerResEnc{p}"


def resenc_plans_identifier(preset: str) -> str:
    p = preset.strip().upper()
    if p not in {"M", "L", "XL"}:
        raise ValueError(f"Invalid RESENC_PRESET '{preset}'. Use one of: M, L, XL.")
    return f"nnUNetResEncUNet{p}Plans"


# =============================================================================
# PER-RUN NNUNET LAYOUT
# =============================================================================

ROOT_DIR = Path.cwd().resolve()
NNUNET_BASE = (ROOT_DIR / REL_NNUNET_BASE_DIR).resolve()
DATASET_FOLDER = f"Dataset{int(DATASET_ID):03d}_{DATASET_NAME}"


@dataclass(frozen=True)
class RunPaths:
    stamp: str
    run_root: Path
    work_root: Path
    nnunet_raw: Path
    nnunet_pre: Path
    nnunet_res: Path
    dataset_raw_dir: Path
    images_tr: Path
    labels_tr: Path
    images_ts: Path
    dataset_json: Path
    readme: Path
    log: Logger


def default_nnunet_work_base() -> Path:
    for key in ("SLURM_TMPDIR", "TMPDIR", "TMP"):
        value = os.environ.get(key)
        if value:
            return Path(value)
    return Path(tempfile.gettempdir())


def make_nnunet_work_root(stamp: str) -> Path:
    base = NNUNET_WORK_BASE_DIR or default_nnunet_work_base()
    name = f"cnt_sem_nnunet_{int(DATASET_ID):03d}_{stamp}_{os.getpid()}"
    return (base / name).resolve()


def make_run_paths(stamp: str) -> RunPaths:
    run_root = NNUNET_BASE / stamp
    work_root = make_nnunet_work_root(stamp)
    nnunet_raw = work_root / "nnUNet_raw"
    nnunet_pre = work_root / "nnUNet_preprocessed"
    nnunet_res = work_root / "nnUNet_results"

    dataset_raw_dir = nnunet_raw / DATASET_FOLDER
    images_tr = dataset_raw_dir / "imagesTr"
    labels_tr = dataset_raw_dir / "labelsTr"
    images_ts = dataset_raw_dir / "imagesTs"
    dataset_json = dataset_raw_dir / "dataset.json"

    ensure_dir(run_root)
    ensure_dir(work_root)
    ensure_dir(nnunet_raw)
    ensure_dir(nnunet_pre)
    ensure_dir(nnunet_res)
    ensure_dir(run_root / "previews")

    return RunPaths(
        stamp=stamp,
        run_root=run_root,
        work_root=work_root,
        nnunet_raw=nnunet_raw,
        nnunet_pre=nnunet_pre,
        nnunet_res=nnunet_res,
        dataset_raw_dir=dataset_raw_dir,
        images_tr=images_tr,
        labels_tr=labels_tr,
        images_ts=images_ts,
        dataset_json=dataset_json,
        readme=run_root / "README.txt",
        log=Logger(run_root / "run.log"),
    )


def nnunet_env(rp: RunPaths) -> Dict[str, str]:
    env = dict(os.environ)
    env["nnUNet_raw"] = str(rp.nnunet_raw)
    env["nnUNet_preprocessed"] = str(rp.nnunet_pre)
    env["nnUNet_results"] = str(rp.nnunet_res)
    return env


@contextmanager
def patched_environ(env_updates: Dict[str, str]):
    old = {}
    try:
        for k, v in env_updates.items():
            old[k] = os.environ.get(k)
            os.environ[k] = v
        yield
    finally:
        for k, prev in old.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


# =============================================================================
# DATASET BUILD
# =============================================================================

def write_dataset_json(path: Path, num_training: int) -> None:
    d = {
        "channel_names": {"0": "SEM"},
        "labels": {"background": 0, "lines": 1},
        "numTraining": int(num_training),
        "file_ending": ".png",
        "name": DATASET_NAME,
        "tensorImageSize": "2D",
        "overwrite_image_reader_writer": "NaturalImage2DIO",
    }
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2)


def prepare_lines_dataset(
    rp: RunPaths,
    sem_train_dir: Path,
    mask_lines_dir: Path,
    images_ts_source_dir: Path,
) -> int:
    ensure_dir(rp.images_tr)
    ensure_dir(rp.labels_tr)
    ensure_dir(rp.images_ts)

    sem_files = list_images(sem_train_dir)
    mask_files = list_images(mask_lines_dir)
    if not sem_files:
        raise RuntimeError(f"No SEM images found in: {sem_train_dir}")
    if not mask_files:
        raise RuntimeError(f"No masks found in: {mask_lines_dir}")

    sem_by = stem_map(sem_files)
    msk_by = stem_map(mask_files)
    common = sorted(set(sem_by.keys()) & set(msk_by.keys()))
    if not common:
        raise RuntimeError("No matching SEM/mask pairs by STEM (basename without extension).")

    clean_png_dir(rp.images_tr)
    clean_png_dir(rp.labels_tr)

    for i, stem in enumerate(common):
        case = f"case{i:05d}"
        img_u8 = load_as_uint8_grayscale(sem_by[stem])
        lab01  = convert_mask_to_label01(msk_by[stem], threshold=MASK_THRESHOLD)
        if img_u8.shape != lab01.shape:
            raise RuntimeError(f"Shape mismatch '{stem}': image={img_u8.shape} mask={lab01.shape}")
        save_png_uint8(img_u8, rp.images_tr / f"{case}_0000.png")
        save_png_uint8(lab01, rp.labels_tr / f"{case}.png")

    write_dataset_json(rp.dataset_json, num_training=len(common))

    clean_png_dir(rp.images_ts)
    ts_files = list_images(images_ts_source_dir)
    if not ts_files:
        raise RuntimeError(f"No images found for imagesTs staging in: {images_ts_source_dir}")

    for j, img_in in enumerate(ts_files):
        save_png_uint8(load_as_uint8_grayscale(img_in), rp.images_ts / f"test{j:05d}_0000.png")

    return len(common)


# =============================================================================
# NNUNET STAGES
# =============================================================================

def plan_and_preprocess(env: Dict[str, str], log: Logger, mode: str) -> str:
    args = ["-d", str(int(DATASET_ID)), "--verify_dataset_integrity"]

    if mode == "resenc":
        planner = resenc_planner_name(RESENC_PRESET)
        args += ["-pl", planner]
        run_cmd("nnUNetv2_plan_and_preprocess", args, env, log)
        return planner

    run_cmd("nnUNetv2_plan_and_preprocess", args, env, log)
    return "auto"


@contextmanager
def optional_epoch_override(trainer_class_name: str, log: Logger):
    if NNUNET_MAX_EPOCHS is None:
        yield
        return

    import nnunetv2
    from nnunetv2.utilities.find_class_by_name import recursive_find_python_class

    trainer_root = os.path.join(nnunetv2.__path__[0], "training", "nnUNetTrainer")
    trainer_cls = recursive_find_python_class(
        trainer_root, trainer_class_name, "nnunetv2.training.nnUNetTrainer"
    )
    if trainer_cls is None:
        raise RuntimeError(f"Trainer not found: {trainer_class_name}")

    # num_epochs is an instance attribute set in __init__; override post-construction.
    # Preserve __signature__ so nnUNet's my_init_kwargs introspection still works.
    orig_init = trainer_cls.__init__
    epochs = int(NNUNET_MAX_EPOCHS)
    def patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self.num_epochs = epochs
    patched_init.__signature__ = inspect.signature(orig_init)
    trainer_cls.__init__ = patched_init
    log.write(f"[api] num_epochs -> {epochs}")
    try:
        yield
    finally:
        trainer_cls.__init__ = orig_init


def train_via_api(env: Dict[str, str], log: Logger, mode: str) -> str:
    import importlib

    trainer_class_name = NNUNET_TRAINER or "nnUNetTrainer"
    plans_identifier = "nnUNetPlans" if mode == "standard" else resenc_plans_identifier(RESENC_PRESET)
    kwargs = dict(
        dataset_name_or_id=DATASET_FOLDER,
        configuration=NNUNET_CONFIG,
        fold=str(NNUNET_FOLDS),
        trainer_class_name=trainer_class_name,
        plans_identifier=plans_identifier,
        pretrained_weights=None,
    )

    log.write("\n[api] run_training kwargs: " + json.dumps(kwargs, indent=2))

    with patched_environ(
        {
            "nnUNet_raw": env["nnUNet_raw"],
            "nnUNet_preprocessed": env["nnUNet_preprocessed"],
            "nnUNet_results": env["nnUNet_results"],
        }
    ):
        import nnunetv2.paths as nn_paths
        importlib.reload(nn_paths)

        import nnunetv2.run.run_training as rt
        importlib.reload(rt)

        with optional_epoch_override(trainer_class_name, log):
            sig_keys = set(inspect.signature(rt.run_training).parameters)
            rt.run_training(**{k: v for k, v in kwargs.items() if k in sig_keys})

    return trainer_class_name


# =============================================================================
# COMPACT ARTIFACTS
# =============================================================================

def find_fold_dir(rp: RunPaths, mode: str, trainer_class: str) -> Optional[Path]:
    plans_id = "nnUNetPlans" if mode == "standard" else resenc_plans_identifier(RESENC_PRESET)
    expected = (
        rp.nnunet_res
        / DATASET_FOLDER
        / f"{trainer_class}__{plans_id}__{NNUNET_CONFIG}"
        / "fold_all"
    )
    if expected.is_dir():
        return expected

    matches = sorted(rp.nnunet_res.glob("*/*/fold_all"))
    return matches[0] if matches else None


def copy_if_exists(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    shutil.copy2(src, dst)
    return True


def write_training_log_csv(rp: RunPaths, fold_dir: Path) -> None:
    log_files = sorted(fold_dir.glob("training_log_*.txt"))
    if not log_files:
        return

    rows: List[Dict[str, object]] = []
    current: Dict[str, object] = {}
    for line in log_files[-1].read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        epoch_match = re.search(r"Epoch\s+(\d+)", line)
        if epoch_match:
            if current.get("epoch") is not None:
                rows.append(current)
            current = {"epoch": int(epoch_match.group(1))}
            continue

        markers = [
            ("train_loss", "train_loss"),
            ("val_loss", "val_loss"),
            ("pseudo_dice", "Pseudo dice"),
            ("epoch_time_s", "Epoch time:"),
        ]
        for key, marker in markers:
            if marker in line:
                value = last_float(line.split(marker, 1)[1])
                if value is not None:
                    current[key] = value

    if current.get("epoch") is not None:
        rows.append(current)
    if not rows:
        return

    out_path = rp.run_root / "training_log.csv"
    tmp_path = out_path.with_name(f"{out_path.name}.tmp")
    with open(tmp_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss", "pseudo_dice", "epoch_time_s"])
        writer.writeheader()
        writer.writerows(rows)
    tmp_path.replace(out_path)


def write_config_json(
    rp: RunPaths,
    mode: str,
    planner_logged: str,
    trainer_logged: str,
    sem_dir: Path,
    mask_dir: Path,
    images_ts_src: Path,
    num_pairs: int,
) -> None:
    cfg = {
        "dataset": {
            "id": DATASET_ID,
            "name": DATASET_NAME,
            "folder": DATASET_FOLDER,
        },
        "mode": mode,
        "preset": RESENC_PRESET if mode == "resenc" else None,
        "trainer": trainer_logged,
        "epochs": NNUNET_MAX_EPOCHS if NNUNET_MAX_EPOCHS is not None else "nnU-Net trainer default",
        "planner": planner_logged,
        "plans_identifier": "nnUNetPlans" if mode == "standard" else resenc_plans_identifier(RESENC_PRESET),
        "configuration": NNUNET_CONFIG,
        "folds": NNUNET_FOLDS,
        "num_training_pairs": num_pairs,
        "sem_dir": str(sem_dir),
        "mask_dir": str(mask_dir),
        "images_ts_source": str(images_ts_src),
        "run_root": str(rp.run_root),
        "nnunet_work_root": str(rp.work_root),
    }
    out_path = rp.run_root / "config.json"
    tmp_path = out_path.with_name(f"{out_path.name}.tmp")
    tmp_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    tmp_path.replace(out_path)


def generate_previews(rp: RunPaths, env: Dict[str, str], mode: str, trainer_logged: str) -> None:
    """Run nnUNetPredictor on imagesTs and save SEM | prediction PNGs to previews/."""
    import torch

    fold_dir = find_fold_dir(rp, mode, trainer_logged)
    if fold_dir is None:
        return
    test_images = sorted(rp.images_ts.glob("*_0000.png"))
    if not test_images:
        return

    previews_dir = rp.run_root / "previews"
    pred_tmp = rp.work_root / "_pred_tmp"
    ensure_dir(pred_tmp)

    ckpt = "checkpoint_best.pth" if (fold_dir / "checkpoint_best.pth").exists() else "checkpoint_latest.pth"

    try:
        with patched_environ({
            "nnUNet_raw":          env["nnUNet_raw"],
            "nnUNet_preprocessed": env["nnUNet_preprocessed"],
            "nnUNet_results":      env["nnUNet_results"],
        }):
            import importlib
            import nnunetv2.paths as nn_paths
            importlib.reload(nn_paths)
            from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

            predictor = nnUNetPredictor(
                tile_step_size=0.5,
                use_gaussian=True,
                use_mirroring=False,
                perform_everything_on_device=True,
                device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
                verbose=False,
            )
            predictor.initialize_from_trained_model_folder(
                str(fold_dir.parent),
                use_folds=("all",),
                checkpoint_name=ckpt,
            )
            batch = test_images[:8]
            stems = [p.name.replace("_0000.png", "") for p in batch]
            pred_paths = [str(pred_tmp / f"{s}.png") for s in stems]
            predictor.predict_from_files(
                [[str(p)] for p in batch], pred_paths,
                save_probabilities=False, overwrite=True,
                num_processes_preprocessing=1,
                num_processes_segmentation_export=1,
            )
            for img_path, stem, pred_path_str in zip(batch, stems, pred_paths):
                sem  = np.array(Image.open(img_path).convert("L"))
                pred = np.array(Image.open(pred_path_str).convert("L"))
                if pred.max() <= 1:
                    pred = (pred * 255).astype(np.uint8)
                h, w = sem.shape
                canvas = Image.new("L", (w * 2, h))
                canvas.paste(Image.fromarray(sem),  (0, 0))
                canvas.paste(Image.fromarray(pred), (w, 0))
                canvas.save(previews_dir / f"{stem}.png")
    except Exception as exc:
        (previews_dir / "preview_error.txt").write_text(str(exc), encoding="utf-8")
    finally:
        shutil.rmtree(pred_tmp, ignore_errors=True)


def copy_compact_artifacts(rp: RunPaths, mode: str, trainer_logged: str) -> bool:
    fold_dir = find_fold_dir(rp, mode, trainer_logged)
    if fold_dir is None:
        return False

    have_best = copy_if_exists(fold_dir / "checkpoint_best.pth", rp.run_root / "best.pth")
    have_latest = copy_if_exists(fold_dir / "checkpoint_latest.pth", rp.run_root / "latest.pth")
    copy_if_exists(fold_dir / "checkpoint_final.pth", rp.run_root / "final.pth")
    copy_if_exists(fold_dir / "progress.png", rp.run_root / "progress.png")
    write_training_log_csv(rp, fold_dir)
    return have_best and have_latest


def start_artifact_syncer(rp: RunPaths, mode: str, trainer_logged: str) -> Optional[tuple[threading.Event, threading.Thread]]:
    if ARTIFACT_SYNC_INTERVAL_S <= 0:
        return None

    stop_event = threading.Event()

    def sync_loop() -> None:
        while not stop_event.wait(ARTIFACT_SYNC_INTERVAL_S):
            try:
                copy_compact_artifacts(rp, mode, trainer_logged)
            except Exception as exc:
                rp.log.write(f"[sync] compact artifact sync failed: {exc}")

    thread = threading.Thread(target=sync_loop, name="compact-artifact-sync", daemon=True)
    thread.start()
    rp.log.write(f"[sync] compact artifacts every {ARTIFACT_SYNC_INTERVAL_S:g} s")
    return stop_event, thread


def stop_artifact_syncer(syncer: Optional[tuple[threading.Event, threading.Thread]]) -> None:
    if syncer is None:
        return
    stop_event, thread = syncer
    stop_event.set()
    thread.join(timeout=30)


def cleanup_nnunet_work_dir(rp: RunPaths, log: Logger) -> None:
    work_root = rp.work_root.resolve()
    if not work_root.name.startswith("cnt_sem_nnunet_"):
        log.write(f"[cleanup] refused to remove unexpected work dir: {work_root}")
        return
    if work_root.exists():
        shutil.rmtree(work_root)
        log.write(f"[cleanup] removed temporary nnU-Net work dir: {work_root}")


# =============================================================================
# README
# =============================================================================

def write_readme(
    rp: RunPaths,
    sem_dir: Path,
    mask_dir: Path,
    images_ts_src: Path,
    num_pairs: int,
    env: Dict[str, str],
    mode: str,
    planner_logged: str,
    trainer_logged: str,
) -> None:
    plans_logged = "nnUNetPlans" if mode == "standard" else resenc_plans_identifier(RESENC_PRESET)

    lines = [
        "nnU-Net v2 run folder",
        "=====================",
        f"Run timestamp (local): {rp.stamp}",
        "",
        "Inputs",
        "------",
        f"- SEM train dir (relative) : {REL_SEM_TRAIN_DIR}",
        f"- SEM train dir (absolute) : {sem_dir}",
        f"- Mask lines dir (relative): {REL_MASK_LINES_DIR}",
        f"- Mask lines dir (absolute): {mask_dir}",
        f"- imagesTs source (absolute): {images_ts_src}",
        f"- Matched training pairs     : {num_pairs}",
        "",
        "Run config",
        "----------",
        f"- MODE: `{mode}`",
        f"- DATASET_ID: `{DATASET_ID}`",
        f"- DATASET_NAME: `{DATASET_NAME}`",
        f"- DATASET_NAME_OR_ID (API): `{DATASET_FOLDER}`",
        f"- CONFIG: `{NNUNET_CONFIG}`",
        f"- FOLD: `{NNUNET_FOLDS}`",
        f"- RESENC_PRESET: `{RESENC_PRESET if mode == 'resenc' else 'n/a'}`",
        f"- PLANNER: `{planner_logged}`",
        f"- PLANS_IDENTIFIER: `{plans_logged}`",
        f"- TRAINER: `{trainer_logged}`",
        f"- EPOCHS: `{NNUNET_MAX_EPOCHS if NNUNET_MAX_EPOCHS is not None else 'nnU-Net trainer default'}`",
        f"- MASK_THRESHOLD: `{MASK_THRESHOLD}`",
        f"- ARTIFACT_SYNC_INTERVAL_S: `{ARTIFACT_SYNC_INTERVAL_S}`",
        "",
        "Outputs",
        "-------",
        f"- run_root : {rp.run_root}",
        "  best.pth / latest.pth  — model checkpoints",
        "  config.json            — full run config",
        "  training_log.csv       — epoch metrics",
        "  previews/              — SEM | prediction images",
        "",
        "Python",
        "------",
        f"- sys.executable : {sys.executable}",
        f"- sys.version    : {sys.version}",
        "",
    ]
    rp.readme.write_text("\n".join(lines), encoding="utf-8")


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    stamp = now_stamp_local()

    if not (ROOT_DIR / "Datasets").exists():
        raise RuntimeError(
            "CWD does not look like CNT_SEM root (missing 'Datasets' folder).\n"
            f"Current working directory: {ROOT_DIR}\n"
            "Fix: cd into CNT_SEM and run again."
        )

    mode = MODEL_MODE  # already normalised by apply_cli_overrides
    if mode not in {"standard", "resenc"}:
        raise ValueError(f"MODEL_MODE must be 'standard' or 'resenc', got: {mode}")

    sem_dir = (ROOT_DIR / REL_SEM_TRAIN_DIR).resolve()
    mask_dir = (ROOT_DIR / REL_MASK_LINES_DIR).resolve()
    images_ts_src = (ROOT_DIR / (REL_IMAGES_TS_SOURCE_DIR or REL_SEM_TRAIN_DIR)).resolve()

    ensure_dir(NNUNET_BASE)
    rp = make_run_paths(stamp)
    env = nnunet_env(rp)

    rp.log.write(f"[run] timestamp (local): {stamp}")
    rp.log.write(f"[run] MODE              : {mode}")
    rp.log.write(f"[run] RESENC_PRESET     : {RESENC_PRESET}")
    rp.log.write(f"[run] CNT_SEM root      : {ROOT_DIR}")
    rp.log.write(f"[run] run_root          : {rp.run_root}")
    rp.log.write(f"[run] work_root         : {rp.work_root}")
    rp.log.write(f"[run] SEM train dir     : {sem_dir}")
    rp.log.write(f"[run] Mask lines dir    : {mask_dir}")
    rp.log.write(f"[run] imagesTs source   : {images_ts_src}")

    num_pairs = 0
    planner_logged = "auto"
    trainer_logged = NNUNET_TRAINER or "nnUNetTrainer"
    run_completed = False
    syncer = None

    try:
        rp.log.write("[stage] prepare dataset -> temporary nnUNet_raw")
        num_pairs = prepare_lines_dataset(rp, sem_dir, mask_dir, images_ts_src)
        rp.log.write(f"[stage] dataset prepared: {num_pairs} training pairs")

        rp.log.write("[stage] nnUNetv2_plan_and_preprocess")
        planner_logged = plan_and_preprocess(env, rp.log, mode)

        write_config_json(rp, mode, planner_logged, trainer_logged, sem_dir, mask_dir, images_ts_src, num_pairs)
        rp.log.write("[stage] train (Python API)")
        syncer = start_artifact_syncer(rp, mode, trainer_logged)
        trainer_logged = train_via_api(env, rp.log, mode)

        run_completed = True
    finally:
        stop_artifact_syncer(syncer)
        rp.log.write("[stage] finalize compact artifacts")
        artifacts_complete = copy_compact_artifacts(rp, mode, trainer_logged)
        if run_completed:
            generate_previews(rp, env, mode, trainer_logged)
        write_config_json(rp, mode, planner_logged, trainer_logged, sem_dir, mask_dir, images_ts_src, num_pairs)
        write_readme(rp, sem_dir, mask_dir, images_ts_src, num_pairs, env, mode, planner_logged, trainer_logged)
        rp.log.write(f"[run] wrote README -> {rp.readme}")

        if CLEAN_NNUNET_WORK_DIR_ON_SUCCESS and run_completed and artifacts_complete:
            cleanup_nnunet_work_dir(rp, rp.log)
        elif CLEAN_NNUNET_WORK_DIR_ON_SUCCESS and run_completed:
            rp.log.write("[cleanup] kept temporary work dir because best/latest artifacts were incomplete")

    rp.log.write("[done]")


if __name__ == "__main__":
    main()
