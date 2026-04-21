# -*- coding: utf-8 -*-
r"""
train_nnunet_lines.py

CNT_SEM nnU-Net v2 *LINES* training runner (per-run isolated folders).

Writes EVERYTHING into:
  CNT_SEM/UNet/adaptive/<YYYY-mm-dd_HH-MM-SS>/
    - nnUNet_raw/
    - nnUNet_preprocessed/
    - nnUNet_results/
    - README.txt
    - run.log

Model modes (user-select at top):
- "standard": nnU-Net default planner/plans (auto) + default trainer unless overridden
- "resenc"  : ResEnc planner (preset M/L/XL) + ResEnc plans identifier

Key change vs previous "new script":
- Training is done via the **Python API** (no `nnUNetv2_train` subprocess).
  This keeps NumPy shims effective and avoids child-process dependency mismatches.

Notes:
- All paths are relative to CWD, which must be CNT_SEM.
- Keeps the original per-run structure: env vars point to run-local nnUNet_*.
"""

from __future__ import annotations

import inspect
import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

# NumPy 2 compatibility shims (some libs still use old aliases)
if not hasattr(np, "Inf"):
    np.Inf = np.inf
if not hasattr(np, "NaN"):
    np.NaN = np.nan


# =============================================================================
# USER CONFIG (edit here)
# =============================================================================

# --- Mode selector (choose at top) ---
MODEL_MODE = "resenc"   # "standard" | "resenc"

# If MODEL_MODE == "resenc"
RESENC_PRESET = "L"       # "M" | "L" | "XL"

# Optional: override trainer explicitly (applies to both modes).
# - None => use nnU-Net default trainer class name ("nnUNetTrainer").
NNUNET_TRAINER: Optional[str] = None

# Input folders (relative to CNT_SEM root)
REL_SEM_TRAIN_DIR = Path("Datasets/processed/cyclegan/Synthetic SEM/2026-03-03_23-47-38_2086")
REL_MASK_LINES_DIR = Path("Datasets/raw/masks/unet_orientation_7/merge_lines")

# Optional imagesTs source (relative). If None: uses REL_SEM_TRAIN_DIR
REL_IMAGES_TS_SOURCE_DIR: Optional[Path] = None

# Base folder requested: CNT_SEM/UNet/adaptive
REL_NNUNET_BASE_DIR = Path("UNet/adaptive")

# Dataset identity
DATASET_ID = 201
DATASET_NAME = "CNTSEM_Lines"  # -> Dataset201_CNTSEM_Lines

# Data conversion
FORCE_PNG_8BIT = True
MASK_THRESHOLD = 1  # mask >= threshold -> label 1

# Stages
DO_PREPARE_DATASET = True
DO_PLAN_AND_PREPROCESS = True
DO_TRAIN = True

# Train config
NNUNET_CONFIG = "2d"
NNUNET_FOLDS = "all"  # 'all' or '0'..'4'


# =============================================================================
# UTILS
# =============================================================================

IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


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


def resolve_nnunet_cmd(cmd: str) -> List[str]:
    """Resolve nnUNetv2_* entry points robustly."""
    p = shutil.which(cmd)
    if p:
        return [cmd]

    scripts_dir = Path(sys.executable).resolve().parent
    cand_exe = scripts_dir / f"{cmd}.exe"
    cand_py = scripts_dir / f"{cmd}.py"

    if cand_exe.exists():
        return [str(cand_exe)]
    if cand_py.exists():
        return [sys.executable, str(cand_py)]

    raise RuntimeError(f"Could not find {cmd} in PATH or {scripts_dir}")


@dataclass(frozen=True)
class Logger:
    path: Path

    def write(self, s: str) -> None:
        print(s)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(s + "\n")


def run_cmd(cmd: str, args: List[str], env: Dict[str, str], log: Logger) -> None:
    argv = resolve_nnunet_cmd(cmd) + args
    log.write("\n[cmd] " + " ".join(argv))
    r = subprocess.run(argv, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"Command failed (exit {r.returncode}): {' '.join(argv)}")


def clean_png_dir(d: Path) -> None:
    ensure_dir(d)
    for fp in d.glob("*.png"):
        fp.unlink()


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


def make_run_paths(stamp: str) -> RunPaths:
    run_root = NNUNET_BASE / stamp
    nnunet_raw = run_root / "nnUNet_raw"
    nnunet_pre = run_root / "nnUNet_preprocessed"
    nnunet_res = run_root / "nnUNet_results"

    dataset_raw_dir = nnunet_raw / DATASET_FOLDER
    images_tr = dataset_raw_dir / "imagesTr"
    labels_tr = dataset_raw_dir / "labelsTr"
    images_ts = dataset_raw_dir / "imagesTs"
    dataset_json = dataset_raw_dir / "dataset.json"

    ensure_dir(run_root)
    ensure_dir(nnunet_raw)
    ensure_dir(nnunet_pre)
    ensure_dir(nnunet_res)

    log_path = run_root / "run.log"
    readme = run_root / "README.txt"
    log = Logger(log_path)

    return RunPaths(
        stamp=stamp,
        run_root=run_root,
        nnunet_raw=nnunet_raw,
        nnunet_pre=nnunet_pre,
        nnunet_res=nnunet_res,
        dataset_raw_dir=dataset_raw_dir,
        images_tr=images_tr,
        labels_tr=labels_tr,
        images_ts=images_ts,
        dataset_json=dataset_json,
        readme=readme,
        log=log,
    )


def nnunet_env(rp: RunPaths) -> Dict[str, str]:
    env = dict(os.environ)
    env["nnUNet_raw"] = str(rp.nnunet_raw)
    env["nnUNet_preprocessed"] = str(rp.nnunet_pre)
    env["nnUNet_results"] = str(rp.nnunet_res)
    return env


@contextmanager
def patched_environ(env_updates: Dict[str, str]):
    """Temporarily apply env vars for API calls (and restore after)."""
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
        img_in = sem_by[stem]
        msk_in = msk_by[stem]

        img_u8 = load_as_uint8_grayscale(img_in) if FORCE_PNG_8BIT else np.array(Image.open(img_in).convert("L"))
        lab01 = convert_mask_to_label01(msk_in, threshold=MASK_THRESHOLD)

        if img_u8.shape != lab01.shape:
            raise RuntimeError(f"Shape mismatch for stem '{stem}': image={img_u8.shape} mask={lab01.shape}")

        save_png_uint8(img_u8, rp.images_tr / f"{case}_0000.png")
        save_png_uint8(lab01, rp.labels_tr / f"{case}.png")

    write_dataset_json(rp.dataset_json, num_training=len(common))

    clean_png_dir(rp.images_ts)
    ts_files = list_images(images_ts_source_dir)
    if not ts_files:
        raise RuntimeError(f"No images found for imagesTs staging in: {images_ts_source_dir}")

    for j, img_in in enumerate(ts_files):
        case = f"test{j:05d}"
        img_u8 = load_as_uint8_grayscale(img_in) if FORCE_PNG_8BIT else np.array(Image.open(img_in).convert("L"))
        save_png_uint8(img_u8, rp.images_ts / f"{case}_0000.png")

    return len(common)


# =============================================================================
# NNUNET STAGES
# =============================================================================

def plan_and_preprocess(env: Dict[str, str], log: Logger, mode: str) -> str:
    """
    Runs nnUNetv2_plan_and_preprocess (CLI).
    Returns planner_logged ("auto" or an explicit planner name).
    """
    args = ["-d", str(int(DATASET_ID)), "--verify_dataset_integrity"]

    if mode == "resenc":
        planner = resenc_planner_name(RESENC_PRESET)
        args += ["-pl", planner]
        run_cmd("nnUNetv2_plan_and_preprocess", args, env, log)
        return planner

    run_cmd("nnUNetv2_plan_and_preprocess", args, env, log)
    return "auto"


def _call_with_supported_kwargs(fn, kwargs: Dict[str, object]):
    """Call fn(**kwargs) but drop kwargs not present in fn signature."""
    sig = inspect.signature(fn)
    supported = set(sig.parameters.keys())
    filtered = {k: v for k, v in kwargs.items() if k in supported}
    return fn(**filtered)


def train_via_api(env: Dict[str, str], log: Logger, mode: str) -> str:
    import importlib

    trainer_class_name = NNUNET_TRAINER or "nnUNetTrainer"
    plans_identifier = "nnUNetPlans" if mode == "standard" else resenc_plans_identifier(RESENC_PRESET)
    dataset_name_or_id = DATASET_FOLDER  # "Dataset201_CNTSEM_Lines"

    kwargs = dict(
        dataset_name_or_id=dataset_name_or_id,
        configuration=NNUNET_CONFIG,
        fold=str(NNUNET_FOLDS),
        trainer_class_name=trainer_class_name,
        plans_identifier=plans_identifier,
        pretrained_weights=None,
    )

    log.write("\n[api] run_training kwargs: " + json.dumps(kwargs, indent=2))

    # IMPORTANT: env must be active BEFORE importing/reloading nnunetv2.paths
    with patched_environ(
        {
            "nnUNet_raw": env["nnUNet_raw"],
            "nnUNet_preprocessed": env["nnUNet_preprocessed"],
            "nnUNet_results": env["nnUNet_results"],
        }
    ):
        import nnunetv2.paths as nn_paths
        importlib.reload(nn_paths)  # refresh cached globals from env vars

        import nnunetv2.run.run_training as rt
        importlib.reload(rt)        # ensure it sees reloaded paths

        _call_with_supported_kwargs(rt.run_training, kwargs)

    return trainer_class_name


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
        "Working directory assumption",
        "----------------------------",
        f"- CWD (CNT_SEM root): {ROOT_DIR}",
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
        "Run config (explicit / passed only)",
        "----------------------------------",
        f"- MODE: `{mode}`",
        f"- DATASET_ID: `{DATASET_ID}`",
        f"- DATASET_NAME: `{DATASET_NAME}`",
        f"- DATASET_NAME_OR_ID (API): `{DATASET_FOLDER}`",
        f"- CONFIG: `{NNUNET_CONFIG}`",
        f"- FOLD: `{NNUNET_FOLDS}`",
        f"- RESENC_PRESET (config): `{RESENC_PRESET}`  # used only if MODE == resenc",
        f"- RESENC_PRESET (active): `{RESENC_PRESET if mode == 'resenc' else 'n/a'}`",
        f"- PLANNER (preprocess): `{planner_logged}`",
        f"- PLANS_IDENTIFIER (train): `{plans_logged}`",
        f"- TRAINER (train): `{trainer_logged}`",
        f"- FORCE_PNG_8BIT: `{FORCE_PNG_8BIT}`",
        f"- MASK_THRESHOLD: `{MASK_THRESHOLD}`",
        "",
        "Per-run nnU-Net folders (this run)",
        "---------------------------------",
        f"- run_root            : {rp.run_root}",
        f"- nnUNet_raw          : {rp.nnunet_raw}",
        f"- nnUNet_preprocessed : {rp.nnunet_pre}",
        f"- nnUNet_results      : {rp.nnunet_res}",
        "",
        "Env vars used by nnU-Net",
        "--------------------------",
        f"- nnUNet_raw          = {env.get('nnUNet_raw','')}",
        f"- nnUNet_preprocessed = {env.get('nnUNet_preprocessed','')}",
        f"- nnUNet_results      = {env.get('nnUNet_results','')}",
        "",
        "Commands invoked",
        "----------------",
        "- nnUNetv2_plan_and_preprocess: see run.log (exact argv printed)",
        "- Training: Python API (nnunetv2.run.run_training.run_training)",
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

    mode = MODEL_MODE.strip().lower()
    if mode not in {"standard", "resenc"}:
        raise ValueError(f"MODEL_MODE must be 'standard' or 'resenc', got: {MODEL_MODE}")

    sem_dir = (ROOT_DIR / REL_SEM_TRAIN_DIR).resolve()
    mask_dir = (ROOT_DIR / REL_MASK_LINES_DIR).resolve()
    images_ts_src = (ROOT_DIR / (REL_IMAGES_TS_SOURCE_DIR or REL_SEM_TRAIN_DIR)).resolve()

    ensure_dir(NNUNET_BASE)
    rp = make_run_paths(stamp)

    rp.log.write(f"[run] timestamp (local): {stamp}")
    rp.log.write(f"[run] MODE              : {mode}")
    rp.log.write(f"[run] RESENC_PRESET       : {RESENC_PRESET}")
    rp.log.write(f"[run] CNT_SEM root (CWD): {ROOT_DIR}")
    rp.log.write(f"[run] nnU-Net base      : {NNUNET_BASE}")
    rp.log.write(f"[run] run_root         : {rp.run_root}")
    rp.log.write(f"[run] SEM train dir     : {sem_dir}")
    rp.log.write(f"[run] Mask lines dir    : {mask_dir}")
    rp.log.write(f"[run] imagesTs source   : {images_ts_src}")

    env = nnunet_env(rp)

    num_pairs = 0
    if DO_PREPARE_DATASET:
        rp.log.write("[stage] prepare dataset -> per-run nnUNet_raw")
        num_pairs = prepare_lines_dataset(rp, sem_dir, mask_dir, images_ts_src)
        rp.log.write(f"[stage] dataset prepared: {num_pairs} training pairs")

    planner_logged = "auto"
    if DO_PLAN_AND_PREPROCESS:
        rp.log.write("[stage] nnUNetv2_plan_and_preprocess")
        planner_logged = plan_and_preprocess(env, rp.log, mode)

    trainer_logged = NNUNET_TRAINER or "nnUNetTrainer"
    if DO_TRAIN:
        rp.log.write("[stage] train (Python API)")
        trainer_logged = train_via_api(env, rp.log, mode)

    write_readme(
        rp=rp,
        sem_dir=sem_dir,
        mask_dir=mask_dir,
        images_ts_src=images_ts_src,
        num_pairs=num_pairs,
        env=env,
        mode=mode,
        planner_logged=planner_logged,
        trainer_logged=trainer_logged,
    )
    rp.log.write(f"[run] wrote README -> {rp.readme}")
    rp.log.write("[done]")


if __name__ == "__main__":
    main()
