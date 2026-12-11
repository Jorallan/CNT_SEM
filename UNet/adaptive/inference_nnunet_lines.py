# -*- coding: utf-8 -*-
r"""
inference_nnunet_lines.py

Single-script nnU-Net v2 inference runner for CNT_SEM *LINES* task.

- Sets nnU-Net env vars internally (no shell $env needed).
- Stages input SEM images into a temporary nnU-Net input folder:
    case00000_0000.png, case00001_0000.png, ...
- Runs: nnUNetv2_predict (works in a Windows venv and in Linux/conda)
- Post-processes into:
    preds_raw/              (label maps exactly as written by nnU-Net)
    preds_vis_mask_255/     (0/255 masks for viewing)
    overlay/                (SEM + red mask overlay)
    preds_by_original_name/ (optional copies renamed to original stems)
- Writes metadata:
    README.md, run_config.json, mapping.csv

Supports model types:
- MODEL_TYPE="standard" (default plans; no -p)
- MODEL_TYPE="resenc"   (adds -p nnUNetResEncUNet{M|L|XL}Plans)

Key rule:
- ResEnc is NOT a trainer. Trainer is typically nnUNetTrainer.
"""

from __future__ import annotations

import csv
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image


# =============================================================================
# ROOT (CNT_SEM) resolution
# =============================================================================
THIS_DIR = Path(__file__).resolve().parent
ADAPTIVE_DIR = THIS_DIR
ROOT_DIR = (ADAPTIVE_DIR / ".." / "..").resolve()  # CNT_SEM root


# =============================================================================
# KNOBS (edit these)
# =============================================================================

# --- nnU-Net identity (must match training) ---
DATASET_ID = 202
NNUNET_CONFIG = "2d"       # "2d" for SEM tiles
NNUNET_FOLDS = "all"       # "all" OR "0".."4" (must match what you trained)
CHECKPOINT_NAME = "best.pth"  # compact exports may use latest.pth; classic nnU-Net uses checkpoint_*.pth
NNUNET_DEVICE = "cuda"  # "cuda" on GPU nodes, "cpu" for login/head-node testing

# --- Model type switch ---
# "standard" -> uses default plans (no -p)
# "resenc"   -> adds -p nnUNetResEncUNet{M|L|XL}Plans
MODEL_TYPE = "resenc"  # "standard" | "resenc"
# Must match training (train_nnunet_lines.py defaults to "XL" as well). The
# compact-export path recovers plans_name from the checkpoint; on the classic
# nnUNet_* layout this preset is passed as -p ...<preset>Plans, so a mismatch
# would select the wrong plans.
RESENC_PRESET = "XL"    # "M" | "L" | "XL" (only used if MODEL_TYPE="resenc")

# Trainer used during training (usually default nnUNetTrainer). Keep None unless you truly used a custom trainer.
NNUNET_TRAINER: Optional[str] = "nnUNetTrainerDA5"  # None -> default (nnUNetTrainer)

# --- Where nnU-Net training runs live ---
# If REL_NNUNET_RUN_DIR is None, the script picks the most recent
# timestamped run folder under UNet/adaptive that contains nnUNet_* folders.
# train_nnunet_lines.py writes run folders to UNet/adaptive/<timestamp>, not to
# UNet/adaptive/runs, so that is the base directory here.
REL_NNUNET_BASE_DIR = os.path.join("UNet", "adaptive")
REL_NNUNET_RUN_DIR: Optional[str] = None   # None -> newest run under the base dir

# --- Input SEM images you want to predict on (folder with images) ---
# FOV-locked to 1.66 um, and to the same preprocessing variant the CycleGAN was
# trained on (CycleGAN config: paths.raw_sem = the corrected 1p66micron set).
# Predictions on sem_full_00000 can be scored directly against the manual
# annotation with tools/calibration/validate_against_manual_gt.py.
REL_INPUT_SEM_DIR = os.path.join("Datasets", "raw", "sem", "1p66micron", "corrected")

# --- Output root for this inference run (will create a timestamped subfolder) ---
REL_OUTPUT_ROOT = os.path.join("Datasets", "processed", "unet", "sem_nnUNet_pred")

# --- Conversion ---
FORCE_PNG_8BIT = True  # recommended True

# --- Visualization outputs ---
WRITE_VIS_MASK_255 = True
MAKE_OVERLAYS = True
OVERLAY_ALPHA = 0.50
OVERLAY_COLOR = (255, 0, 0)  # red

# --- Convenience: copy/rename preds to original stems (optional) ---
COPY_PREDS_BY_ORIGINAL_NAME = True  # produces preds_by_original_name/<origstem>.png


# =============================================================================
# Helpers
# =============================================================================

IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def abs_from_root(rel_or_abs: str) -> Path:
    """Resolve a path against the repository root unless it is absolute."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (ROOT_DIR / p).resolve()


def ensure_dir(p: Path) -> None:
    """Create `p` (and parents) if it does not exist."""
    p.mkdir(parents=True, exist_ok=True)


def list_images(d: Path) -> List[Path]:
    """Return the sorted image files directly inside `d` ([] if it is not a folder)."""
    if not d.is_dir():
        return []
    return sorted([p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS])


def has_nnunet_layout(path: Path) -> bool:
    """True if the folder contains nnUNet_raw, nnUNet_preprocessed and nnUNet_results."""
    return all((path / name).is_dir() for name in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"))


def has_compact_export(path: Path) -> bool:
    """True if the folder holds a compact training export (config.json plus latest.pth or best.pth)."""
    return (path / "config.json").is_file() and any((path / name).is_file() for name in ("latest.pth", "best.pth"))


def resolve_training_run_dir() -> Path:
    """Return the training run folder from --run-dir, or the newest folder under UNet/adaptive with an nnU-Net layout or compact export."""
    if REL_NNUNET_RUN_DIR:
        requested = Path(REL_NNUNET_RUN_DIR)
        if requested.is_absolute():
            run_dir = requested
        else:
            root_candidate = (ROOT_DIR / requested).resolve()
            adaptive_candidate = (abs_from_root(REL_NNUNET_BASE_DIR) / requested).resolve()
            run_dir = root_candidate if root_candidate.exists() else adaptive_candidate
    else:
        base_dir = abs_from_root(REL_NNUNET_BASE_DIR)
        if not base_dir.is_dir():
            raise RuntimeError(f"nnU-Net base dir not found: {base_dir}")
        candidates = sorted(
            p
            for p in base_dir.iterdir()
            if p.is_dir() and (has_nnunet_layout(p) or has_compact_export(p))
        )
        if not candidates:
            raise RuntimeError(
                f"No classic or compact nnU-Net training run folders found in: {base_dir}"
            )
        run_dir = candidates[-1]

    if not run_dir.is_dir():
        raise RuntimeError(f"nnU-Net training run dir not found: {run_dir}")
    return run_dir


def prepare_compact_export(run_dir: Path, requested_checkpoint: str) -> Dict[str, object]:
    """Rebuild the nnUNet_results layout for a compact export so nnUNetv2_predict can use it.

    Reads plans and dataset.json from the checkpoint (latest.pth or best.pth),
    writes them next to a copy of the checkpoint under nnUNet_results and returns
    the dataset id, configuration, folds, trainer, plans and checkpoint name.
    """
    import torch

    run_cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    checkpoint = None
    checkpoint_src = None
    errors = []
    for name in dict.fromkeys((requested_checkpoint, "latest.pth", "best.pth")):
        candidate = run_dir / name
        if not candidate.is_file():
            continue
        try:
            checkpoint = torch.load(candidate, map_location="cpu", weights_only=False)
            checkpoint_src = candidate
            break
        except Exception as exc:
            errors.append(f"{name}: {exc}")

    if checkpoint is None or checkpoint_src is None:
        details = "; ".join(errors) if errors else "no checkpoint files found"
        raise RuntimeError(f"No readable checkpoint in compact run {run_dir}: {details}")
    if checkpoint_src.name != requested_checkpoint:
        print(f"[compact] Using {checkpoint_src.name}; requested {requested_checkpoint} was not usable.")

    init_args = checkpoint.get("init_args", {})
    plans = init_args.get("plans")
    dataset_json = init_args.get("dataset_json")
    if not isinstance(plans, dict) or not isinstance(dataset_json, dict):
        raise RuntimeError(f"Checkpoint lacks embedded plans/dataset_json: {checkpoint_src}")

    # train_nnunet_lines.py::write_config_json writes "configuration"/"folds"/
    # "trainer"; the "nnunet_*" spellings below never matched anything, so every
    # one of these lookups silently fell through to the checkpoint. Accept both.
    dataset_id = int(run_cfg.get("dataset_id") or run_cfg.get("dataset", {}).get("id") or DATASET_ID)
    config = str(run_cfg.get("configuration") or run_cfg.get("nnunet_config")
                 or init_args.get("configuration") or NNUNET_CONFIG)
    folds = str(run_cfg.get("folds") or run_cfg.get("nnunet_folds")
                or init_args.get("fold") or NNUNET_FOLDS)
    trainer = str(run_cfg.get("trainer") or run_cfg.get("nnunet_trainer")
                  or checkpoint.get("trainer_name") or NNUNET_TRAINER or "nnUNetTrainer")
    plans_name = str(plans.get("plans_name") or resenc_plans_identifier(RESENC_PRESET))
    dataset_name = str(plans.get("dataset_name") or f"Dataset{dataset_id:03d}")

    for name in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
        ensure_dir(run_dir / name)

    model_dir = run_dir / "nnUNet_results" / dataset_name / f"{trainer}__{plans_name}__{config}"
    fold_dir = model_dir / f"fold_{folds}"
    ensure_dir(fold_dir)

    (model_dir / "plans.json").write_text(json.dumps(plans, indent=2), encoding="utf-8")
    (model_dir / "dataset.json").write_text(json.dumps(dataset_json, indent=2), encoding="utf-8")

    checkpoint_dst = fold_dir / checkpoint_src.name
    if not checkpoint_dst.exists() or checkpoint_dst.stat().st_size != checkpoint_src.stat().st_size:
        shutil.copy2(checkpoint_src, checkpoint_dst)

    return {
        "checkpoint_path": checkpoint_dst,
        "checkpoint": checkpoint_src.name,
        "dataset_id": dataset_id,
        "config": config,
        "folds": folds,
        "trainer": trainer,
        "plans": plans_name,
    }


def load_sem_as_uint8_grayscale(path: Path) -> np.ndarray:
    """Load an image as 8-bit grayscale; 16-bit/float inputs are min-max scaled to 0-255."""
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


def load_label_map_uint8(path: Path) -> np.ndarray:
    """Load an nnU-Net prediction PNG as a uint8 label map."""
    img = Image.open(path).convert("L")
    arr = np.array(img)
    return arr.astype(np.uint8) if arr.dtype != np.uint8 else arr


def save_png_uint8(arr_u8: np.ndarray, out_path: Path) -> None:
    """Save a uint8 array as a PNG."""
    Image.fromarray(arr_u8).save(out_path)


def make_overlay_rgb(orig_rgb: np.ndarray, mask01: np.ndarray, color: Tuple[int, int, int], alpha: float) -> np.ndarray:
    """Blend `color` into an RGB image where `mask01` is set, with opacity `alpha`; returns uint8."""
    out = orig_rgb.astype(np.float32).copy()
    c = np.array(color, dtype=np.float32).reshape(1, 1, 3)
    m = mask01.astype(bool)
    out[m] = (1.0 - alpha) * out[m] + alpha * c
    return out.clip(0, 255).astype(np.uint8)


def resolve_nnunet_cmd(cmd: str) -> Tuple[List[str], str]:
    """
    Robust nnUNetv2_* resolution:
    - If cmd is on PATH (Linux/conda or Windows venv with Scripts on PATH), use it.
    - Else, try alongside sys.executable (Windows venv Scripts).
    Returns (argv_prefix, resolved_display_path).
    """
    p = shutil.which(cmd)
    if p:
        return [cmd], p

    scripts_dir = Path(sys.executable).resolve().parent  # Windows venv\Scripts
    cand_plain = scripts_dir / cmd
    cand_exe = scripts_dir / f"{cmd}.exe"
    cand_py = scripts_dir / f"{cmd}.py"
    if cand_plain.exists():
        return [str(cand_plain)], str(cand_plain)
    if cand_exe.exists():
        return [str(cand_exe)], str(cand_exe)
    if cand_py.exists():
        return [sys.executable, str(cand_py)], str(cand_py)

    raise RuntimeError(f"Could not find {cmd}. Ensure nnU-Net is installed and on PATH in this env.")


def run_cmd(cmd: str, args: List[str], env: Dict[str, str]) -> Dict[str, object]:
    """Run an nnU-Net command, echo its output and return a dict with the argv, return code and runtime; raises on a non-zero exit."""
    argv_prefix, resolved = resolve_nnunet_cmd(cmd)
    argv = argv_prefix + args

    print("\n[cmd] " + " ".join(argv))
    t0 = time.time()
    r = subprocess.run(argv, env=env, capture_output=True, text=True)
    dt = time.time() - t0

    if r.stdout:
        print("\n[nnunet stdout]\n" + r.stdout)
    if r.stderr:
        print("\n[nnunet stderr]\n" + r.stderr)

    if r.returncode != 0:
        raise RuntimeError(f"Command failed (exit {r.returncode}): {' '.join(argv)}")

    return {
        "cmd": cmd,
        "resolved_executable": resolved,
        "argv": argv,
        "returncode": r.returncode,
        "runtime_seconds": dt,
    }


def safe_version(mod) -> str:
    """Return a module's __version__ or 'unknown'."""
    return getattr(mod, "__version__", "unknown")


def resenc_plans_identifier(preset: str) -> str:
    """Plans identifier for ResEnc preset M, L or XL (nnUNetResEncUNet<preset>Plans)."""
    p = preset.strip().upper()
    if p not in {"M", "L", "XL"}:
        raise ValueError(f"RESENC_PRESET must be one of M/L/XL, got '{preset}'")
    return f"nnUNetResEncUNet{p}Plans"


def parse_args() -> argparse.Namespace:
    """Parse the command line (--run-dir, --input-dir, --output-root, --device, --checkpoint, --dry-run)."""
    parser = argparse.ArgumentParser(description="Run adaptive nnU-Net line inference.")
    parser.add_argument(
        "--run-dir",
        default=REL_NNUNET_RUN_DIR,
        help=(
            "Training run path or repo-relative run folder. If omitted, uses the "
            "newest UNet/adaptive run containing nnUNet_* folders."
        ),
    )
    parser.add_argument(
        "--input-dir",
        default=REL_INPUT_SEM_DIR,
        help="SEM image input directory, absolute or relative to CNT_SEM.",
    )
    parser.add_argument(
        "--output-root",
        default=REL_OUTPUT_ROOT,
        help="Output root. A timestamped nnunet_infer_* folder is created inside it.",
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu", "mps"),
        default=NNUNET_DEVICE,
        help="Device passed to nnUNetv2_predict.",
    )
    parser.add_argument(
        "--checkpoint",
        default=CHECKPOINT_NAME,
        help="nnU-Net checkpoint name, usually checkpoint_best.pth.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate paths and write staged inputs/metadata without running nnUNetv2_predict.",
    )
    return parser.parse_args()


def build_trainer_plans(model_type: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Returns (trainer, plans_identifier) for inference.
    - trainer: None means nnU-Net default (nnUNetTrainer)
    - plans_identifier: None means default (nnUNetPlans)
    """
    mt = model_type.strip().lower()
    if mt in {"standard", "none", "default"}:
        return NNUNET_TRAINER, None
    if mt == "resenc":
        return NNUNET_TRAINER, resenc_plans_identifier(RESENC_PRESET)
    raise ValueError(f"MODEL_TYPE must be 'standard' or 'resenc', got '{model_type}'")


def write_readme_and_config(out_run: Path, info: Dict[str, object]) -> None:
    """
    Writes:
      - run_config.json (machine-readable)
      - README.md       (human-readable summary of the inference run)
    """

    # -------------------------------------------------------------------------
    # JSON (machine-readable)
    # -------------------------------------------------------------------------
    with open(out_run / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

    # -------------------------------------------------------------------------
    # README (human-readable)
    # -------------------------------------------------------------------------
    lines: List[str] = [
        "# nnU-Net inference run",
        "",
        "## Timestamps",
        f"- start_local: {info.get('start_time_local')}",
        f"- end_local: {info.get('end_time_local')}",
        "",
        "## nnU-Net invocation",
        f"- dataset_id: {info.get('dataset_id')}",
        f"- config: {info.get('config')}",
        f"- folds: {info.get('folds')}",
        f"- model_type: {info.get('model_type')}",
        f"- resenc_preset: {info.get('resenc_preset')}",
        f"- trainer (-tr): {info.get('trainer') or 'default'}",
        f"- plans (-p): {info.get('plans') or 'default'}",
        f"- checkpoint: {info.get('checkpoint')}",
        f"- device: {info.get('device')}",
        f"- nnUNetv2_predict_resolved: {info.get('nnunet_predict_resolved')}",
        "",
        "## Paths (absolute)",
    ]

    paths = info.get("paths", {})
    if isinstance(paths, dict):
        for k in sorted(paths.keys()):
            lines.append(f"- {k}: {paths[k]}")

    lines += [
        "",
        "## Input",
        f"- n_images: {info.get('n_images')}",
        f"- force_png_8bit: {info.get('force_png_8bit')}",
        "",
        "## Outputs",
    ]

    outs = info.get("outputs", {})
    if isinstance(outs, dict):
        for k in sorted(outs.keys()):
            lines.append(f"- {k}: {outs[k]}")

    lines += [
        "",
        "## Visualization settings",
    ]

    vis = info.get("viz", {})
    if isinstance(vis, dict):
        for k in sorted(vis.keys()):
            lines.append(f"- {k}: {vis[k]}")

    lines += [
        "",
        "## Environment",
    ]

    env = info.get("environment", {})
    if isinstance(env, dict):
        for k in sorted(env.keys()):
            lines.append(f"- {k}: {env[k]}")

    lines += [
        "",
        "## Notes",
        "- mapping.csv links staged nnU-Net case IDs to original filenames.",
        "- preds_raw contains the label maps exactly as written by nnU-Net.",
        "- For visualization masks we threshold label > 0 to create a binary mask.",
        "",
    ]

    (out_run / "README.md").write_text("\n".join(lines), encoding="utf-8")


def write_mapping_csv(out_run: Path, mapping_rows: List[Dict[str, str]]) -> None:
    """Write mapping.csv (case, original path, staged path, prediction path) in the output run folder."""
    out_csv = out_run / "mapping.csv"
    fieldnames = ["case", "orig_path", "staged_path", "pred_path"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in mapping_rows:
            w.writerow({k: row.get(k, "") for k in fieldnames})


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    """Predict line masks for a folder of SEM images with a trained nnU-Net run.

    Stages the images as caseNNNNN_0000.png, runs nnUNetv2_predict and writes
    preds_raw/, preds_vis_mask_255/, overlay/, preds_by_original_name/,
    README.md, run_config.json and mapping.csv into a timestamped
    nnunet_infer_* folder. Relative paths are resolved from the repository root.
    """
    cli = parse_args()
    start_stamp = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())

    # training run folder containing nnUNet_* subfolders
    global REL_NNUNET_RUN_DIR
    REL_NNUNET_RUN_DIR = cli.run_dir
    train_run_dir = resolve_training_run_dir()
    nnunet_raw = train_run_dir / "nnUNet_raw"
    nnunet_pre = train_run_dir / "nnUNet_preprocessed"
    nnunet_res = train_run_dir / "nnUNet_results"
    dataset_id = int(DATASET_ID)
    nnunet_config = NNUNET_CONFIG
    nnunet_folds = NNUNET_FOLDS
    checkpoint_name = cli.checkpoint
    trainer, plans = build_trainer_plans(MODEL_TYPE)

    if has_compact_export(train_run_dir):
        compact = prepare_compact_export(train_run_dir, cli.checkpoint)
        checkpoint_name = str(compact["checkpoint"])
        dataset_id = int(compact["dataset_id"])
        nnunet_config = str(compact["config"])
        nnunet_folds = str(compact["folds"])
        trainer = str(compact["trainer"])
        plans = str(compact["plans"])
        print(f"[compact] Reconstructed nnU-Net results layout from: {train_run_dir}")
        print(f"[compact] CLI checkpoint path: {compact['checkpoint_path']}")

    # input/output
    input_dir = abs_from_root(cli.input_dir)
    out_root = abs_from_root(cli.output_root)

    if not input_dir.is_dir():
        raise RuntimeError(f"Input SEM dir not found: {input_dir}")

    imgs = list_images(input_dir)
    if not imgs:
        raise RuntimeError(f"No images found in: {input_dir}")

    # output run folder
    out_run = out_root / f"nnunet_infer_{start_stamp}"
    ensure_dir(out_run)

    # stage nnU-Net input folder (must be *_0000.png)
    stage_in = out_run / "nnunet_input"
    if stage_in.exists():
        shutil.rmtree(stage_in, ignore_errors=True)
    ensure_dir(stage_in)

    print(f"[stage] Staging {len(imgs)} images -> {stage_in}")

    mapping: List[Dict[str, str]] = []
    for i, p in enumerate(imgs):
        case = f"case{i:05d}"
        staged_path = stage_in / f"{case}_0000.png"

        if FORCE_PNG_8BIT:
            save_png_uint8(load_sem_as_uint8_grayscale(p), staged_path)
        else:
            Image.open(p).convert("L").save(staged_path)

        mapping.append({
            "case": case,
            "orig_path": str(p),
            "staged_path": str(staged_path),
            "pred_path": str((out_run / "preds_raw" / f"{case}.png").resolve()),
        })

    # prediction folder
    preds_raw = out_run / "preds_raw"
    if preds_raw.exists():
        shutil.rmtree(preds_raw, ignore_errors=True)
    ensure_dir(preds_raw)

    # nnU-Net env vars (required in both conda and venv setups)
    env = dict(os.environ)
    env["nnUNet_raw"] = str(nnunet_raw)
    env["nnUNet_preprocessed"] = str(nnunet_pre)
    env["nnUNet_results"] = str(nnunet_res)

    # nnU-Net predict args
    args = [
        "-d", str(dataset_id),
        "-c", nnunet_config,
        "-f", nnunet_folds,
        "-i", str(stage_in),
        "-o", str(preds_raw),
        "-chk", checkpoint_name,
        "-device", cli.device,
    ]
    if trainer:
        args += ["-tr", trainer]
    if plans:
        args += ["-p", plans]

    print(f"[paths] CNT_SEM root        : {ROOT_DIR}")
    print(f"[paths] nnU-Net train run  : {train_run_dir}")
    print(f"[paths] input SEM dir      : {input_dir}")
    print(f"[paths] output run dir     : {out_run}")
    print(f"[nnunet] dataset/config    : {dataset_id}/{nnunet_config}, folds={nnunet_folds}")
    print(f"[nnunet] model_type        : {MODEL_TYPE} (trainer={trainer or 'default'}, plans={plans or 'default'})")
    print(f"[nnunet] checkpoint        : {checkpoint_name}")
    print(f"[nnunet] device            : {cli.device}")

    nnunet_prefix, nnunet_resolved = resolve_nnunet_cmd("nnUNetv2_predict")
    run_info: Dict[str, object] = {
        "start_time_local": start_stamp,
        "dataset_id": dataset_id,
        "config": nnunet_config,
        "folds": nnunet_folds,
        "trainer": trainer,
        "plans": plans,
        "model_type": MODEL_TYPE,
        "resenc_preset": RESENC_PRESET if MODEL_TYPE.strip().lower() == "resenc" else "n/a",
        "checkpoint": checkpoint_name,
        "device": cli.device,
        "nnunet_predict_resolved": nnunet_resolved,
        "paths": {
            "root_dir": str(ROOT_DIR),
            "train_run_dir": str(train_run_dir),
            "nnUNet_raw": str(nnunet_raw),
            "nnUNet_preprocessed": str(nnunet_pre),
            "nnUNet_results": str(nnunet_res),
            "input_dir": str(input_dir),
            "output_run_dir": str(out_run),
            "staged_input_dir": str(stage_in),
        },
        "n_images": len(imgs),
        "force_png_8bit": bool(FORCE_PNG_8BIT),
        "viz": {
            "write_vis_mask_255": bool(WRITE_VIS_MASK_255),
            "make_overlays": bool(MAKE_OVERLAYS),
            "overlay_alpha": float(OVERLAY_ALPHA),
            "overlay_color_rgb": list(OVERLAY_COLOR),
            "copy_preds_by_original_name": bool(COPY_PREDS_BY_ORIGINAL_NAME),
        },
        "environment": {
            "python_executable": sys.executable,
            "python_version": sys.version.replace("\n", " "),
            "platform": platform.platform(),
            "numpy_version": safe_version(np),
            "pillow_version": safe_version(Image),
            "conda_prefix": os.environ.get("CONDA_PREFIX"),
            "virtual_env": os.environ.get("VIRTUAL_ENV"),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "hostname": platform.node(),
        },
        "nnunet_call": {"argv_prefix": nnunet_prefix, "args": args},
    }

    # Execute prediction unless this is only a path/metadata smoke check.
    if cli.dry_run:
        call_meta = {"dry_run": True, "runtime_seconds": 0.0}
        run_info["nnunet_call_result"] = call_meta
    else:
        call_meta = run_cmd("nnUNetv2_predict", args, env)
        run_info["nnunet_call_result"] = call_meta

    # Persist mapping
    write_mapping_csv(out_run, mapping)
    if cli.dry_run:
        run_info["outputs"] = {
            "preds_raw": str(preds_raw),
            "preds_vis_mask_255": None,
            "overlay": None,
            "preds_by_original_name": None,
            "written_masks": 0,
            "written_overlays": 0,
            "copied_preds": 0,
            "missing_preds": 0,
            "dry_run": True,
        }
        run_info["end_time_local"] = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())
        write_readme_and_config(out_run, run_info)
        print(f"[dry-run] staged input dir        : {stage_in}")
        print(f"[dry-run] README.md               : {out_run / 'README.md'}")
        print(f"[dry-run] run_config.json         : {out_run / 'run_config.json'}")
        print(f"[dry-run] mapping.csv             : {out_run / 'mapping.csv'}")
        print("[done]")
        return

    # Post-process
    vis_mask_dir = out_run / "preds_vis_mask_255"
    overlay_dir = out_run / "overlay"
    preds_by_orig_dir = out_run / "preds_by_original_name"
    if WRITE_VIS_MASK_255:
        ensure_dir(vis_mask_dir)
    if MAKE_OVERLAYS:
        ensure_dir(overlay_dir)
    if COPY_PREDS_BY_ORIGINAL_NAME:
        ensure_dir(preds_by_orig_dir)

    wrote_masks = wrote_overlays = copied_preds = missing_preds = 0

    for row in mapping:
        case = row["case"]
        orig_path = Path(row["orig_path"])
        staged_path = Path(row["staged_path"])
        pred_path = preds_raw / f"{case}.png"
        if not pred_path.is_file():
            print(f"[post] Missing pred for {case}, skipping")
            missing_preds += 1
            continue

        lab = load_label_map_uint8(pred_path)
        mask01 = (lab > 0).astype(np.uint8)

        if WRITE_VIS_MASK_255:
            save_png_uint8((mask01 * 255).astype(np.uint8), vis_mask_dir / f"{orig_path.stem}_mask255.png")
            wrote_masks += 1

        if MAKE_OVERLAYS:
            sem_u8 = load_sem_as_uint8_grayscale(staged_path)
            sem_rgb = np.stack([sem_u8, sem_u8, sem_u8], axis=-1)
            out_rgb = make_overlay_rgb(sem_rgb, mask01, OVERLAY_COLOR, OVERLAY_ALPHA)
            Image.fromarray(out_rgb).save(overlay_dir / f"{orig_path.stem}_overlay.png")
            wrote_overlays += 1

        if COPY_PREDS_BY_ORIGINAL_NAME:
            shutil.copy2(str(pred_path), str(preds_by_orig_dir / f"{orig_path.stem}.png"))
            copied_preds += 1

    run_info["outputs"] = {
        "preds_raw": str(preds_raw),
        "preds_vis_mask_255": str(vis_mask_dir) if WRITE_VIS_MASK_255 else None,
        "overlay": str(overlay_dir) if MAKE_OVERLAYS else None,
        "preds_by_original_name": str(preds_by_orig_dir) if COPY_PREDS_BY_ORIGINAL_NAME else None,
        "written_masks": wrote_masks,
        "written_overlays": wrote_overlays,
        "copied_preds": copied_preds,
        "missing_preds": missing_preds,
    }
    run_info["end_time_local"] = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())

    write_readme_and_config(out_run, run_info)

    print(f"[post] preds_raw               : {preds_raw}")
    if WRITE_VIS_MASK_255:
        print(f"[post] preds_vis_mask_255     : {vis_mask_dir}  (wrote {wrote_masks})")
    if MAKE_OVERLAYS:
        print(f"[post] overlay                : {overlay_dir}    (wrote {wrote_overlays})")
    if COPY_PREDS_BY_ORIGINAL_NAME:
        print(f"[post] preds_by_original_name : {preds_by_orig_dir} (copied {copied_preds})")
    print(f"[meta] README.md               : {out_run / 'README.md'}")
    print(f"[meta] run_config.json         : {out_run / 'run_config.json'}")
    print(f"[meta] mapping.csv             : {out_run / 'mapping.csv'}")
    print("[done]")


if __name__ == "__main__":
    main()
