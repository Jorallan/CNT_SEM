# -*- coding: utf-8 -*-
"""
Compare CNT_SEM UNet variants on one or more SEM images.

Default behavior runs the three current branches:
- adaptive nnU-Net
- library segmentation_models_pytorch UNet++
- local Keras/Torch UNet++

For each input image the script writes individual masks/overlays and one
side-by-side overlay figure.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont


# Keras must see the backend before importing the local architecture module.
os.environ.setdefault("KERAS_BACKEND", "torch")


# =============================================================================
# USER CONFIG
# =============================================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

# One or more SEM images to compare.
DEFAULT_IMAGES = [
    ROOT_DIR / "Datasets/raw/sem/corrected_2/sem_full_00001.tif",
]

# The three model runs are passed with --local-run, --library-run and
# --adaptive-run (an absolute path or just the run folder name).

DEFAULT_OUTPUT_DIR = ROOT_DIR / "UNet/comparisons"

# Visualization and threshold defaults.
OVERLAY_ALPHA = 0.55
OVERLAY_COLOR = (255, 0, 0)
LIBRARY_THRESHOLD = 0.5
LOCAL_THRESHOLD = 124
LOCAL_MIN_OVERLAP = 3
ADAPTIVE_DEVICE = "cpu"


IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def timestamp() -> str:
    """Current local time as YYYY-MM-DD_HH-MM-SS, used for output folder names."""
    return time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())


def ensure_dir(path: Path) -> None:
    """Create `path` (and parents) if it does not exist."""
    path.mkdir(parents=True, exist_ok=True)


def abs_from_root(path_str: str | Path) -> Path:
    """Resolve a path against the repository root unless it is already absolute."""
    path = Path(path_str)
    return path if path.is_absolute() else (ROOT_DIR / path).resolve()


def resolve_run_path(model_type: str, run: str | Path) -> Path:
    """Resolve either an absolute run path or a short run/date folder name."""
    path = Path(run)
    if path.is_absolute():
        return path

    if model_type == "adaptive":
        return ROOT_DIR / "UNet/adaptive" / path
    if model_type == "library":
        return ROOT_DIR / "UNet/library/runs" / path
    if model_type == "local":
        return ROOT_DIR / "UNet/local/models_UNetPP_lines" / path

    raise ValueError(f"Unknown model type: {model_type}")


def load_sem_u8(path: Path) -> np.ndarray:
    """Load an image as grayscale, min-max stretch it and return uint8 (all zeros for a flat image)."""
    arr = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    mn, mx = float(arr.min()), float(arr.max())
    if mx <= mn:
        return np.zeros(arr.shape, dtype=np.uint8)
    arr = (arr - mn) / (mx - mn)
    return (arr * 255.0).clip(0, 255).astype(np.uint8)


def save_mask(mask: np.ndarray, path: Path) -> None:
    """Save a boolean/numeric mask as an 8-bit PNG with values 0 and 255."""
    Image.fromarray((mask > 0).astype(np.uint8) * 255).save(path)


def resize_mask_to_image(mask: np.ndarray, image_hw: Tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour resize a mask to `image_hw` = (height, width) and return it as a boolean array."""
    if mask.shape == image_hw:
        return mask
    target_h, target_w = image_hw
    resized = Image.fromarray((mask > 0).astype(np.uint8) * 255).resize(
        (target_w, target_h),
        resample=Image.Resampling.NEAREST,
    )
    return np.asarray(resized, dtype=np.uint8) > 0


def make_overlay(image_u8: np.ndarray, mask: np.ndarray) -> Image.Image:
    """Blend the mask over the grayscale image in the overlay colour and return an RGB PIL image."""
    mask_bool = resize_mask_to_image(mask, image_u8.shape).astype(bool)
    rgb = np.stack([image_u8, image_u8, image_u8], axis=-1).astype(np.float32)
    color = np.asarray(OVERLAY_COLOR, dtype=np.float32).reshape(1, 1, 3)
    rgb[mask_bool] = (1.0 - OVERLAY_ALPHA) * rgb[mask_bool] + OVERLAY_ALPHA * color
    return Image.fromarray(rgb.clip(0, 255).astype(np.uint8))


def draw_title(image: Image.Image, title: str, title_h: int = 48) -> Image.Image:
    """Return the image on a dark canvas with a title strip of height `title_h` above it."""
    canvas = Image.new("RGB", (image.width, image.height + title_h), (22, 22, 22))
    canvas.paste(image.convert("RGB"), (0, title_h))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 24)
    except OSError:
        font = ImageFont.load_default()
    draw.text((16, 12), title, fill=(245, 245, 245), font=font)
    return canvas


def make_side_by_side(panels: List[Tuple[str, Image.Image]], out_path: Path) -> None:
    """Place titled (label, image) panels next to each other and save the composite to `out_path`."""
    titled = [draw_title(image, title) for title, image in panels]
    height = max(image.height for image in titled)
    width = sum(image.width for image in titled)
    canvas = Image.new("RGB", (width, height), (0, 0, 0))
    x = 0
    for image in titled:
        canvas.paste(image, (x, 0))
        x += image.width
    canvas.save(out_path)


def write_mapping_csv(rows: Iterable[Dict[str, str]], out_path: Path) -> None:
    """Write a list of dict rows as CSV (columns from the first row); does nothing for an empty list."""
    rows = list(rows)
    if not rows:
        return
    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def predict_local(image_path: Path, run_dir: Path, out_dir: Path) -> np.ndarray:
    """Segment one image with a UNet/local run (UNet++ Keras model) and return a boolean mask.

    Uses the first of Checkpoint_Lowest_ValLoss.keras, model_last.keras, model.keras
    in `run_dir`; inference runs on CPU without tiling at 512x512.
    """
    local_dir = ROOT_DIR / "UNet/local"
    sys.path.insert(0, str(local_dir))
    try:
        import unet_helpers as local_helpers
        from unet_architecture import ARCH_UNETPP, SegmentationUNet
    finally:
        sys.path.pop(0)

    model_candidates = [
        run_dir / "Checkpoint_Lowest_ValLoss.keras",
        run_dir / "model_last.keras",
        run_dir / "model.keras",
    ]
    model_path = next((path for path in model_candidates if path.is_file()), None)
    if model_path is None:
        raise FileNotFoundError(f"No local Keras model found in {run_dir}")

    # The local inference API expects a directory when writing output names.
    staged_input = out_dir / "local_input"
    local_output = out_dir / "local"
    ensure_dir(staged_input)
    ensure_dir(local_output)
    staged_image = staged_input / image_path.name
    shutil.copy2(image_path, staged_image)

    filters = local_helpers.read_initial_filters_from_config(str(run_dir)) or 24
    unet = SegmentationUNet(
        root_dir=str(ROOT_DIR),
        image_dir=str(staged_input),
        mask_dir=str(ROOT_DIR / "Datasets/raw/masks/unet_orientation_7/merge_lines"),
        architecture=ARCH_UNETPP,
    )
    unet.image_shape = (512, 512)
    unet.model_dir = str(run_dir.parent)
    unet.preview_root = str(out_dir)
    unet.prefix = "comparison"
    unet.preview_dir = str(out_dir / "local_preview")
    unet.filters = filters
    unet.contrast_optimization_range = (0.5, 99.5)

    unet.run_inference(
        files=str(staged_input),
        output_directory=str(local_output),
        model=str(model_path),
        tile_images=False,
        threshold=LOCAL_THRESHOLD,
        watershed_lines=False,
        min_distance=4,
        min_overlap=LOCAL_MIN_OVERLAP,
        manage_overlap_mode=2,
        use_gpu=False,
    )

    pred_path = local_output / image_path.name
    if not pred_path.is_file():
        raise FileNotFoundError(f"Local prediction was not written: {pred_path}")
    return np.asarray(Image.open(pred_path).convert("L"), dtype=np.uint8) > 0


def predict_library(image_path: Path, run_dir: Path, out_dir: Path) -> np.ndarray:
    """Segment one image with a UNet/library run (best.pt, else last.pt) and return a boolean mask.

    The probability map (tiled inference) is saved as <stem>_raw.tif and thresholded
    at the checkpoint's `inference.threshold`.
    """
    library_dir = ROOT_DIR / "UNet/library"
    sys.path.insert(0, str(library_dir))
    try:
        import torch
        import infer_UNet as library_infer
        import package_helpers as package_helpers
    finally:
        sys.path.pop(0)

    checkpoint_path = run_dir / "best.pt"
    if not checkpoint_path.is_file():
        checkpoint_path = run_dir / "last.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"No library checkpoint found in {run_dir}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = checkpoint["config"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = library_infer.build_model(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    image = package_helpers.load_grayscale_image(
        str(image_path),
        config["data"]["contrast_percentiles"],
    )
    prob = library_infer.predict_single_image(
        model,
        image,
        tuple(config["inference"]["tile_size"]),
        int(config["inference"]["tile_overlap"]),
        device,
    )

    library_output = out_dir / "library"
    ensure_dir(library_output)
    Image.fromarray(prob.astype(np.float32)).save(library_output / f"{image_path.stem}_raw.tif")
    mask = prob >= float(config["inference"].get("threshold", LIBRARY_THRESHOLD))
    save_mask(mask, library_output / f"{image_path.stem}.png")
    return mask


def resolve_nnunet_cmd(cmd: str) -> List[str]:
    """Return the command list for an nnU-Net executable: on PATH, or next to the running Python interpreter; raises if not found."""
    path = shutil.which(cmd)
    if path:
        return [cmd]
    scripts_dir = Path(sys.executable).resolve().parent
    for candidate in (scripts_dir / cmd, scripts_dir / f"{cmd}.exe", scripts_dir / f"{cmd}.py"):
        if candidate.exists():
            if candidate.suffix == ".py":
                return [sys.executable, str(candidate)]
            return [str(candidate)]
    raise RuntimeError(f"Could not find {cmd}; activate an environment with nnunetv2 installed.")


def discover_nnunet_result(run_dir: Path) -> Tuple[int, str, str, str]:
    """Read (dataset id, trainer, plans identifier, configuration) from the first nnUNet_results/Dataset*/<trainer>__<plans>__<config> folder of a run."""
    results_root = run_dir / "nnUNet_results"
    datasets = sorted(path for path in results_root.glob("Dataset*_*/") if path.is_dir())
    if not datasets:
        raise FileNotFoundError(f"No nnU-Net dataset results found under {results_root}")

    dataset_dir = datasets[0]
    dataset_id = int(dataset_dir.name.split("_", 1)[0].replace("Dataset", ""))
    trainers = sorted(path for path in dataset_dir.iterdir() if path.is_dir() and "__" in path.name)
    if not trainers:
        raise FileNotFoundError(f"No nnU-Net trainer result folder found under {dataset_dir}")

    trainer_dir = trainers[0]
    parts = trainer_dir.name.split("__")
    if len(parts) < 3:
        raise RuntimeError(f"Unexpected nnU-Net result folder name: {trainer_dir.name}")

    trainer, plans, config = parts[0], parts[1], parts[2]
    return dataset_id, trainer, plans, config


def predict_adaptive(image_path: Path, run_dir: Path, out_dir: Path, device: str) -> np.ndarray:
    """Segment one image with an UNet/adaptive nnU-Net run (checkpoint_best.pth, fold all) and return a boolean mask.

    Stages the image as case00000_0000.png and calls `nnUNetv2_predict` with the
    run's own nnUNet_raw / nnUNet_preprocessed / nnUNet_results folders.
    """
    dataset_id, trainer, plans, config = discover_nnunet_result(run_dir)

    adaptive_output = out_dir / "adaptive"
    staged_input = adaptive_output / "nnunet_input"
    preds_raw = adaptive_output / "preds_raw"
    ensure_dir(staged_input)
    ensure_dir(preds_raw)

    staged_image = staged_input / "case00000_0000.png"
    Image.fromarray(load_sem_u8(image_path)).save(staged_image)

    env = dict(os.environ)
    env["nnUNet_raw"] = str(run_dir / "nnUNet_raw")
    env["nnUNet_preprocessed"] = str(run_dir / "nnUNet_preprocessed")
    env["nnUNet_results"] = str(run_dir / "nnUNet_results")
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""

    args = [
        "-d",
        str(dataset_id),
        "-c",
        config,
        "-f",
        "all",
        "-i",
        str(staged_input),
        "-o",
        str(preds_raw),
        "-chk",
        "checkpoint_best.pth",
        "-tr",
        trainer,
        "-p",
        plans,
        "-device",
        device,
    ]
    cmd = resolve_nnunet_cmd("nnUNetv2_predict") + args
    subprocess.run(cmd, env=env, check=True)

    pred_path = preds_raw / "case00000.png"
    if not pred_path.is_file():
        raise FileNotFoundError(f"Adaptive prediction was not written: {pred_path}")
    mask = np.asarray(Image.open(pred_path).convert("L"), dtype=np.uint8) > 0
    save_mask(mask, adaptive_output / f"{image_path.stem}.png")
    return mask


def compare_one_image(
    image_path: Path,
    local_run: Path,
    library_run: Path,
    adaptive_run: Path,
    output_root: Path,
    adaptive_device: str,
) -> Path:
    """Run the local, library and adaptive models on one SEM image and write the comparison into `output_root`/<stem>/.

    Writes masks, overlays, prediction_summary.csv, comparison_config.json and
    <stem>_comparison.png (the three overlays side by side); returns that PNG's path.
    """
    image_u8 = load_sem_u8(image_path)
    image_out = output_root / image_path.stem
    ensure_dir(image_out)

    metadata = {
        "image": str(image_path),
        "local_run": str(local_run),
        "library_run": str(library_run),
        "adaptive_run": str(adaptive_run),
        "adaptive_device": adaptive_device,
        "created_local": timestamp(),
        "host": platform.node(),
        "python": sys.executable,
    }
    (image_out / "comparison_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    masks = {
        "Local UNet++": predict_local(image_path, local_run, image_out),
        "Library UNet++": predict_library(image_path, library_run, image_out),
        "Adaptive nnU-Net": predict_adaptive(image_path, adaptive_run, image_out, adaptive_device),
    }

    rows = []
    panels = []
    for label, mask in masks.items():
        safe_label = label.lower().replace(" ", "_").replace("+", "p").replace("-", "_")
        mask_path = image_out / f"{safe_label}_mask.png"
        overlay_path = image_out / f"{safe_label}_overlay.png"
        save_mask(mask, mask_path)
        overlay = make_overlay(image_u8, mask)
        overlay.save(overlay_path)
        panels.append((label, overlay))
        rows.append(
            {
                "model": label,
                "mask_path": str(mask_path),
                "overlay_path": str(overlay_path),
                "positive_pixels": str(int(np.asarray(mask, dtype=bool).sum())),
            }
        )

    write_mapping_csv(rows, image_out / "prediction_summary.csv")
    comparison_path = image_out / f"{image_path.stem}_comparison.png"
    make_side_by_side(panels, comparison_path)
    return comparison_path


def parse_args() -> argparse.Namespace:
    """Parse the command line (--local-run, --library-run, --adaptive-run required; --image, --output-dir, --adaptive-device)."""
    parser = argparse.ArgumentParser(description="Compare local/library/adaptive UNet predictions.")
    parser.add_argument(
        "--image",
        action="append",
        default=None,
        help="SEM image to compare. Can be passed multiple times.",
    )
    parser.add_argument(
        "--local-run", required=True,
        help="Local run path or run folder name under UNet/local/models_UNetPP_lines.",
    )
    parser.add_argument(
        "--library-run", required=True,
        help="Library run path or run folder name under UNet/library/runs.",
    )
    parser.add_argument(
        "--adaptive-run", required=True,
        help="Adaptive (nnU-Net) run path or run folder name under UNet/adaptive.",
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Output root for comparison folders.")
    parser.add_argument(
        "--adaptive-device",
        choices=("cpu", "cuda", "mps"),
        default=ADAPTIVE_DEVICE,
        help="Device for nnU-Net adaptive inference. CPU is the safest default off compute nodes.",
    )
    return parser.parse_args()


def main() -> None:
    """Compare the three UNet branches on the chosen images and print the paths of the comparison figures."""
    args = parse_args()
    images = [abs_from_root(path) for path in (args.image or DEFAULT_IMAGES)]
    local_run = resolve_run_path("local", args.local_run)
    library_run = resolve_run_path("library", args.library_run)
    adaptive_run = resolve_run_path("adaptive", args.adaptive_run)
    output_root = abs_from_root(args.output_dir) / timestamp()
    ensure_dir(output_root)

    for path in [local_run, library_run, adaptive_run]:
        if not path.is_dir():
            raise NotADirectoryError(f"Model run folder not found: {path}")
    for image_path in images:
        if not image_path.is_file():
            raise FileNotFoundError(f"Input image not found: {image_path}")

    outputs = []
    for image_path in images:
        print(f"[compare] {image_path}")
        outputs.append(
            compare_one_image(
                image_path=image_path,
                local_run=local_run,
                library_run=library_run,
                adaptive_run=adaptive_run,
                output_root=output_root,
                adaptive_device=args.adaptive_device,
            )
        )

    print("\nComparison figures:")
    for output in outputs:
        print(f"  {output}")


if __name__ == "__main__":
    main()
