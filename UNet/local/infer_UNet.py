# -*- coding: utf-8 -*-
import argparse
import os
import time

os.environ["KERAS_BACKEND"] = "torch"

import unet_helpers as helpers
from unet_architecture import ARCH_MULTIRESUNET, ARCH_UNETPP, SegmentationUNet


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))

# =============================================================================
# USER CONFIG
# =============================================================================
# Valid values: "unet" or "unetpp".
# This is the model used when you do not pass `--model ...` on the CLI.
DEFAULT_MODEL = "unetpp"

CONTRAST_RANGE = (0.5, 99.5)
CHECKPOINT_PRIORITY = (
    "Checkpoint_Lowest_ValLoss.keras",
    "model_last.keras",
    "model.keras",  # legacy fallback for older local runs
)

# Mask folder used by the local helper/inference pipeline.
DEFAULT_MASK_DIR = os.path.join("Datasets", "raw", "masks", "unet_orientation", "merge_lines")

# Shared inference defaults.
DEFAULT_TILE_IMAGES = False
DEFAULT_THRESHOLD = 124
DEFAULT_WATERSHED_LINES = False
DEFAULT_MIN_DISTANCE = 4
DEFAULT_MANAGE_OVERLAP_MODE = 2
DEFAULT_USE_GPU = True

# Model-specific defaults. These keys are also the allowed `--model` values.
# Each model keeps its own default input candidates, checkpoint path,
# and inference output folder.
MODEL_CONFIGS = {
    "unet": {
        "label": "UNet",
        "architecture": ARCH_MULTIRESUNET,
        "input_candidates": (
            os.path.join("Datasets", "raw", "sem", "corrected_2"),
            os.path.join("Datasets", "raw", "sem", "corrected"),
        ),
        "models_dir": os.path.join("UNet", "local", "models_UNet_lines"),
        "images_dir": os.path.join("UNet", "local", "images_UNet_lines"),
        "default_output_dir": os.path.join(
            "Datasets",
            "processed",
            "unet",
            "local",
            "unet_lines",
        ),
        "min_overlap": 8,
        "fallback_filters": 32,
    },
    "unetpp": {
        "label": "UNetPP",
        "architecture": ARCH_UNETPP,
        "input_candidates": (
            os.path.join("Datasets", "raw", "sem", "corrected_2"),
            os.path.join("Datasets", "raw", "sem", "corrected", "processed"),
            os.path.join("Datasets", "raw", "sem", "corrected_1", "processed"),
            os.path.join("Datasets", "raw", "sem", "corrected"),
        ),
        "models_dir": os.path.join("UNet", "local", "models_UNetPP_lines"),
        "images_dir": os.path.join("UNet", "local", "images_UNetPP_lines"),
        "default_output_dir": os.path.join(
            "Datasets",
            "processed",
            "unet",
            "local",
            "unetpp_lines",
        ),
        "min_overlap": 3,
        "fallback_filters": 24,
    },
}


def parse_args():
    """Parse the command line (--model unet|unetpp, --input-dir, --output-dir, --model-path, --tile-images, --threshold, --min-overlap, --watershed-lines, --min-distance, --cpu)."""
    parser = argparse.ArgumentParser(
        description="Run local CNT_SEM U-Net or U-Net++ line inference."
    )
    parser.add_argument(
        "--model",
        choices=sorted(MODEL_CONFIGS.keys()),
        default=DEFAULT_MODEL,
        help="Which local architecture to run: unet or unetpp.",
    )
    parser.add_argument(
        "--input-dir",
        default=None,
        help="Optional repo-relative or absolute override for inference input.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional repo-relative or absolute override for inference output.",
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="Optional repo-relative or absolute path to a specific checkpoint.",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=DEFAULT_THRESHOLD,
        help="Binary threshold for saved PNG masks.",
    )
    parser.add_argument(
        "--min-overlap",
        type=int,
        default=None,
        help="Override the default tile overlap for the selected model.",
    )
    parser.add_argument(
        "--min-distance",
        type=int,
        default=DEFAULT_MIN_DISTANCE,
        help="Minimum distance used by watershed postprocessing.",
    )
    parser.add_argument(
        "--tile-images",
        action="store_true",
        default=DEFAULT_TILE_IMAGES,
        help="Force image tiling during inference.",
    )
    parser.add_argument(
        "--watershed-lines",
        action="store_true",
        default=DEFAULT_WATERSHED_LINES,
        help="Enable watershed-based line separation.",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU inference instead of GPU.",
    )
    return parser.parse_args()


def resolve_latest_checkpoint(model_dir_abs):
    """Pick the newest local run checkpoint, preferring best val-loss over latest."""
    if not os.path.isdir(model_dir_abs):
        return None

    run_dirs = [
        os.path.join(model_dir_abs, name)
        for name in os.listdir(model_dir_abs)
        if os.path.isdir(os.path.join(model_dir_abs, name))
    ]
    for run_dir in sorted(run_dirs, key=os.path.getmtime, reverse=True):
        for filename in CHECKPOINT_PRIORITY:
            candidate = os.path.join(run_dir, filename)
            if os.path.isfile(candidate):
                return candidate
    return None


def build_unet(args, model_path_abs):
    """Create a SegmentationUNet configured for inference (512x512 tiles) and return (unet, absolute input dir, absolute output dir); filters are read from the run's config when available."""
    model_cfg = MODEL_CONFIGS[args.model]
    input_dir_abs = helpers.to_abs_path(
        ROOT_DIR,
        args.input_dir
        if args.input_dir is not None
        else os.path.relpath(
            helpers.resolve_first_existing_path(ROOT_DIR, *model_cfg["input_candidates"]),
            ROOT_DIR,
        ),
    )
    output_dir_abs = helpers.to_abs_path(
        ROOT_DIR,
        args.output_dir if args.output_dir is not None else model_cfg["default_output_dir"],
    )
    mask_dir_abs = helpers.to_abs_path(ROOT_DIR, DEFAULT_MASK_DIR)
    model_dir_abs = helpers.to_abs_path(ROOT_DIR, model_cfg["models_dir"])
    image_dir_abs = helpers.to_abs_path(ROOT_DIR, model_cfg["images_dir"])

    helpers.ensure_dirs(output_dir_abs, model_dir_abs, image_dir_abs)

    unet = SegmentationUNet(
        root_dir=ROOT_DIR,
        image_dir=input_dir_abs,
        mask_dir=mask_dir_abs,
        architecture=model_cfg["architecture"],
    )
    unet.image_shape = (512, 512)
    unet.model_dir = model_dir_abs
    unet.preview_root = image_dir_abs
    unet.prefix = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())
    unet.preview_dir = os.path.join(unet.preview_root, unet.prefix)
    helpers.ensure_dirs(unet.preview_dir)
    unet.contrast_optimization_range = CONTRAST_RANGE

    inferred_filters = None
    if model_path_abs is not None:
        inferred_filters = helpers.read_initial_filters_from_config(os.path.dirname(model_path_abs))
    unet.filters = (
        inferred_filters if inferred_filters is not None else model_cfg["fallback_filters"]
    )
    return unet, input_dir_abs, output_dir_abs


def should_use_gpu(args):
    """Use GPU only when requested and the active Torch backend can actually see CUDA."""
    if args.cpu or not DEFAULT_USE_GPU:
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def inference_params(args):
    """Collect the inference settings into a dict for the output readme."""
    return {
        "KERAS_BACKEND": os.environ.get("KERAS_BACKEND", ""),
        "model": args.model,
        "tile_images": args.tile_images,
        "threshold": args.threshold,
        "watershed_lines": args.watershed_lines,
        "min_distance": args.min_distance,
        "min_overlap": (
            args.min_overlap
            if args.min_overlap is not None
            else MODEL_CONFIGS[args.model]["min_overlap"]
        ),
        "manage_overlap_mode": DEFAULT_MANAGE_OVERLAP_MODE,
        "use_gpu": should_use_gpu(args),
        "contrast_range": CONTRAST_RANGE,
    }


def main():
    """Run local U-Net / U-Net++ inference on a folder of SEM images.

    Uses --model-path or the newest local checkpoint, writes raw probability maps
    (<stem>_raw.tif), segmented masks and overlays, plus a readme with the settings.
    """
    args = parse_args()
    model_cfg = MODEL_CONFIGS[args.model]
    model_dir_abs = helpers.to_abs_path(ROOT_DIR, model_cfg["models_dir"])

    if args.model_path:
        model_path_abs = helpers.to_abs_path(ROOT_DIR, args.model_path)
        if model_path_abs is not None and not os.path.isfile(model_path_abs):
            raise FileNotFoundError(f"Requested model checkpoint not found: {model_path_abs}")
    else:
        model_path_abs = resolve_latest_checkpoint(model_dir_abs)
        if model_path_abs is None:
            raise FileNotFoundError(
                f"No local {args.model} checkpoint found under {model_dir_abs}. "
                "Pass --model-path to use a specific checkpoint."
            )

    unet, input_dir_abs, output_dir_abs = build_unet(args, model_path_abs)
    if not input_dir_abs or not os.path.isdir(input_dir_abs):
        raise NotADirectoryError(f"Input directory not found: {input_dir_abs}")

    readme_title = f"{model_cfg['label']} Lines Inference"
    params = inference_params(args)
    helpers.write_inference_readme(
        output_dir_abs,
        readme_title,
        model_path_abs,
        unet.model_dir,
        unet.filters,
        params,
        status="STARTED",
        early=True,
    )

    print(f"[local-{args.model}] Inference run.")
    if model_path_abs is None:
        print(f"  Using most recent model from : {unet.model_dir}")
        model_arg = None
    else:
        print(f"  Using model : {model_path_abs}")
        model_arg = model_path_abs

    print(f"  Input dir   : {input_dir_abs}")
    print(f"  Output dir  : {output_dir_abs}")
    print(f"  Use GPU     : {should_use_gpu(args)}")

    unet.run_inference(
        files=input_dir_abs,
        output_directory=output_dir_abs,
        model=model_arg,
        tile_images=args.tile_images,
        threshold=args.threshold,
        watershed_lines=args.watershed_lines,
        min_distance=args.min_distance,
        min_overlap=(
            args.min_overlap
            if args.min_overlap is not None
            else model_cfg["min_overlap"]
        ),
        manage_overlap_mode=DEFAULT_MANAGE_OVERLAP_MODE,
        use_gpu=should_use_gpu(args),
    )

    overlay_raw_dir = os.path.join(output_dir_abs, "overlay_raw")
    overlay_bin_dir = os.path.join(output_dir_abs, "overlay_binary")
    helpers.create_raw_prediction_overlays(input_dir_abs, output_dir_abs, overlay_raw_dir)
    helpers.create_binary_overlays(input_dir_abs, output_dir_abs, overlay_bin_dir, threshold=args.threshold)

    helpers.write_inference_readme(
        output_dir_abs,
        readme_title,
        model_path_abs,
        unet.model_dir,
        unet.filters,
        params,
        status="COMPLETED",
        early=False,
    )


if __name__ == "__main__":
    main()
