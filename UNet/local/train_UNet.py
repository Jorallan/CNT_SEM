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

# `--image-dir` is required. `--mask-dir` defaults to this folder.
DEFAULT_REL_MASK_DIR = os.path.join(
    "Datasets",
    "raw",
    "masks",
    "unet_orientation_7",
    "merge_lines",
)

# Shared training defaults.
CONTRAST_RANGE = (0.5, 99.5)
DEFAULT_BATCH_SIZE = 1
DEFAULT_PREVIEW_EVERY = 10
DEFAULT_SAVE_EVERY = 0

# Model-specific defaults. These keys are also the allowed `--model` values.
# Each model keeps its own default checkpoint folder and preview folder.
MODEL_CONFIGS = {
    "unet": {
        "label": "UNet",
        "architecture": ARCH_MULTIRESUNET,
        "models_dir": os.path.join("UNet", "local", "models_UNet_lines"),
        "images_dir": os.path.join("UNet", "local", "images_UNet_lines"),
        "epochs": 750,
        "learning_rate": 1e-4,
        "filters": 32,
    },
    "unetpp": {
        "label": "UNetPP",
        "architecture": ARCH_UNETPP,
        "models_dir": os.path.join("UNet", "local", "models_UNetPP_lines"),
        "images_dir": os.path.join("UNet", "local", "images_UNetPP_lines"),
        "epochs": 500,
        "learning_rate": 2e-4,
        "filters": 24,
    },
}


def parse_args():
    """Parse the command line (--model, --image-dir required; --mask-dir, --models-dir, --images-dir, --epochs, --batch-size, --learning-rate, --filters, --preview-every, --samples-per-epoch)."""
    parser = argparse.ArgumentParser(
        description="Train the local CNT_SEM U-Net or U-Net++ line model."
    )
    parser.add_argument(
        "--model",
        choices=sorted(MODEL_CONFIGS.keys()),
        default=DEFAULT_MODEL,
        help="Which local architecture to train: unet or unetpp.",
    )
    parser.add_argument(
        "--image-dir",
        required=True,
        help="Repo-relative or absolute directory with input SEM images.",
    )
    parser.add_argument(
        "--mask-dir",
        default=DEFAULT_REL_MASK_DIR,
        help="Repo-relative or absolute directory with target masks.",
    )
    parser.add_argument(
        "--models-dir",
        default=None,
        help="Optional repo-relative or absolute override for checkpoint output.",
    )
    parser.add_argument(
        "--images-dir",
        default=None,
        help="Optional repo-relative or absolute override for preview output.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override the default epoch count for the selected model.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Batch size.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Override the default learning rate for the selected model.",
    )
    parser.add_argument(
        "--filters",
        type=int,
        default=None,
        help="Override the default initial filter count for the selected model.",
    )
    parser.add_argument(
        "--preview-every",
        type=int,
        default=DEFAULT_PREVIEW_EVERY,
        help="Write preview images every N epochs.",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=DEFAULT_SAVE_EVERY,
        help=(
            "Deprecated compatibility option. Periodic epoch checkpoints are no "
            "longer written; local training keeps only best val-loss and latest."
        ),
    )
    parser.add_argument(
        "--samples-per-epoch",
        type=int,
        default=None,
        help="Optional override for on-the-fly augmented samples per epoch.",
    )
    return parser.parse_args()


def build_unet(args, sem_dir: str, mask_dir: str, models_dir: str, images_dir: str) -> SegmentationUNet:
    """Create a SegmentationUNet for training from the command-line arguments and the per-model defaults (epochs, learning rate, filters); returns it with a timestamped run prefix."""
    model_cfg = MODEL_CONFIGS[args.model]
    run_prefix = time.strftime(
        f"%Y-%m-%d_%H-%M-%S_{args.model}_lines",
        time.localtime(),
    )
    unet = SegmentationUNet(
        root_dir=ROOT_DIR,
        image_dir=sem_dir,
        mask_dir=mask_dir,
        architecture=model_cfg["architecture"],
    )
    unet.image_shape = (512, 512)
    unet.model_dir = models_dir
    unet.preview_root = images_dir
    unet.prefix = run_prefix
    unet.preview_dir = os.path.join(unet.preview_root, unet.prefix)
    helpers.ensure_dirs(unet.model_dir, unet.preview_dir)

    unet.use_dataloader = True
    unet.contrast_optimization_range = CONTRAST_RANGE
    unet.batch_size = args.batch_size
    unet.epochs = args.epochs if args.epochs is not None else model_cfg["epochs"]
    unet.learning_rate = (
        args.learning_rate if args.learning_rate is not None else model_cfg["learning_rate"]
    )
    unet.filters = args.filters if args.filters is not None else model_cfg["filters"]
    unet.lr_decay = "STEP_DECAY"
    unet.preview_every_n_epochs = args.preview_every
    unet.num_preview_images = 1
    # Keep checkpoint storage small and predictable: one best val-loss model
    # plus one latest/final model. `--save-every` is parsed only so older
    # commands do not break.
    unet.save_model_every_n_epochs = 0
    unet.early_stop_patience_dice = 0
    unet.augmentation_factor = 1
    unet.samples_per_epoch = args.samples_per_epoch
    return unet


def main():
    """Train the local U-Net / U-Net++ on --image-dir / --mask-dir; writes a run folder with best-val-loss and latest checkpoints, a training log and a config dump."""
    args = parse_args()
    model_cfg = MODEL_CONFIGS[args.model]

    sem_dir = helpers.to_abs_path(ROOT_DIR, args.image_dir)
    mask_dir = helpers.to_abs_path(ROOT_DIR, args.mask_dir)
    models_dir = helpers.to_abs_path(
        ROOT_DIR,
        args.models_dir if args.models_dir is not None else model_cfg["models_dir"],
    )
    images_dir = helpers.to_abs_path(
        ROOT_DIR,
        args.images_dir if args.images_dir is not None else model_cfg["images_dir"],
    )
    helpers.ensure_dirs(models_dir, images_dir)

    if not sem_dir or not os.path.isdir(sem_dir):
        raise NotADirectoryError(f"Input SEM directory not found: {sem_dir}")
    if not mask_dir or not os.path.isdir(mask_dir):
        raise NotADirectoryError(f"Mask directory not found: {mask_dir}")

    unet = build_unet(args, sem_dir, mask_dir, models_dir, images_dir)
    config_path = helpers.dump_run_config(
        unet,
        "lines_training",
        ROOT_DIR,
        sem_dir,
        CONTRAST_RANGE,
        {
            "image_dir": sem_dir,
            "mask_dir": mask_dir,
            "architecture": args.model,
        },
    )

    print(f"[local-{args.model}] Fresh training run.")
    print(f"  Input SEM dir : {sem_dir}")
    print(f"  Mask dir      : {mask_dir}")
    print(f"  Models dir    : {unet.model_dir}")
    print(f"  Images dir    : {unet.preview_root}")
    print(f"  Run prefix    : {unet.prefix}")
    print(f"  Config        : {config_path}")
    unet.run_training()


if __name__ == "__main__":
    main()
