# Repo Summary

## What This Repo Is

`CNT_SEM` is a research workspace for carbon nanotube (CNT) SEM data. It combines:

1. CNT mask generation
2. SEM-style image synthesis
3. CycleGAN translation experiments
4. U-Net style line segmentation
5. Annotation and postprocessing tools

It is a multi-workflow experiment repo rather than a single packaged library.

## Current Top-Level Layout

```text
CNT_SEM/
├── CycleGAN/
│   ├── h5/          ← canonical h5 implementation
│   └── keras/       ← older Keras-serialized implementation
├── Datasets/        ← gitignored
├── FiberAnnotator/
├── UNet/
│   ├── adaptive/
│   ├── comparison.py
│   ├── library/
│   └── local/
├── WGAN/            ← gitignored
├── repo_summary.md
└── tools/
```

## Main Areas

### `Datasets/`

The shared data root for raw SEM images, masks, intermediate tiles, and processed outputs.

- `raw/`: source SEM images and mask datasets
- `interm/`: cached tiling and annotation intermediates
- `processed/`: generated SEM, predictions, and experiment outputs

### `CycleGAN/`

Two canonical implementations, plus runtime output folders (gitignored).

- `h5/` — current implementation. Hinge loss, spectral norm, structural loss, config persistence. Entry point: `CycleGAN/h5/run_CycleGAN.py`.
- `keras/` — older LSGAN/Keras-serialized implementation. Entry point: `CycleGAN/keras/run_CycleGAN.py`.
- `data/`, `Models/`, `images/` — runtime outputs, gitignored.

### `WGAN/`

The old `CycleGAN/1_WGAN` branch now lives at the repo top level.

Key entry points:

- [run_wgan.py](/home/allanoah/repos/CNT_SEM/WGAN/run_wgan.py)
- [WGAN.py](/home/allanoah/repos/CNT_SEM/WGAN/WGAN.py)
- [generate_wgan_masks.py](/home/allanoah/repos/CNT_SEM/WGAN/generate_wgan_masks.py)

### `UNet/local/`

The self-contained local Keras/Torch-backend U-Net branch. This is the
repo-local architecture path for the original MultiResUNet-style model and the
local U-Net++ implementation.

Key files:

- [train_UNet.py](/home/allanoah/repos/CNT_SEM/UNet/local/train_UNet.py)
- [infer_UNet.py](/home/allanoah/repos/CNT_SEM/UNet/local/infer_UNet.py)
- [train_UNet.slurm](/home/allanoah/repos/CNT_SEM/UNet/local/train_UNet.slurm)
- [unet_architecture.py](/home/allanoah/repos/CNT_SEM/UNet/local/unet_architecture.py)
- [unet_helpers.py](/home/allanoah/repos/CNT_SEM/UNet/local/unet_helpers.py)
- [data_augmentation.py](/home/allanoah/repos/CNT_SEM/UNet/local/data_augmentation.py)

This branch keeps the repo-local architecture and helper logic together in one folder.
`train_UNet.py` and `infer_UNet.py` both accept `--model unet|unetpp`, with built-in CNT_SEM-relative defaults.
Local training now keeps only two Keras checkpoints per run: `Checkpoint_Lowest_ValLoss.keras`
for the lowest validation loss and `model_last.keras` for the latest/final epoch.
Local inference auto-selects the newest valid checkpoint in the selected model
folder unless `--model-path` is supplied. It prefers `Checkpoint_Lowest_ValLoss.keras`,
then `model_last.keras`, with `model.keras` only kept as a legacy fallback.

Current inference defaults:

| Setting | Default |
|---|---|
| Input SEM folder | `Datasets/raw/sem/corrected_2` |
| UNet output folder | `Datasets/processed/unet/local/unet_lines` |
| UNet++ output folder | `Datasets/processed/unet/local/unetpp_lines` |
| CPU/GPU | GPU only if Torch reports CUDA is available; pass `--cpu` to force CPU |

### `UNet/library/`

The package-based U-Net branch built around external segmentation libraries,
currently `segmentation_models_pytorch`.

Key files:

- [train_UNet.py](/home/allanoah/repos/CNT_SEM/UNet/library/train_UNet.py)
- [infer_UNet.py](/home/allanoah/repos/CNT_SEM/UNet/library/infer_UNet.py)
- [train_UNet.slurm](/home/allanoah/repos/CNT_SEM/UNet/library/train_UNet.slurm)
- [package_helpers.py](/home/allanoah/repos/CNT_SEM/UNet/library/package_helpers.py)
- [config.json](/home/allanoah/repos/CNT_SEM/UNet/library/config.json)
- [requirements.txt](/home/allanoah/repos/CNT_SEM/UNet/library/requirements.txt)

This branch is for standard library models such as `Unet` and `UnetPlusPlus`.
`train_UNet.py` uses `config.json` for training paths, model architecture,
augmentation, and training parameters. `infer_UNet.py` auto-selects the newest
valid run under `UNet/library/runs` unless `--run` or `--checkpoint` is supplied.
It reads architecture/tile settings from the checkpoint and uses the current
`config.json` for default inference input/output paths.

Current inference defaults:

| Setting | Default |
|---|---|
| Input SEM folder | `Datasets/raw/sem/corrected_2` |
| Output folder | `Datasets/processed/unet/library/unetpp_lines` |
| Checkpoint priority | `best.pt`, then `last.pt` |
| CPU/GPU | `--device auto` uses CUDA if available, otherwise CPU |

### `UNet/adaptive/`

The nnU-Net based branch.

Key entry points:

- [train_nnunet_lines.py](/home/allanoah/repos/CNT_SEM/UNet/adaptive/train_nnunet_lines.py)
- [inference_nnunet_lines.py](/home/allanoah/repos/CNT_SEM/UNet/adaptive/inference_nnunet_lines.py)
- [train_nnunet_lines.slurm](/home/allanoah/repos/CNT_SEM/UNet/adaptive/train_nnunet_lines.slurm)

`inference_nnunet_lines.py` now accepts CLI overrides for `--run-dir`,
`--input-dir`, `--output-root`, `--device`, and `--checkpoint`. If no run folder
is supplied, it auto-selects the newest adaptive run containing `nnUNet_raw`,
`nnUNet_preprocessed`, and `nnUNet_results`.

Current inference defaults:

| Setting | Default |
|---|---|
| Input SEM folder | `Datasets/raw/sem/corrected_2` |
| Output root | `Datasets/processed/unet/adaptive/nnunet_lines` |
| Output structure | Timestamped `nnunet_infer_*` folder with staged input, raw preds, 0/255 masks, overlays, renamed predictions, README, config, and mapping CSV |
| Device | `cuda` by default for GPU nodes; pass `--device cpu` on login/head nodes |

### `UNet/comparison.py`

Comparison utility for visually checking different UNet branches on the same
SEM image or image set. It currently supports the local U-Net++ checkpoint,
the library U-Net++ checkpoint, and the adaptive nnU-Net checkpoint and writes
side-by-side overlay figures under `UNet/comparisons/`.

### `FiberAnnotator/`

The annotation and spline-editing utility area.

### `tools/`

Repo-level preprocessing and analysis scripts. This is separate from the old deleted `CycleGAN/tools`.

## Recommended Entry Points

- WGAN workflow: `WGAN/run_wgan.py` (directory is gitignored — local only)
- CycleGAN training (h5): [CycleGAN/h5/run_CycleGAN.py](/home/allanoah/repos/CNT_SEM/CycleGAN/h5/run_CycleGAN.py)
- CycleGAN training (keras): [CycleGAN/keras/run_CycleGAN.py](/home/allanoah/repos/CNT_SEM/CycleGAN/keras/run_CycleGAN.py)
- Local U-Net training/inference: [UNet/local/train_UNet.py](/home/allanoah/repos/CNT_SEM/UNet/local/train_UNet.py) and [UNet/local/infer_UNet.py](/home/allanoah/repos/CNT_SEM/UNet/local/infer_UNet.py)
- Library U-Net training/inference: [UNet/library/train_UNet.py](/home/allanoah/repos/CNT_SEM/UNet/library/train_UNet.py) and [UNet/library/infer_UNet.py](/home/allanoah/repos/CNT_SEM/UNet/library/infer_UNet.py)
- nnU-Net workflow: [UNet/adaptive/train_nnunet_lines.py](/home/allanoah/repos/CNT_SEM/UNet/adaptive/train_nnunet_lines.py) and [UNet/adaptive/inference_nnunet_lines.py](/home/allanoah/repos/CNT_SEM/UNet/adaptive/inference_nnunet_lines.py)
- UNet comparison figures: [UNet/comparison.py](/home/allanoah/repos/CNT_SEM/UNet/comparison.py)
- Annotation tools: [FiberAnnotator/README.md](/home/allanoah/repos/CNT_SEM/FiberAnnotator/README.md)

## Environment / Dependencies

The active environment appears to be `py_gpu`.

Important installed dependencies include:

- `torch 2.3.1+cu118`
- `torchvision 0.18.1+cu118`
- `keras 3.12.0`
- `numpy 2.2.6`
- `opencv-python`
- `scipy`
- `scikit-image`
- `PyYAML`
- `nnunetv2`
- `segmentation_models_pytorch 0.5.0`
- `albumentations 2.0.8`
- `timm 1.0.22`

Branch-specific notes:

- `UNet/local` uses Keras 3 with `KERAS_BACKEND=torch`
- `UNet/library` uses PyTorch plus `segmentation_models_pytorch` and `albumentations`
- `UNet/adaptive` relies on `nnunetv2`
- All UNet inference scripts resolve default paths relative to the CNT_SEM repo root.

## Current Notes

- `UNet/local` is self-contained inside its own folder.
- `UNet/library` no longer needs the old `CycleGAN/UNet_package` path layout.
- `UNet/adaptive` replaces the old `CycleGAN/nnunet` location.
- `WGAN/` replaces the old `CycleGAN/1_WGAN` location.
- `CycleGAN/tools` has been removed.
- `UNet/library/.vendor` still exists from earlier package smoke tests and is large; it is no longer needed for normal use now that the required packages are installed in `py_gpu`.
- A one-image inference smoke test passed on `sem_full_00001.tif` for `UNet/local`, `UNet/library`, and `UNet/adaptive` on 2026-04-21.

## Bottom Line

The repo is now organized by workflow:

- `CycleGAN/` for CycleGAN branches
- `WGAN/` for mask-generation GAN work
- `UNet/local` for the local architecture branch
- `UNet/library` for external-model-package experiments
- `UNet/adaptive` for nnU-Net
- `Datasets/` for shared data
- `FiberAnnotator/` for annotation tooling
