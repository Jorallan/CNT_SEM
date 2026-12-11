# UNet/library

Package-based segmentation experiments for CNT SEM line masks.

This folder is intentionally separate from `UNet/local`:

- `UNet/local` keeps the current local Keras/Torch-backed workflow.
- `UNet/library` is the clean experiment branch for standard external packages.

## Chosen package stack

Primary backend:

- `segmentation_models_pytorch`
- `albumentations`

Why this stack:

- `segmentation_models_pytorch` provides both `Unet` and `UnetPlusPlus`.
- It supports `in_channels=1`, which fits grayscale SEM images directly.
- It provides pretrained encoder backbones through a standard PyTorch API.
- It keeps the architecture dependency external, similar in spirit to `nnunet`.

Official references:

- SMP quick start and `in_channels=1`: https://github.com/qubvel-org/segmentation_models.pytorch
- SMP model docs (`Unet`, `Unet++`): https://smp.readthedocs.io/en/stable/models.html
- Albumentations grayscale FAQ: https://albumentations.ai/docs/faq/

## Suggested starting points

Good first experiments for filament-like SEM masks:

1. `unetplusplus` with `resnet34`
2. `unet` with `resnet34`
3. `unetplusplus` with a stronger `timm` encoder after the baseline is stable

Start with `resnet34` before larger encoders; it is a safer baseline for limited data and long thin structures (`config.json` ships with `resnet50`).

## Included scripts

- `train_UNet.py`
  Trains a binary line-segmentation model with on-the-fly augmentation.
- `infer_UNet.py`
  Runs tiled inference and writes raw maps, binary masks, and overlays.
- `package_helpers.py`
  Local helpers for SEM/mask pairing, resizing, tiling, and overlays.
- `config.json`
  The single editable experiment configuration for this branch.
- `requirements.txt`
  Package requirements for this folder.

## Install

Create a fresh environment, then install:

```bash
pip install -r UNet/library/requirements.txt
```

## Run

Train:

```bash
python UNet/library/train_UNet.py --config UNet/library/config.json
```

Slurm:

```bash
sbatch UNet/library/train_UNet.slurm
```

Infer:

```bash
python UNet/library/infer_UNet.py \
  --checkpoint UNet/library/runs/<run_name>/best.pt
```

## Notes

- The dataset matcher pairs SEM images and masks by numeric tile id, not exact filename.
- Masks are resized to the SEM image geometry with nearest-neighbor resampling when needed.
- This scaffold is meant for experiments, not as a drop-in replacement for the current `UNet/local` outputs.
