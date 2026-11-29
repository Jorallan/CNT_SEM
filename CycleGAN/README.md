# CycleGAN: mask to synthetic SEM

Trains a CycleGAN between real SEM tiles (domain A) and binary CNT mask tiles
(domain B), then uses the B-to-A generator to turn masks into synthetic SEM
images. The synthetic images, paired with their source masks, are the training
data for the segmentation networks in `UNet/`.

## Folders

| Folder | Content |
|---|---|
| `h5/` | Current implementation (weights-only `.weights.h5` checkpoints, hinge loss, spectral norm, realism-scored checkpoints). |
| `keras/` | Earlier implementation (LSGAN, serialised `.keras` models). |
| `plot_cyclegan_runs.py` | Plots checkpoint scores of finished runs from `CycleGAN/Models/`. |

Each variant has its own `config.yaml`; paths in it are relative to the repo root.

## Requirements

A GPU is recommended. Install from the repo root:

```bash
pip install -r CycleGAN/requirements.txt
```

Both variants run Keras 3 on the PyTorch backend (`KERAS_BACKEND=torch` is set by the scripts).

## Inputs

Set these in `CycleGAN/h5/config.yaml` under `paths:`:

- `raw_sem`: folder of real SEM images, default `Datasets/raw/sem/corrected_2`.
- `raw_masks_bw`: folder of binary masks, default `Datasets/raw/masks/unet_orientation_7/merge_full`.

Masks come from `tools/generate_unet_orientation_training_data.py`
(see the root README); the `Datasets/` folder is not part of the repository.

## Start

Always launch from the repo root.

```bash
# 1. Train. Tiles are built into CycleGAN/data/{trainA,testA,trainB,testB}.
python CycleGAN/h5/run_CycleGAN.py

# 2. Generate synthetic SEM from masks (B -> A).
#    With no --model, the newest checkpoint under CycleGAN/Models is used.
python CycleGAN/h5/CycleGAN_B2A.py \
    --mask-dir Datasets/raw/masks/<mask_set>/merge_full \
    --out-dir  Datasets/nn_UNet_training/<set>/sem \
    --model    CycleGAN/Models/<run>/final.weights.h5

# Optional: translate any folder in either direction (A = SEM, B = mask).
python CycleGAN/h5/CycleGAN_Inf_h5.py <input_dir> <output_dir> --domain B --model <checkpoint>
```

The config file location can be overridden with the `CYCLEGAN_CONFIG_PATH`
environment variable. To use the Keras variant instead:

```bash
python CycleGAN/keras/run_CycleGAN.py --config CycleGAN/keras/config.yaml
python CycleGAN/keras/CycleGAN_Inference.py <input_dir> <output_dir>
```

## Outputs

- `CycleGAN/Models/<timestamp>/`: config copy, training log, top-k checkpoints
  (`ckpt_epoch-NNNN_ckptscore-X.XXXXXX.weights.h5`, lower score is better) and `final.weights.h5`.
- `CycleGAN/data/`: generated training tiles.
- Inference writes the synthetic SEM images to the chosen output folder.

Training runs are always fresh; there is no resume. `Models/` and `data/` are ignored by git.
