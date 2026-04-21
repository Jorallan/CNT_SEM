# CycleGAN Pipeline

This folder contains the full adversarial generation pipeline used to produce synthetic SEM images from CNT masks and optional reverse-path segmentation.

## Components

### 1. **CycleGAN.py**
Pure PyTorch implementation of CycleGAN with:
- A→B and B→A translation
- Optional skip connections
- Optional Gaussian noise, identity losses, resize-conv

### 2. **HelperFunctions.py**
Preprocessing utilities:
- SEM tiling into trainA/testA
- Mask tiling into trainB/testB
- Data sanitation (resizing, dtype normalization)

### 3. **StartProcess.py**
The main orchestrator script coordinating all steps:

| Step | Description |
|------|-------------|
| 0    | Initialize folders, prepare SEM tiles |
| 0b   | Tile masks + NPZ into trainB and label tiles |
| 0c   | Sanitize datasets (ensure 8-bit, fixed size) |
| 3    | Train CycleGAN |
| 4    | Generate synthetic SEM images |
| 5    | Copy synthetic pairs / postprocess segmentation |
| 5b   | Create training pairs for instance UNet |
| 6    | (Legacy) UNet instance segmentation – deprecated in your new repo |

Output folders are automatically written to:
datasets/processed/cyclegan/
├── mask_cyclegan/
├── sem_cyclegan/
├── sem_cyclegan_tiles/
└── sem_unet_binary/

## Dependencies

- PyTorch
- Keras (torch backend)
- OpenCV
- NumPy

It is recommended to run this pipeline inside `.venv_sem`.

## Notes

- CycleGAN training uses reproducible dataset tiling under `datasets/interm/`.
- All raw inputs are loaded exclusively from `datasets/raw/`.
- The pipeline no longer handles instance UNet training (moved to DetectronSeg system).
