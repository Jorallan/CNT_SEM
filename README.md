# CNT_SEM

Tools for turning scanning electron microscope (SEM) images of carbon nanotube (CNT) films into segmentations. The pipeline has four stages:

1. a synthetic mask generator (`tools/generate_unet_orientation_training_data.py`) draws CNT bundle masks calibrated to one annotated field of view;
2. a CycleGAN (`CycleGAN/`) translates those masks into realistic synthetic SEM images (alternatively the physics-style renderer `SyntheticSEM`, see below);
3. U-Net / U-Net++ / nnU-Net models (`UNet/`) are trained on the synthetic image and mask pairs and predict on real SEM images;
4. an annotation tool (`FiberAnnotator/`) and calibration scripts (`tools/calibration/`) produce manual ground truth and score the result.

[CODE_GUIDE.md](CODE_GUIDE.md) maps every module, entry point and data format.

The repository is organised by workflow, not as an installable package: there is no `pyproject.toml`, `setup.py` or console-script entry point, so nothing is installed and every command below is `python <path/to/script>.py ...` run from the repository root (`python <script>.py --help` lists the options of any of them; `CycleGAN/h5/run_CycleGAN.py` is the exception, it starts training immediately and takes no arguments). The one module-style command is `python -m synthsem` for the optional SyntheticSEM renderer (see below).

## Layout

| Folder | Purpose |
|---|---|
| `tools/` | Mask generator (`generate_unet_orientation_training_data.py`), SEM normalisation (`SemImagesProcessing.py`, `preprocess_sem_and_stats.py`), mask post-processing (`postprocess_masks.py`), interactive mask editor (`mask_edit.py`), `preview.py`, `stage_real_pairs.py`, `extract_cyclegan_configs.py`, shared I/O in `common_io.py`. |
| `CycleGAN/` | Mask-to-SEM CycleGAN, `h5/` (current) and `keras/` (earlier). See [CycleGAN/README.md](CycleGAN/README.md). |
| `UNet/` | Line segmentation: `local/` (Keras on PyTorch), `library/` (segmentation_models_pytorch), `adaptive/` (nnU-Net v2), `comparison.py`. |
| `SyntheticSEM/` | Optional renderer that turns the generator's `instances/*.json` into SEM-style images without a neural network. Separate repository; listed in `.gitignore` here, so it is only present if you copy it in. |
| `FiberAnnotator/` | Tk tool for manually annotating fibres; its output is the calibration ground truth. See [FiberAnnotator/README.md](FiberAnnotator/README.md). |
| `tools/calibration/` | Measures how close synthetic masks are to real annotations and scores predictions. See [tools/calibration/README.md](tools/calibration/README.md). |
| `tests/` | Fast smoke tests (imports, `--help`, network builders). |
| `LICENSE`, `requirements*.txt`, `pytest.ini` | MIT licence; core and test dependencies; test configuration. |
| `Datasets/` | Data root (raw, intermediate, processed). Not in the repository; create it locally. |

## Install

Python 3.10 or newer; a GPU for training (inference also runs on CPU).

```bash
pip install -r requirements.txt                 # core: tools, calibration, CycleGAN, UNet/local
pip install -r UNet/library/requirements.txt    # UNet/library (segmentation_models_pytorch)
pip install -r UNet/adaptive/requirements.txt   # UNet/adaptive (nnU-Net v2)
pip install -r requirements-dev.txt             # core + pytest
```

`CycleGAN/requirements.txt` holds the pinned versions used for CycleGAN training. `UNet/local` and the CycleGAN code use Keras 3 with `KERAS_BACKEND=torch`. FiberAnnotator has its own `environment.yml` (it needs Tk, which is part of most Python installs; on Debian/Ubuntu install `python3-tk`).

### Dependencies

| File | Packages (lower bounds) | Used by |
|---|---|---|
| `requirements.txt` | numpy 1.26, scipy 1.11, scikit-image 0.22, opencv-python 4.8, Pillow 10, matplotlib 3.8, PyYAML 6, pandas 2.0, tqdm 4.66, torch 2.3, keras 3.5 | `tools/`, `tools/calibration/`, `CycleGAN/`, `UNet/local`, `FiberAnnotator/`, tests |
| `requirements-dev.txt` | the above plus pytest 8 | tests |
| `UNet/library/requirements.txt` | torch 2.3, torchvision 0.18, segmentation-models-pytorch 0.4, albumentations 1.4, opencv-python-headless 4.8, numpy, Pillow, tqdm | `UNet/library`, `UNet/comparison.py` |
| `UNet/adaptive/requirements.txt` | nnunetv2 2, torch 2.3, Pillow, numpy | `UNet/adaptive`, `tools/calibration/sweep_decision_threshold.py` |
| `CycleGAN/requirements.txt` | numpy 1.26, tensorflow 2.17, torch 2.3, keras 3.5, scikit-image 0.24, Pillow 10.4, scipy 1.14, opencv-python 4.10, matplotlib 3.9, tqdm 4.66, opensimplex 0.4.5, torchmetrics[image] 1.2 | pinned set used for CycleGAN training |
| optional | tensorflow (only with `KERAS_BACKEND=tensorflow`), torchmetrics[image] (CycleGAN checkpoint realism score), ruamel.yaml (YAML fallback in `tools/extract_cyclegan_configs.py`) | |

Tested environment: Python 3.12, numpy 2.4, torch 2.5, keras 3.12, scikit-image 0.25, pandas 2.3 (the `python -m pytest -q` run below used it). `SyntheticSEM/requirements.txt` (numpy, scipy, Pillow, tifffile) is separate.

## Quick start

Everything lives under `Datasets/` in the repository root (ignored by git): `raw/sem/<set>/` real SEM images, `raw/masks/<set>/` generated masks (`merge_full`, `merge_lines`, ...), `nn_UNet_training/<set>/` synthetic SEM and mask pairs, `processed/` annotations, calibration reports and inference output. Default folder names are set at the top of each script or in its `config.yaml` / `config.json`. Each script prints its options with `--help`.

**0. Normalise the real SEM images** (optional; puts all captures on one pixel scale using the field width in the file name or TIFF metadata).

```bash
python tools/SemImagesProcessing.py --input Datasets/raw/sem/raw --output Datasets/raw/sem/corrected_2 [--hfw-ref 5.18] [--clahe] [--flat-field]
```

**1. Mask generator**: synthetic masks. Presets: `fov_1p66` (calibrated to the annotated 1.66 um field of view, see `tools/calibration/CALIBRATION_1p66.md`) and `legacy_0`. Other options: `--output`, `--n`, `--seed`, `--width-min/--width-max`, `--length-min/--length-max`, `--zoom-min/--zoom-max`, `--target-empty`, `--plecta-export`.

```bash
python tools/generate_unet_orientation_training_data.py --preset fov_1p66 --output 1p66micron_cal --n 60 --seed 2026
```

Writes `Datasets/raw/masks/<output>/{merge_full,merge_lines,merge_full_color,branch_1..6,instances}/` and `generation_params.yaml`.

**2. CycleGAN**: train on real SEM + masks (settings in `CycleGAN/h5/config.yaml`; tiles are written to `CycleGAN/data/<timestamp>/`, runs to `CycleGAN/Models/<timestamp>/`), then render masks as synthetic SEM. `CycleGAN_B2A.py` options: `--mask-dir`, `--out-dir`, `--model`, `--min-overlap`, `--cpu`, `--no-postproc`.

```bash
python CycleGAN/h5/run_CycleGAN.py
python CycleGAN/h5/CycleGAN_B2A.py --mask-dir Datasets/raw/masks/1p66micron_cal/merge_full --out-dir Datasets/nn_UNet_training/1p66_cal/sem --model CycleGAN/Models/<run>/final.weights.h5
```

**3. Segmentation models**: train on the synthetic pairs, then predict on real SEM.

```bash
python UNet/adaptive/train_nnunet_lines.py --sem-dir Datasets/nn_UNet_training/<set>/SEMs --mask-dir Datasets/nn_UNet_training/<set>/masks   # nnU-Net v2 (adaptive); also --model-mode, --resenc-preset, --num-epochs
python UNet/adaptive/inference_nnunet_lines.py --input-dir <sem_dir> --device cuda
python UNet/library/train_UNet.py --config UNet/library/config.json && python UNet/library/infer_UNet.py --input-dir <sem_dir>
python UNet/local/train_UNet.py --image-dir <synthetic_sem_dir> --model unetpp
python UNet/local/infer_UNet.py --model unetpp
```

Training configuration: `UNet/library/config.json` (library models; set `paths.image_dir` to your synthetic SEM folder), constants at the top of `UNet/adaptive/train_nnunet_lines.py` (nnU-Net), `--model unet|unetpp` (local). Inference scripts pick the newest run automatically unless `--run`, `--run-dir`, `--checkpoint` or `--model-path` is given.

**4. Compare and calibrate**

```bash
python UNet/comparison.py --local-run <run> --library-run <run> --adaptive-run <run>   # side-by-side overlays of the three branches
python tools/postprocess_masks.py --mask-dir <pred_masks> --sem-dir <sem_dir>   # smooth, skeletonise, overlay predictions
python tools/calibration/cnt_geom_stats.py --syn Datasets/raw/masks/<output>      # synthetic vs manual-annotation descriptors
python tools/calibration/validate_against_manual_gt.py --pred <mask.png> --target lines --out <dir>   # IoU, Dice, boundary and centreline F1
python tools/calibration/score_all_annotated.py --pred-root <inference_dir>
python tools/calibration/sweep_decision_threshold.py --run-dir UNet/adaptive/<run_folder>
```

The calibration scripts read the manual annotation from `Datasets/processed/annotations/<name>_manual/` (`*_centerlines.json`, `*_multilabel.npz`, `*_labels.tif`); see `tools/calibration/README.md`. Optional extras: `python tools/stage_real_pairs.py --exclude <image>` adds the annotated real images to a training pair folder, `python tools/mask_edit.py --gray <sem> --mask <mask>` edits a mask by hand.

**Optional: SyntheticSEM** (separate repository; copy it to `SyntheticSEM/`). Renders the generator's `instances/*_instances.json` as SEM-style images with a calibrated noise and overlap model, no training needed. `python -m synthsem` runs the package `SyntheticSEM/synthsem/` (entry `SyntheticSEM/synthsem/cli.py`); there is nothing to install, but Python must find the package, so either set `PYTHONPATH=SyntheticSEM` and run from the repository root (PowerShell: `$env:PYTHONPATH = "SyntheticSEM"`), or `cd SyntheticSEM` and prefix the paths below with `../`:

```bash
PYTHONPATH=SyntheticSEM python -m synthsem --instances-dir Datasets/raw/masks/<output>/instances --out-dir <dir>   # add -h for all options
```

Its defaults are documented in [CODE_GUIDE.md](CODE_GUIDE.md).

**5. Annotate by hand** (images go in `Datasets/processed/annotator/`)

```bash
python FiberAnnotator/FiberAnnotator.py
```

### Run folders are command-line arguments

Scripts that need a trained run or a data folder take it as an argument instead of a built-in, dated default (run folders and data live under `Datasets/` and `UNet/*/runs`, which are not in the repository).

| Script | Arguments |
|---|---|
| `UNet/comparison.py` | `--local-run`, `--library-run`, `--adaptive-run` (all required; absolute path or run folder name), optional `--image`, `--output-dir` |
| `UNet/library/infer_UNet.py` | optional `--run` (default: newest run under `UNet/library/runs`), `--input-dir`, `--output-dir` (default from `config.json`: `Datasets/processed/unet/sem_libunet_pred`) |
| `UNet/local/train_UNet.py` | `--image-dir` (required); `--mask-dir` defaults to `Datasets/raw/masks/unet_orientation_7/merge_lines` |
| `tools/calibration/sweep_decision_threshold.py` | `--run-dir UNet/adaptive/<run_folder>` (required) |
| `CycleGAN/keras/CycleGAN_B2A.py` | `--model-path CycleGAN/Models/<run>/latest.keras` (required), `--mask-dir`, `--out-dir` |
| `tools/postprocess_masks.py` | `--mask-dir`, `--sem-dir` (required), `--out-root` (default: `postproc` next to `--mask-dir`) |
| `tools/mask_edit.py` | `--gray`, `--mask` (required), `--output` (default: `<mask>_edited.<ext>` next to the mask) |

### Cluster (SLURM)

`UNet/*/train_*.slurm` are job scripts. Submit them from the repository root, after creating the log folder; the partition, module and conda-environment lines are site specific and need adapting:

```bash
mkdir -p logs
sbatch UNet/local/train_UNet.slurm unetpp
```

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

`pytest.ini` restricts collection to `tests/` (69 tests, about 20 s on CPU): every importable module imports, every command-line script answers `--help`, and the UNet / UNet++ / CycleGAN generator builders run a forward pass on a 64x64 input. Tests that need Keras, PyTorch or `segmentation_models_pytorch` are skipped when those are not installed. `CycleGAN/h5/run_CycleGAN.py` starts training when imported and `FiberAnnotator/tools/demo_drag_and_drop.py` is an interactive Tk demo; neither is imported by the tests. `python -m compileall -q .` is a further syntax check.

## Connection to the SEM-to-DEM pipeline

```
CNT_SEM: mask generator, CycleGAN, U-Net / nnU-Net, FiberAnnotator, calibration
        (synthetic SEM images and segmentations)
        |
        v
PLECTA (SEM image -> fibre reconstruction) -> PLECTA app (local web UI)
        |
        v
PLECTA-DEM (reconstruction -> DEM film geometry) -> CNT DEM / waLBerla (mesoscopic film simulation)
```

CNT_SEM provides the synthetic SEM images, segmentation models and manual-annotation calibration used with PLECTA; the mask generator can export overlap-aware whole-bundle scenes for PLECTA evaluation (`--plecta-export`). The synthetic SEM image generator SyntheticSEM is a separate repository. PLECTA, the PLECTA app, PLECTA-DEM and the CNT DEM / waLBerla simulation are likewise separate repositories (GitHub `Jorallan/<name>`).

## Citation and licence

Licence: MIT, copyright (c) 2026 O. Allan, see [LICENSE](LICENSE); the file also carries the notice for FiberAnnotator (Max Frei), whose own licence is in `FiberAnnotator/LICENSE`. The repository contains code only: SEM images, masks, trained weights and run folders (`Datasets/`, `CycleGAN/Models/`, `UNet/*/runs/`) are not distributed and are not covered by the MIT licence.

Citation: there is no `CITATION.cff` or associated paper yet. Until there is one, cite the software by its repository:

```bibtex
@software{cnt_sem,
  author = {Allan, O.},
  title  = {CNT\_SEM: machine-learning tools for SEM images of carbon nanotube films},
  year   = {2026},
  url    = {https://github.com/Jorallan/CNT_SEM}
}
```

If you build on the CycleGAN + U-Net workflow, also cite Ruehle et al.; for FiberAnnotator, cite Frei and Kruis (both below).

## Attribution

### CycleGAN + U-Net pipeline inspiration

The overall pipeline idea (using a CycleGAN to translate binary masks into synthetic SEM images and a U-Net for downstream segmentation) and the Keras CycleGAN formulation in [`CycleGAN/keras/`](CycleGAN/keras/) were inspired by the BAMresearch workflow for SEM particle segmentation:

- Source repository (forked variant referenced): https://github.com/Jorallan/automatic-sem-image-segmentation-CNTNetwork
- Upstream project: https://github.com/BAMresearch/automatic-sem-image-segmentation
- Paper: B. Ruehle, J. F. Krumrey, V.-D. Hodoroaba, *Workflow towards Automated Segmentation of Agglomerated, Non-Spherical Particles from Electron Microscopy Images using Artificial Neural Networks*, **Scientific Reports**, 2021.
- DOI: https://doi.org/10.1038/s41598-021-84287-6

The upstream code is distributed under the MIT license (v1.1.x and later). The associated training/validation data is published under CC BY-NC-ND 4.0 and is not redistributed here. If you build on this workflow, please cite the Ruehle et al. paper.

### FiberAnnotator

`FiberAnnotator/` is based on the original FiberAnnotator project by Max Frei, created for the FibeR-CNN work by Max Frei and F. E. Kruis:

- Original project: https://github.com/maxfrei750/FiberAnnotator
- Paper: FibeR-CNN: Expanding Mask R-CNN to improve image-based fiber analysis, Powder Technology, 2020
- DOI: https://doi.org/10.1016/j.powtec.2020.08.034

The FiberAnnotator code is MIT licensed. Its original license is preserved in `FiberAnnotator/LICENSE` and repeated in the root `LICENSE` notice for visibility when publishing this combined repository.
