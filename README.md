# CNT_SEM

Tools for turning scanning electron microscope (SEM) images of carbon nanotube (CNT) films into segmentations: a synthetic mask generator, a CycleGAN that turns masks into realistic synthetic SEM images, U-Net / nnU-Net models trained on those pairs, and an annotation tool plus calibration scripts to check the result against manual annotations.

The repository is organised by workflow, not as an installable package. Every script is run from the repository root.

## Layout

| Folder | Purpose |
|---|---|
| `tools/` | Mask generator (`generate_unet_orientation_training_data.py`), SEM preprocessing, mask post-processing, preview and editing helpers. |
| `CycleGAN/` | Mask-to-SEM CycleGAN, `h5/` (current) and `keras/` (earlier). See [CycleGAN/README.md](CycleGAN/README.md). |
| `UNet/` | Line segmentation: `local/` (Keras on PyTorch), `library/` (segmentation_models_pytorch), `adaptive/` (nnU-Net v2), `comparison.py`. |
| `FiberAnnotator/` | Tk tool for manually annotating fibres; its output is the calibration ground truth. See [FiberAnnotator/README.md](FiberAnnotator/README.md). |
| `tools/calibration/` | Measures how close synthetic masks are to real annotations and scores predictions. See [tools/calibration/README.md](tools/calibration/README.md). |
| `tests/` | Fast smoke tests (imports, `--help`, network builders). |
| `Datasets/` | Data root (raw, intermediate, processed). Not in the repository; create it locally. |

The repository is organised by workflow, not as an installable package. Every script is run from the repository root.

## Install

Python 3.10 or newer; a GPU for training (inference also runs on CPU).

```bash
pip install -r requirements.txt                 # core: tools, calibration, CycleGAN, UNet/local
pip install -r UNet/library/requirements.txt    # UNet/library (segmentation_models_pytorch)
pip install -r UNet/adaptive/requirements.txt   # UNet/adaptive (nnU-Net v2)
pip install -r requirements-dev.txt             # core + pytest
```

`CycleGAN/requirements.txt` holds the pinned versions used for CycleGAN training. `UNet/local` and the CycleGAN code use Keras 3 with `KERAS_BACKEND=torch`. FiberAnnotator has its own `environment.yml`.

## Quick start

Everything lives under `Datasets/` in the repository root (ignored by git): `raw/sem/<set>/` real SEM images, `raw/masks/<set>/` generated masks (`merge_full`, `merge_lines`, ...), `nn_UNet_training/<set>/` synthetic SEM and mask pairs, `processed/` annotations, calibration reports and inference output. Default folder names are set at the top of each script or in its `config.yaml` / `config.json`. Each script prints its options with `--help`.

**1. Mask generator**: synthetic line masks.

```bash
python tools/generate_unet_orientation_training_data.py --preset fov_1p66 --output 1p66micron_cal --n 60 --seed 2026
```

**2. CycleGAN**: train on real SEM + masks, then render masks as synthetic SEM.

```bash
python CycleGAN/h5/run_CycleGAN.py
python CycleGAN/h5/CycleGAN_B2A.py --mask-dir Datasets/raw/masks/1p66micron_cal/merge_full --out-dir Datasets/nn_UNet_training/1p66_cal/sem --model CycleGAN/Models/<run>/final.weights.h5
```

**3. Segmentation models**: train on the synthetic pairs, then predict on real SEM.

```bash
python UNet/adaptive/train_nnunet_lines.py                      # nnU-Net v2 (adaptive)
python UNet/adaptive/inference_nnunet_lines.py --input-dir <sem_dir> --device cuda
python UNet/library/train_UNet.py && python UNet/library/infer_UNet.py --input-dir <sem_dir>
python UNet/local/train_UNet.py --image-dir <synthetic_sem_dir> --model unetpp
python UNet/local/infer_UNet.py --model unetpp
```

Training configuration: `UNet/library/config.json` (library models; set `paths.image_dir` to your synthetic SEM folder), constants at the top of `UNet/adaptive/train_nnunet_lines.py` (nnU-Net), `--model unet|unetpp` (local). Inference scripts pick the newest run automatically unless `--run`, `--run-dir`, `--checkpoint` or `--model-path` is given.

**4. Compare and calibrate**

```bash
python UNet/comparison.py --local-run <run> --library-run <run> --adaptive-run <run>   # side-by-side overlays of the three branches
python tools/calibration/score_all_annotated.py --help
```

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

`pytest.ini` restricts collection to `tests/` (about 15 s on CPU): every importable module imports, every command-line script answers `--help`, and the UNet / UNet++ / CycleGAN generator builders run a forward pass on a 64x64 input. Tests that need Keras, PyTorch or `segmentation_models_pytorch` are skipped when those are not installed. `CycleGAN/h5/run_CycleGAN.py` starts training when imported and `FiberAnnotator/tools/demo_drag_and_drop.py` is an interactive Tk demo; neither is imported by the tests. `python -m compileall -q .` is a further syntax check.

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

Licence: MIT, see [LICENSE](LICENSE) (includes the FiberAnnotator notice). There is no `CITATION.cff` yet. If you build on the CycleGAN + U-Net workflow, cite Ruehle et al. (below); for FiberAnnotator, cite Frei and Kruis (below).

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
