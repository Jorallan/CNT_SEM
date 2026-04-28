# CNT_SEM

Research workspace for carbon nanotube (CNT) SEM workflows. The repository is organized by workflow rather than as a single installable package.

## Layout

- `CycleGAN/`: CycleGAN training and inference branches.
  - `CycleGAN/h5/`: current h5/weights workflow. Run from the repo root with `python CycleGAN/h5/run_CycleGAN.py`.
  - `CycleGAN/keras/`: Keras serialized-model workflow. Run from the repo root with `python CycleGAN/keras/run_CycleGAN.py`.
- `UNet/`: local Keras, package-based PyTorch, and adaptive nnU-Net segmentation workflows.
- `WGAN/`: mask-generation GAN workflow.
- `Datasets/`: local raw/intermediate/processed data root. This is intentionally ignored by git.
- `FiberAnnotator/`: bundled fiber annotation tool.
- `tools/`: repo-level preprocessing and analysis scripts.

See `repo_summary.md` for the more detailed working summary of the current tree.

## Working Directory

Most scripts assume they are launched from the repository root:

```bash
cd /home/allanoah/repos/CNT_SEM
```

The CycleGAN h5 entry point:

```bash
python CycleGAN/h5/run_CycleGAN.py
```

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
