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

The CycleGAN SLURM launch pattern should use the renamed h5 entry point:

```bash
python CycleGAN/h5/run_CycleGAN.py
```

The previous path `CycleGAN/2_CycleGAN/v4_h5/run_CycleGAN.py` belongs to the old folder layout.

## Attribution

`FiberAnnotator/` is based on the original FiberAnnotator project by Max Frei, created for the FibeR-CNN work by Max Frei and F. E. Kruis:

- Original project: https://github.com/maxfrei750/FiberAnnotator
- Paper: FibeR-CNN: Expanding Mask R-CNN to improve image-based fiber analysis, Powder Technology, 2020
- DOI: https://doi.org/10.1016/j.powtec.2020.08.034

The FiberAnnotator code is MIT licensed. Its original license is preserved in `FiberAnnotator/LICENSE` and repeated in the root `LICENSE` notice for visibility when publishing this combined repository.
