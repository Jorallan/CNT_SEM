# tools/calibration

Everything that measures: how close the synthetic masks are to reality, and how
good a prediction is. Nothing here generates training data.

There is no installed command: run each script by path from the repository root,
for example `python tools/calibration/cnt_geom_stats.py --help` (every script
below answers `--help`; `python tools/calibration/<script>.py ...`).

| script | what it does |
|---|---|
| `cnt_geom_stats.py` | Instance-level descriptors for the manual annotations AND the generator's output through one code path, so comparisons are apples-to-apples. KS/Wasserstein per metric; `--gt` takes several annotations and pools them; `--emit-npz` writes the bundle `cnt_descriptors.py` reads. |
| `cnt_descriptors.py` | Original descriptor/plot code (geodesic tortuosity, contacts, coordination). Consumes the npz above. |
| `validate_against_manual_gt.py` | Emits ground-truth rasters (full-width and axis) and scores one prediction: IoU, Dice, boundary F1, centreline F1. |
| `score_all_annotated.py` | Scores an inference run against **every** annotated image. Use `--trained-on` to flag images the model saw; they are excluded from the mean. |
| `check_polarity.py` | Automated gate for the CycleGAN mask->SEM polarity inversion. Exits non-zero when bundles come out dark. |
| `sweep_decision_threshold.py` | Sweeps nnU-Net's decision threshold; `argmax` at 0.5 is a library default, not a calibrated choice. |
| `CALIBRATION_1p66.md` | The write-up: what was measured, what was changed, and what is still off. |

## Metric to quote

**Centreline F1**, not IoU/Dice. The target is the bundle axis (1-4 px); on a
2 px structure a 1 px offset destroys pixel overlap while the topology is
perfect, so IoU badly understates an axis model. Both are printed.

## Data these read and write

```
Datasets/processed/annotations/   the manual FiberAnnotator annotations (source)
Datasets/processed/calibration/   gt_rasters/ derived GT, report/ before-after
Datasets/processed/validation/    scoring output
Datasets/processed/unet/          nnU-Net inference output
```

## Two traps

1. A model trained with `NNUNET_FOLDS="all"` has `val_keys = tr_keys`, so its
   `best.pth` is selected on the training set. It is a checkpoint, not a
   validated one.
2. The `nnunet/` subfolders inside each annotation directory hold stored
   **predictions** from an earlier model, not ground truth. Build references
   from `_centerlines.json` / `_labels.tif` instead.
