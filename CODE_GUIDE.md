# CODE_GUIDE

Developer map of `CNT_SEM`: which module does what, where the entry points are, which file formats move between stages, and which physical or image-model parameters are baked into the code. `README.md` covers installation and quick start; this file covers the code. Line numbers (`file:line`) refer to the current tree and are generated from the source.

All scripts assume the **repository root as working directory** and resolve data relative to it (`Datasets/...`, `CycleGAN/...`, `UNet/...`). The repository is a set of scripts grouped by workflow, not an installable package; modules in the same folder import each other by bare name (`import HelperFunctions`), so run a script by path rather than with `-m`.

## 1. Data flow

```
 real SEM (.tif, 1536 px wide)                      annotated frame(s)
   Datasets/raw/sem/raw                             Datasets/processed/annotations/<name>_manual/
        | tools/SemImagesProcessing.py                      |  (centerlines.json, multilabel.npz, labels.tif)
        v                                                   |
 Datasets/raw/sem/corrected[_2]  ---------------------------+--------------------+
        |                                                   |                    |
        |   (domain A)                                      v                    v
        |        tools/generate_unet_orientation_       tools/calibration/   FiberAnnotator/
        |        training_data.py  (preset fov_1p66)    cnt_geom_stats.py    (new manual GT)
        |              |                                (calibrates the generator parameters)
        |              v
        |   Datasets/raw/masks/<set>/ merge_full/  merge_lines/  instances/  branch_1..6/
        |              |  (domain B = merge_full)              |            |
        v              v                                        |            +--> SyntheticSEM (physical renderer, optional)
   CycleGAN/h5/run_CycleGAN.py  -- trains A<->B, Models/<run>/*.weights.h5
                       |
                       v   CycleGAN_B2A.py (masks -> synthetic SEM)
        Datasets/nn_UNet_training/<set>/sem     +   merge_lines as label (same file stems)
                       |
                       v
   UNet/adaptive (nnU-Net v2) | UNet/library (smp U-Net++) | UNet/local (Keras U-Net / U-Net++)
                       |   predictions on real SEM: <stem>_raw.tif (probability) + 0/255 masks + overlays
                       v
   tools/postprocess_masks.py   tools/calibration/{validate_against_manual_gt,score_all_annotated,
                                sweep_decision_threshold}.py   UNet/comparison.py
```

The segmentation target is the **bundle axis** (`merge_lines`, 1 px wide centreline, dilated at scoring time), not the bundle body (`merge_full`, about 14 px wide). `merge_full` is only the CycleGAN input, because the synthetic SEM must show full-width bundles; image and label are paired by file stem.

## 2. Folder map

| Path | Role |
|---|---|
| `tools/` | Generator, SEM preprocessing, mask post-processing, helpers (section 3) |
| `tools/calibration/` | Descriptors and scores against the manual annotation (section 4) |
| `CycleGAN/h5/`, `CycleGAN/keras/` | Mask to SEM CycleGAN, current and earlier variant (section 5) |
| `SyntheticSEM/` | Optional physical renderer, separate repository (section 6) |
| `UNet/local`, `UNet/library`, `UNet/adaptive`, `UNet/comparison.py` | Segmentation models (section 7) |
| `FiberAnnotator/` | Tk annotation tool (section 8) |
| `tests/` | Smoke tests (section 9) |
| `Datasets/`, `CycleGAN/Models`, `CycleGAN/data`, `UNet/*/runs`, `UNet/local/models_*` | Data, weights and run output; created locally, ignored by git (section 10) |

## 3. `tools/`

| Module | Entry / key symbols | What it does |
|---|---|---|
| `main` (`tools/generate_unet_orientation_training_data.py:955`) | CLI: `--preset {fov_1p66,legacy_0}`, `--output`, `--n`, `--seed`, `--width-min/max`, `--length-min/max`, `--zoom-min/max`, `--target-empty`, `--plecta-export` (`parse_args` (`:867`)) | Synthetic bundle-mask generator. Presets in `PRESETS` (`:168`), applied by `apply_preset` (`:234`). |
| (same file) | `draw_one` (`tools/generate_unet_orientation_training_data.py:716`) | Builds one image: places bundles until the coverage target is met, then writes all outputs. |
| (same file) | `generate_path` (`tools/generate_unet_orientation_training_data.py:464`), `sample_width` (`:265`), `sample_curv_std` (`:272`), `axis_is_valid` (`:281`) | Bundle axis as an Ornstein-Uhlenbeck curvature random walk; lognormal width; width-coupled curvature; validity test. |
| (same file) | `enforce_endpoint_rule` (`tools/generate_unet_orientation_training_data.py:622`), `extend_from_endpoint` (`:553`), `trim_until_ok` (`:613`) | Endpoint rule: bundle ends must reach the border or touch another bundle, except a fraction `P_FREE_END`. |
| (same file) | `emit_annotation_fragments` (`tools/generate_unet_orientation_training_data.py:301`), `write_plecta_scene` (`:668`) | Instance JSON in the annotation schema; optional whole-bundle scene for PLECTA (`gt_multilabel.npz`, `gt_labels.tif`, `gt_meta.json`). |
| `main` (`tools/SemImagesProcessing.py:223`) | CLI `--input --output --hfw-ref --clahe --flat-field ...` | Normalises real SEM to a common pixels-per-nm scale using the field width (HFW) from the file name (`parse_hfw_nm_from_name` (`:55`)) or FEI TIFF tag 34682 (`parse_hfw_nm_from_metadata` (`:64`)); crops the info bar; writes `sem_full_NNNNN.tif`. |
| `main` (`tools/preprocess_sem_and_stats.py:421`) | edit `CFG` at the top (`CFG` (`:44`)) | Bilateral filter, background flattening, percentile stretch, histogram matching of real and synthetic SEM, writes normalisation statistics. |
| `main` (`tools/postprocess_masks.py:342`) | CLI `--mask-dir --sem-dir [--out-root]` | Threshold, morphological clean-up, skeleton (`extract_axis_skeleton` (`:221`)), spur pruning, overlays on the matching SEM (`find_matching_sem` (`:295`)). |
| `main` (`tools/mask_edit.py:613`) | CLI `--gray --mask [--output]` | OpenCV mask editor: brush, smoothed polyline (`rasterize_smoothed_polyline_into_mask` (`:336`)), zoom/pan. |
| `main` (`tools/stage_real_pairs.py:68`) | CLI `--pair-root --exclude --repeat --thickness --dry-run` | Adds the annotated real SEM images (axis labels rasterised from `_centerlines.json`) to an nnU-Net pair folder, optionally repeated to raise their share. |
| `main` (`tools/preview.py:312`) | sub-commands `npz`, `stats-json`, `augmentations` (`build_parser` (`:287`)) | Quick-look plots of mask npz files, generation statistics and augmentation pairs. |
| `main` (`tools/extract_cyclegan_configs.py:188`) | none | Collects `tiling` and `cyclegan` settings of every `CycleGAN/Models/<run>/config.yaml` into `tools/cyclegan_config_extract.csv`. |
| `imread_any` (`tools/common_io.py:30`) | `repo_path`, `iter_image_files`, `imwrite_any`, `to_gray_u8` | Shared Windows-safe image I/O (`np.fromfile` + `cv2.imdecode`, so non-ASCII paths such as "µm" work). `REPO_ROOT` and `IMAGE_EXTS` are defined here. |

Generator output per image `cnt_orient_NNNN` under `Datasets/raw/masks/<set>/`:

| Folder | File | Content |
|---|---|---|
| `merge_full/` | `cnt_orient_NNNN_merge.png` | uint8 mask, full-width bundles (CycleGAN domain B) |
| `merge_lines/` | `cnt_orient_NNNN_merge.png` | uint8 mask, 1 px axis (`LINES_THICKNESS`), the segmentation label |
| `merge_full_color/` | same name | BGR instance colouring |
| `branch_1/` ... `branch_6/` | same name | per-orientation-bin masks (6 bins of 30 degrees, by local tangent) |
| `instances/` | `cnt_orient_NNNN_instances.json` | `image_shape_rc`, `filaments[]` with `id`, `centerline_xy`, `width_px` (same schema as the annotation `_centerlines.json`) |
| `plecta_scenes/` | `gt_multilabel.npz`, `gt_labels.tif`, `gt_meta.json` | only with `--plecta-export` |
| root | `generation_params.yaml` | every parameter used (`_write_generation_params` (`tools/generate_unet_orientation_training_data.py:899`)) |

## 4. `tools/calibration/`

Read the write-up in `tools/calibration/CALIBRATION_1p66.md` first; it explains why each parameter has its value.

| Module | Key symbols | Purpose |
|---|---|---|
| `main` (`tools/calibration/cnt_geom_stats.py:833`) | `load_manual_gt` (`:156`), `load_instances_json` (`:209`), `Sample` (`:83`), `compare_distributions` (`:555`), `emit_descriptor_npz` (`:633`) | Instance-level descriptors (width, arc length, tortuosity, curvature, endpoints, coordination, contact angles) for the manual annotation and for generator output through one code path; KS and Wasserstein distances. CLI: `--gt`, `--syn`, `--syn-limit`, `--out`, `--emit-npz`, `--split-at-crossings`. |
| `analyze_npz` (`tools/calibration/cnt_descriptors.py:371`) | `tortuosity_geodesic`, `contact_analysis_fast` | Older descriptor and plot code on `cnt_net_*.npz` bundles (`--px-per-um` for physical units). |
| `main` (`tools/calibration/validate_against_manual_gt.py:213`) | `pixel_metrics` (`:113`), `boundary_f1` (`:135`), `centerline_metrics` (`:152`) | Scores one prediction against the manual GT: IoU, Dice, boundary F1, centreline F1 (`--target lines` or `full`, `--lines-thickness 4`). |
| `main` (`tools/calibration/score_all_annotated.py:55`) | `--pred-root --tag --thickness --tol --trained-on` | Scores an inference folder against every annotated image; images the model trained on are excluded from the mean. |
| `main` (`tools/calibration/sweep_decision_threshold.py:131`) | `--run-dir --sem --out --prob-npy` | Re-runs an nnU-Net run to a probability map and sweeps the decision threshold. |
| `main` (`tools/calibration/check_polarity.py:108`) | `--latest`, `--all-runs` | Gate for the CycleGAN polarity inversion (bundles must be bright in the preview grids). |

Ground-truth files read here: `<base>_centerlines.json` (`image_shape_rc`, `filaments[].centerline_xy`, `width_px`), `<base>_multilabel.npz` (`ids`, `indptr`, `indices`: CSR pixel lists per instance), `<base>_labels.tif`, optional `<base>_blobs.tif`. **No script in this repository writes these four files**; see section 11.

## 5. `CycleGAN/`

Domain A is real SEM, domain B is binary masks. `gen_a` maps A to B, `gen_b` maps B to A (mask to synthetic SEM), with discriminators `disc_a`, `disc_b` (`CycleGAN.create_model` (`CycleGAN/h5/CycleGAN.py:512`)).

| Module (`CycleGAN/h5/`) | Key symbols | Purpose |
|---|---|---|
| `run_CycleGAN.py` | `build_trainA` (`CycleGAN/h5/run_CycleGAN.py:215`), `build_trainB` (`:286`), `ensure_test_set` (`:198`) | Training launcher; **runs on import** (no `main`). Reads `config.yaml` (override with `CYCLEGAN_CONFIG_PATH`), tiles real SEM into `CycleGAN/data/<timestamp>/trainA` (keeps foreground tiles plus a fraction `SEM_BG_KEEP_PROB` of dark tiles), cuts masks (binarised at >127) into non-overlapping tiles for `trainB`, moves 20 tiles per domain to the test sets, then calls `CycleGAN.start_training`. |
| `CycleGAN.py` | `CycleGAN` (`CycleGAN/h5/CycleGAN.py:127`), `CycleGAN.start_training` (`:641`), `CycleGAN.run_inference` (`:726`), `CycleGAN.get_resnet_generator` (`:929`), `CycleGAN.get_discriminator` (`:991`), `CycleGanModel` (`:1159`), `CycleGanModel.train_step_torch` (`:1340`), `DataLoader` (`:1043`), `ImagePool` (`:1810`), `TopKCheckpoint` (`:1946`), `GANMonitor` (`:2060`) | Model and training loop. ResNet generator (3 down, 9 residual, 3 up blocks, `filters` 64, reflection padding, tanh output), PatchGAN discriminators with optional spectral norm, hinge or LSGAN loss, cycle (`lambda_cycle` 13) and identity (0.05) losses, optional Sobel structural loss on B to A, R1 penalty, multi-scale discriminator. Realism checkpoint score (`GANMonitor.compute_ckpt_score` (`:2184`)): KID plus radial power spectrum distance on the real test tiles. |
| `CycleGAN_B2A.py` | `main` (`CycleGAN/h5/CycleGAN_B2A.py:323`), `parse_args` (`:301`) | Mask folder to synthetic SEM folder; picks the `.keras` or `.weights.h5` loader by extension; optional soft background wash and overlays (`postproc_and_overlays` (`:250`)). |
| `CycleGAN_Inf_h5.py` | `load_cyclegan_model_h5` (`CycleGAN/h5/CycleGAN_Inf_h5.py:108`), `cyclegan_infer_folder` (`:245`) | Weights-only load: rebuilds the model from the run's `config.yaml`, then `load_weights`; tiled inference with a Hanning blend (`_make_blend_mask` (`:174`)). CLI: `input output --domain --model --tile --overlap --no-gpu --invert`. |
| `HelperFunctions.py` | `tile_image` (`CycleGAN/h5/HelperFunctions.py:17`), `stitch_image` (`:71`), `load_and_preprocess_images` (`:385`) | Tiling with overlap, stitching, loading with normalisation to `normalization_range` (default [-1, 1]). |
| `Measurements.py` | `Measure` | Particle shape measurements (areas, Feret diameters, convexity) used for mask filtering. |
| `config.yaml` | | All training settings; paths relative to the repo root. |

`CycleGAN/keras/` is the earlier LSGAN variant with serialised `.keras` models: `run_CycleGAN.py --config`, `CycleGAN` (`CycleGAN/keras/CycleGAN.py:23`), `CycleGAN_Inference.py`, `CycleGAN_B2A.py --model-path`. `CycleGAN/plot_cyclegan_runs.py` (`main` (`CycleGAN/plot_cyclegan_runs.py:89`)) plots checkpoint scores of finished runs and expects job logs in `logs/cyclegan_jobs/`.

Model I/O: tiles of `tiling.tile_size` (default 512 x 512), one channel, float32 scaled to [-1, 1] (`load_images`, `load_and_preprocess_images`); the generator output is in [-1, 1] and is written back as 8-bit grayscale. Both generators are fully convolutional, so inference runs on larger images by tiling (the 1536 x 1024 masks are exactly 2 x 3 tiles of 512).

Run output: `CycleGAN/Models/<YYYY-MM-DD_HH-MM-SS>/` holds `config.yaml`, `training_log.csv`, top-k checkpoints `ckpt_epoch-NNNN_ckptscore-X.XXXXXX.weights.h5` (lower score is better) and `final.weights.h5` (the older runs use `generators.weights.h5`); previews go to `CycleGAN/images/<timestamp>/`.

## 6. `SyntheticSEM/` (separate repository)

Present in a working copy as `SyntheticSEM/`, but listed in `.gitignore` of this repository; it has its own README, `docs/DESIGN.md` and `docs/CALIBRATION.md`. It renders the generator's `instances/*_instances.json` as SEM-style 8-bit images without a neural network. Entry point `python -m synthsem` (`SyntheticSEM/synthsem/__main__.py` calls `main` (`SyntheticSEM/synthsem/cli.py:166`)); run it from the repository root with `PYTHONPATH=SyntheticSEM`, or from inside `SyntheticSEM/` (no install step); options `--instances-dir --out-dir --config --indices --limit --seed --variants --no-vignette --set key=value --dump-config --jobs`.

| Module | Key symbols | Stage |
|---|---|---|
| `geometry.py` | `load_scene` (`SyntheticSEM/synthsem/geometry.py:316`), `group_into_bundles` (`:144`), `stitch_bundle` (`:260`), `distance_field` (`:422`) | Read instances JSON, regroup annotation fragments into bundles, bridge occluded gaps, distance fields |
| `background.py` | `make_background` (`SyntheticSEM/synthsem/background.py:17`) | Mottled substrate plus shared gain field |
| `render.py` | `assign_depths` (`SyntheticSEM/synthsem/render.py:46`), `render_filaments` (`:112`), `combine_overlap` (`:373`) | Per-filament Gaussian cross-section, depth-dependent brightness, halo, overlap law |
| `haze.py` | `make_haze_filaments` (`SyntheticSEM/synthsem/haze.py:117`) | Unlabelled sub-surface CNTs |
| `detector.py` | `apply_psf` (`SyntheticSEM/synthsem/detector.py:22`), `noise_sigma` (`:105`), `add_noise` (`:119`) | Beam blur, vignette, grain, speckles, quantisation |
| `pipeline.py` | `synthesise` (`SyntheticSEM/synthsem/pipeline.py:58`), `synthesise_from_files` (`:211`), `save_result` (`:247`) | End to end; per-image seed from `(seed, image key)` |
| `config.py` | `SynthConfig` (`SyntheticSEM/synthsem/config.py:368`) | Every tunable as a dataclass field, with the measurement behind it |
| `calibrate.py`, `validate.py`, `metrics.py` | | Measure output against the real-data targets |

Output: `<out-dir>/images/cnt_orient_NNNN.png` (8-bit grayscale, pixel-aligned with the mask), a `.json` sidecar with the seed and resolved config, `config.json`, `manifest.json`.

## 7. `UNet/`

All three branches predict a one-channel probability map of the bundle axis; they differ in framework and checkpoint format.

| Branch | Framework | Train | Infer | Checkpoint |
|---|---|---|---|---|
| `UNet/local` | Keras 3 (`KERAS_BACKEND=torch`) | `main` (`UNet/local/train_UNet.py:181`) (`--model unet` or `unetpp`, `--image-dir`, `--mask-dir`, `--epochs`, `--batch-size`, `--learning-rate`, `--filters`, `--preview-every`, `--samples-per-epoch`) | `main` (`UNet/local/infer_UNet.py:246`) (`--model`, `--input-dir`, `--output-dir`, `--model-path`, `--threshold`, `--min-overlap`, `--tile-images`, `--watershed-lines`, `--cpu`) | `UNet/local/models_UNet_lines/<run>/` or `models_UNetPP_lines/<run>/`: `Checkpoint_Lowest_ValLoss.keras`, `model_last.keras`, `training_log.csv` |
| `UNet/library` | PyTorch + `segmentation_models_pytorch` + albumentations | `train` (`UNet/library/train_UNet.py:209`) (`--config UNet/library/config.json`) | `main` (`UNet/library/infer_UNet.py:165`) (`--checkpoint --run --config --input-dir --output-dir --device`) | `UNet/library/runs/<timestamp>_<arch>_<encoder>/{best.pt,last.pt,config.json,training_log.csv,previews/}`; `.pt` holds `model_state_dict` |
| `UNet/adaptive` | nnU-Net v2 (`nnunetv2`) | `main` (`UNet/adaptive/train_nnunet_lines.py:849`) (`--sem-dir --mask-dir --images-ts-dir --dataset-id --dataset-name --model-mode --resenc-preset --trainer --num-epochs --work-base-dir`) | `main` (`UNet/adaptive/inference_nnunet_lines.py:509`) (`--run-dir --input-dir --output-root --device --checkpoint --dry-run`) | `UNet/adaptive/<timestamp>/{best.pth,latest.pth,final.pth,config.json,training_log.csv,run.log,previews/}`; bulky `nnUNet_*` folders go to a temporary work directory (`SLURM_TMPDIR`, `TMPDIR` or the system temp dir) |

Key symbols:

| Module | Symbols |
|---|---|
| `UNet/local/unet_architecture.py` | `SegmentationUNet` (`UNet/local/unet_architecture.py:241`) (training in `SegmentationUNet.run_training` (`:403`), inference in `SegmentationUNet.run_inference` (`:676`)), `SegmentationUNet.build_multires_unet` (`:898`), `SegmentationUNet.build_unetpp` (`:977`), `ReflectionPadding2D` (`:219`), `DataLoader` (`:159`), metrics `iou_metric` (`:32`) and `dice_metric` (`:45`) |
| `UNet/local/unet_helpers.py` | `load_and_preprocess_images` (`UNet/local/unet_helpers.py:199`), `tile_image` (`:263`), `stitch_image` (`:346`), `segment` (`:494`) (threshold or Otsu, optional watershed), `dump_run_config` (`:514`) |
| `UNet/local/data_augmentation.py` | `augment_pair` (`UNet/local/data_augmentation.py:161`), `augment_batch` (`:187`) (flips, affine, brightness, contrast, noise, blur, elastic deformation); `preview_augmentations.py` writes example pairs |
| `UNet/library/package_helpers.py` | `pair_images_and_masks` (`UNet/library/package_helpers.py:80`) (pairs by numeric id), `load_grayscale_image` (`:105`) (percentile contrast stretch), `load_binary_mask` (`:125`), `sliding_window_predict` (`:163`) |
| `UNet/library/train_UNet.py` | `SemLineDataset` (`UNet/library/train_UNet.py:84`), `build_model` (`:149`) (smp `Unet` or `UnetPlusPlus`), `soft_dice_loss` (`:128`) (loss = 0.5 BCE + 0.5 soft Dice) |
| `UNet/adaptive/train_nnunet_lines.py` | `prepare_lines_dataset` (`UNet/adaptive/train_nnunet_lines.py:409`) (writes `caseNNNNN_0000.png`, `caseNNNNN.png`, `dataset.json`), `plan_and_preprocess` (`:467`), `train_via_api` (`:514`), `generate_previews` (`:660`) |
| `UNet/adaptive/inference_nnunet_lines.py` | `resolve_training_run_dir` (`UNet/adaptive/inference_nnunet_lines.py:143`), `prepare_compact_export` (`:173`), `run_cmd` (`:311`) (calls `nnUNetv2_predict`) |
| `UNet/comparison.py` | `main` (`UNet/comparison.py:465`); predictors `predict_local` (`:169`), `predict_library` (`:234`), `predict_adaptive` (`:319`); `compare_one_image` (`:374`) writes masks, overlays and a side-by-side figure |

Input and output formats:

| Branch | Input | Output |
|---|---|---|
| local | 8-bit or 16-bit image, 1 channel; percentile clip (0.5, 99.5) then min-max to [-1, 1] (`load_and_preprocess_images` (`UNet/local/unet_helpers.py:199`)); training crop and inference tile 512 x 512; mask target binarised | `<stem>_raw.tif` float32 probability; segmented 0/255 PNG (`--threshold` default `DEFAULT_THRESHOLD` (`UNet/local/infer_UNet.py:34`) = 124 on the 0-255 probability scale); overlays; `README` with the settings |
| library | 1 channel, percentile stretch (config `data.contrast_percentiles`), crop 512 x 512 in training; tiled inference (`inference.tile_size` 512, `tile_overlap` 64 px, `threshold` 0.5) | `<stem>_raw.tif` float32 probability, `<stem>.png` 0/255, `overlay_raw/`, `overlay_binary/`, `inference_config.json` |
| adaptive | PNG, 1 channel (`channel_names: {"0": "SEM"}`), label PNG with 0 = background, 1 = lines (`MASK_THRESHOLD`) | `preds_raw/` (label maps), `preds_vis_mask_255/`, `overlay/`, `preds_by_original_name/`, `README.md`, `run_config.json`, `mapping.csv` under `nnunet_infer_<timestamp>/` |

Defaults to know (`MODEL_CONFIGS` (`UNet/local/train_UNet.py:39`)): local `unet` = MultiResUNet, 750 epochs, learning rate 1e-4, 32 filters; local `unetpp` = nested U-Net++, 500 epochs, 2e-4, 24 filters; batch size 1; step learning-rate decay. Library `config.json`: `unetplusplus` + `resnet50`, `encoder_weights: null` (random initialisation), batch 4, 1000 epochs, lr 3e-4, AMP on. Adaptive: `MODEL_MODE = "resenc"`, `RESENC_PRESET = "XL"`, trainer `nnUNetTrainerDA5`, config `2d`, folds `all`, `DATASET_ID = 205` (`MODEL_MODE` (`UNet/adaptive/train_nnunet_lines.py:50`)).

## 8. `FiberAnnotator/`

Modified copy of Max Frei's FiberAnnotator (MIT). `FiberAnnotator` (`FiberAnnotator/FiberAnnotator.py:69`) is the Tk application: left click places a keypoint, wheel changes the fibre width, Enter finishes the image (key map in `FiberAnnotator/README.md`). It reads images from `Datasets/processed/annotator/` and writes one CSV per fibre, `csv/<image>_spline<NNNNNN>.csv` with columns `x, y, width` (`Spline.save` (`FiberAnnotator/tools/spline.py:42`)). `main` (`FiberAnnotator/tools/postprocess_splines.py:395`) turns those CSVs into per-fibre watershed masks (`make_fiber_mask_watershed` (`:158`), width capped at `WIDTH_LIMIT_FACTOR` x annotated width), overlays, length/width/tortuosity histograms and a COCO JSON. `tools/utilities.py` holds the cubic-spline interpolation; `tools/demo_drag_and_drop.py` is an interactive Tk demo only.

## 9. `tests/`

`pytest.ini` restricts collection to `tests/`. `test_module_imports` (`tests/test_imports.py:59`) imports every module; `test_help` (`tests/test_cli_help.py:56`) runs `--help` of every CLI script; `test_local_unet_forward` (`tests/test_models.py:14`), `test_library_unetpp_forward` (`:24`) and `test_cyclegan_generator_forward` (`:37`) build the networks and run a forward pass on a 64 x 64 input. Missing optional packages skip tests instead of failing. `tests/conftest.py` (`load_module` (`tests/conftest.py:26`)) loads same-named modules from different folders without collisions. `SyntheticSEM/tests/` has its own suite.

## 10. Where data and weights are expected

```
Datasets/                                     (not in the repository)
  raw/sem/raw/                                original SEM captures, field width in the file name or TIFF tag
  raw/sem/corrected[_2]/                      output of SemImagesProcessing.py; CycleGAN domain A and inference input
  raw/sem/1p66micron/{raw,corrected,corrected_ff}/   the 1.66 um calibration set
  raw/masks/<set>/{merge_full,merge_lines,merge_full_color,branch_1..6,instances}/
  nn_UNet_training/<set>/{sem|SEMs, masks}/   synthetic SEM and axis labels, paired by stem
  processed/annotator/{csv,masks,overlays}/   FiberAnnotator input and output
  processed/annotations/<name>_manual/        manual GT used by tools/calibration (section 4)
  processed/{unet,validation,calibration,synthsem}/   inference, scores, reports, SyntheticSEM output
  sem_norm_stats.json                         written by preprocess_sem_and_stats.py
CycleGAN/Models/<timestamp>/                  CycleGAN weights and logs
CycleGAN/data/<timestamp>/{trainA,testA,trainB,testB}/   generated tiles
UNet/local/models_UNet_lines/, models_UNetPP_lines/      Keras checkpoints
UNet/library/runs/<timestamp>_<arch>_<encoder>/          PyTorch checkpoints
UNet/adaptive/<timestamp>/                    nnU-Net run folders
UNet/comparisons/                             output of UNet/comparison.py
```

Model weights are not distributed. To use the pipeline you train your own, or point `--model`, `--model-path`, `--checkpoint`, `--run` or `--run-dir` at weights you have.

## 11. Image-model and physical assumptions, with code defaults

**Pixel scale.** No physical pixel size is hard-coded. All geometry is in pixels at one fixed field of view: the calibration frames are 1.66 um wide and 1536 x 1024 px (the `fov_1p66` canvas is `IMG_SIZE = (1024, 1536)`), which implies roughly 1.08 nm per pixel; this is a derived number, not a constant in the code. `tools/SemImagesProcessing.py` brings other fields of view to a common pixels-per-nm using `HFW_REF_UM_WINDOW = (5.0, 6.0)` um as reference group (`HFW_REF_UM_WINDOW` (`tools/SemImagesProcessing.py:35`)) and crops `CROP_BOTTOM_FRAC = 0.06` of the height (info bar) (`CROP_BOTTOM_FRAC` (`:39`)). `cnt_descriptors.py --px-per-um` converts descriptors to physical units.

**Mask generator** (`PRESETS` (`tools/generate_unet_orientation_training_data.py:168`), defaults of `fov_1p66` unless noted):

| Parameter | Value | Meaning |
|---|---|---|
| `IMG_SIZE` | (1024, 1536) px (`legacy_0`: 1094 x 1536) | canvas, height x width; 1024 x 1536 tiles exactly into 2 x 3 tiles of 512 |
| `WIDTH_MODE`, `WIDTH_MEDIAN_PX`, `WIDTH_LOGNORM_SIGMA`, `WIDTH_CLIP_PX` | lognormal, 12.84 px, 0.229, (5, 25) px | bundle width distribution fitted to the manual annotation (`legacy_0`: uniform 1 to 8 px, times zoom) |
| `BASE_LENGTH_RANGE` | (300, 900) px (`legacy_0`: 1000 to 2000) | bundle length |
| `STEP_PX` | 2.0 px | polyline step |
| `CURV_MODE` | `width_coupled` | per-step curvature std = `CURV_STD_MEDIAN_RAD` x (width / `CURV_WIDTH_REF_PX`)^`CURV_WIDTH_EXP` x lognormal(`CURV_STD_LOGSIG`) |
| `CURV_STD_MEDIAN_RAD`, `CURV_WIDTH_REF_PX`, `CURV_WIDTH_EXP`, `CURV_STD_LOGSIG`, `CURV_STD_MAX_RAD` | 0.28 deg, 12.84 px, -0.95, 0.55, 1.2 deg | thicker bundles bend less; exponent measured from the annotation |
| `CURV_MAX_DEG_PER_STEP`, `MAX_NET_TURN_TURNS` | 3.0 deg, 0.5 turn | per-step clip and total-turn limit (annotation maximum 156 deg) |
| `CORR_STEPS_STRAIGHT_RANGE` | (80, 220) steps | correlation length of the curvature process |
| `TARGET_EMPTY_FRACTION` | 0.561 | coverage target 0.439 (annotation 0.4395) |
| `ENFORCE_ENDPOINT_RULE`, `P_FREE_END` | on, 0.10 | endpoints touch the border or another bundle; 10 % may end freely (annotation 5.5 %) |
| `LIMIT_MAX_STACK` | False | no per-pixel stacking cap; bundles may cross freely |
| `HEADING_MODE` | `continuous` | uniform heading; `legacy_0` uses 6 discrete bins |
| `ZOOM_RANGE` | (1.0, 1.0) | no magnification jitter (`legacy_0`: 0.5 to 3.0) |
| `MASK_BINARIZE_THR`, `RENDER_WIDTH_BIAS_PX` | 127, 2.0 px | anti-aliased `cv2.polylines` of thickness t binarises to t + 2 px at >127, so the requested thickness is reduced by 2 px |
| `FRAG_MIN_OCCLUSION_PX`, `FRAG_MIN_LENGTH_PX` | 24, 25 px | annotation-like fragmentation of exported instances |

The same rendering constants (`BINARIZE_THR`, `RENDER_WIDTH_BIAS_PX`, `CURV_DS_PX = 5.0` px curvature sampling step, `EDGE_BAND_PX = 8`, `TOUCH_RADIUS_PX = 6`) are repeated in `CURV_DS_PX` (`tools/calibration/cnt_geom_stats.py:53`) and must stay in step with the generator.

**CycleGAN** (`tiling` (`CycleGAN/h5/config.yaml:49`)): `tile_size` [512, 512]; image range [-1, 1]; `SEM_BG_KEEP_PROB = 0.25` and `SEM_FG_RATIO = 1.10` (code defaults, overridable under `tiling:`) select foreground tiles of the real SEM (`DARK_BACKGROUND = True`: foreground = tile mean at least 1.10 x the mean of the tile means); masks binarised at >127; `invert_images: false`. `CycleGAN_B2A.py --min-overlap` defaults to 0 because 1024 x 1536 masks tile exactly. There is no noise model: texture, grain and brightness are learned from the real SEM images.

**SyntheticSEM** noise and image model (`SyntheticSEM/synthsem/config.py`, `SynthConfig` (`SyntheticSEM/synthsem/config.py:368`); calibrated on the reference frame `B58-B3-S2_100 ... 1.66 um` and 13 raw frames; intensities in gray levels, DN):

| Parameter | Default | Meaning |
|---|---|---|
| `CORE_CONTRAST_DN` | 55.7 | gray level added by a lone filament core above the far-field substrate |
| `background.level`, `mottle_amp`, `mottle_scale_px`, `mottle_dark_skew` | 1.562, 0.160, 19.0 px, 0.40 | substrate level (signal units), mottle std, correlation length, dark-pit skew |
| `background.patch_amp`/`patch_scale_px`, `fine_amp`/`fine_scale_px` | 0.200 / 130 px, 0.135 / 3.5 px | slow patchiness, fine texture |
| `filament.core_sigma_frac`, `profile_exponent` | 1.201, 2.2 | Gaussian-type cross-section: FWHM equals the annotated width (sigma = 1.201 half-widths) |
| `filament.halo_amp`, `halo_offset_px`, `halo_sigma_px` | 0.309, 10.5 px, 8.6 px | dark halo around each filament |
| `filament.along_amp`/`along_scale_px`, `width_amp`/`width_scale_px`, `fibril_amp` | 0.42 / 12 px, 0.07 / 45 px, 0.19 | brightness wander along the length, width wobble, fibril speckle |
| `haze.count`, `depth_min`, `bright_scale` | 330, 0.55, 0.40 | unlabelled sub-surface filaments per frame |
| `depth.bright_near`, `bright_far` | 2.283, 0.708 | brightness range from near to far strands |
| `overlap.law`, `ceiling` | `screen`, 2.07 | crossing brightness C = S (1 - prod(1 - c_i / S)); ceiling in single-core contrasts |
| `detector.psf_sigma_y`, `psf_sigma_x` | 0.55, 0.70 px | beam blur, slow and fast scan axis |
| `detector.noise_read`, `noise_shot`, `noise_saturate_gray`, `noise_gain` | -2.173, 0.5738, 160 DN, 1.20 | grain std = `noise_read` + `noise_shot` x sqrt(gray), sqrt term held above 160 DN (`noise_sigma` (`SyntheticSEM/synthsem/detector.py:105`)); fitted on 60 to 165 DN, R^2 0.969 |
| `detector.grain_tap_x`, `grain_tap_y` | 0.040, -0.095 | anisotropic grain correlation (lag-1: +0.079 along x, -0.184 along y) |
| `detector.vignette_amp`, `vignette_tilt` | 0.11, 0.04 | illumination vignette and ramp |
| `detector.speckle_rate`, `speckle_amp` | 1.2e-4, 40 DN | charging speckles |
| `detector.highlight_knee`, `shadow_knee` | 212, 40 DN | soft roll-off instead of hard clipping |
| `frame_gain_median`, `frame_gain_sigma`, `frame_gain_range` | 0.92, 0.15, (0.62, 1.02) | per-image brightness, clamped to the range seen in real frames |
| `out_range`, `seed` | (2, 255), 20260807 | 8-bit output range; base seed |

**UNet.** Label binarisation `MASK_THRESHOLD = 1` in `UNet/adaptive/train_nnunet_lines.py` (axis labels of 2.8 px; a threshold of 128 would give 2.0 px). Local inference default threshold and min-overlap per model: `MODEL_CONFIGS` (`UNet/local/infer_UNet.py:43`) (`unet` overlap 8, `unetpp` overlap 3). Scoring uses a 4 px dilated axis and a 3 px centreline tolerance (`--lines-thickness 4`, `--tol 3`). The recommended quality measure for axis models is centreline F1, not IoU/Dice (see `tools/calibration/README.md`).

## 12. Known gaps and cautions

- The calibration tools read `_centerlines.json`, `_multilabel.npz` and `_labels.tif`, which no code in this repository produces (`FiberAnnotator` writes per-fibre CSV, `postprocess_splines.py` writes masks and COCO JSON). The exporter that creates them is not here.
- `CycleGAN/h5/run_CycleGAN.py` executes training at import time and has no `main()`.
- `tools/calibration/*.py` and `tools/stage_real_pairs.py` default to one annotated frame, `Datasets/processed/annotations/B58-B3-S2_100_Electron_TLD_Custom_1.66_um__manual`; pass `--gt-dir` / `--gt` to use another. Several scripts also carry dated dataset names as defaults (for example `unet_orientation_7`, `set4`, `2026-03-03_23-47-38_2086` in `UNet/library/config.json`); replace them with your own folders.
- `CycleGAN/requirements.txt` pins `numpy~=1.26`, `torch~=2.3` and lists `opensimplex`, which no code imports; the root `requirements.txt` states only lower bounds.
