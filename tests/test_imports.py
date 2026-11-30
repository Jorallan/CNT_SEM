"""Every module that is safe to import imports cleanly.

Not listed on purpose: ``CycleGAN/h5/run_CycleGAN.py``, which starts a training
run at import time, and ``FiberAnnotator/tools/demo_drag_and_drop.py``, an
interactive Tk demo.
"""
import pytest

OPTIONAL = {
    "tensorflow", "keras", "torch", "segmentation_models_pytorch", "albumentations",
    "nnunetv2", "tkinter", "opensimplex", "torchmetrics",
}

MODULES = [
    ("tools", "common_io"),
    ("tools", "SemImagesProcessing"),
    ("tools", "extract_cyclegan_configs"),
    ("tools", "generate_unet_orientation_training_data"),
    ("tools", "mask_edit"),
    ("tools", "postprocess_masks"),
    ("tools", "preprocess_sem_and_stats"),
    ("tools", "preview"),
    ("tools", "stage_real_pairs"),
    ("tools/calibration", "cnt_descriptors"),
    ("tools/calibration", "cnt_geom_stats"),
    ("tools/calibration", "check_polarity"),
    ("tools/calibration", "score_all_annotated"),
    ("tools/calibration", "sweep_decision_threshold"),
    ("tools/calibration", "validate_against_manual_gt"),
    ("UNet", "comparison"),
    ("UNet/library", "package_helpers"),
    ("UNet/library", "infer_UNet"),
    ("UNet/library", "train_UNet"),
    ("UNet/local", "unet_helpers"),
    ("UNet/local", "data_augmentation"),
    ("UNet/local", "unet_architecture"),
    ("UNet/local", "infer_UNet"),
    ("UNet/local", "train_UNet"),
    ("UNet/adaptive", "train_nnunet_lines"),
    ("UNet/adaptive", "inference_nnunet_lines"),
    ("CycleGAN", "plot_cyclegan_runs"),
    ("CycleGAN/h5", "HelperFunctions"),
    ("CycleGAN/h5", "Measurements"),
    ("CycleGAN/h5", "CycleGAN"),
    ("CycleGAN/h5", "CycleGAN_B2A"),
    ("CycleGAN/h5", "CycleGAN_Inf_h5"),
    ("CycleGAN/keras", "HelperFunctions"),
    ("CycleGAN/keras", "CycleGAN"),
    ("CycleGAN/keras", "CycleGAN_Inference"),
    ("FiberAnnotator/tools", "utilities"),
    ("FiberAnnotator/tools", "spline"),
    ("FiberAnnotator/tools", "postprocess_splines"),
    ("FiberAnnotator/tools", "customized_classes"),
    ("FiberAnnotator", "FiberAnnotator"),
]


@pytest.mark.parametrize("rel_dir,name", MODULES, ids=[f"{d}:{n}" for d, n in MODULES])
def test_module_imports(load, rel_dir, name):
    try:
        mod = load(rel_dir, name)
    except ModuleNotFoundError as exc:
        # A missing third-party dependency is a skip; a missing repo module is a failure.
        if exc.name and exc.name.split(".")[0] in OPTIONAL:
            pytest.skip(f"optional dependency not installed: {exc.name}")
        raise
    assert mod is not None
