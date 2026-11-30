"""``--help`` of every command-line script exits 0 and prints a usage line."""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from conftest import ROOT

SCRIPTS = [
    "tools/SemImagesProcessing.py",
    "tools/generate_unet_orientation_training_data.py",
    "tools/mask_edit.py",
    "tools/postprocess_masks.py",
    "tools/preview.py",
    "tools/stage_real_pairs.py",
    "tools/calibration/check_polarity.py",
    "tools/calibration/cnt_descriptors.py",
    "tools/calibration/cnt_geom_stats.py",
    "tools/calibration/score_all_annotated.py",
    "tools/calibration/sweep_decision_threshold.py",
    "tools/calibration/validate_against_manual_gt.py",
    "UNet/comparison.py",
    "UNet/library/infer_UNet.py",
    "UNet/library/train_UNet.py",
    "UNet/local/infer_UNet.py",
    "UNet/local/train_UNet.py",
    "UNet/adaptive/train_nnunet_lines.py",
    "UNet/adaptive/inference_nnunet_lines.py",
    "CycleGAN/h5/CycleGAN_B2A.py",
    "CycleGAN/keras/CycleGAN_B2A.py",
    "CycleGAN/h5/CycleGAN_Inf_h5.py",
    "CycleGAN/keras/CycleGAN_Inference.py",
    "CycleGAN/keras/run_CycleGAN.py",
]


def _run(script):
    try:
        return subprocess.run(
            [sys.executable, str(ROOT / script), "--help"],
            cwd=ROOT, capture_output=True, text=True, timeout=90,
        )
    except subprocess.TimeoutExpired:
        return None


@pytest.fixture(scope="module")
def help_results():
    # Run all scripts concurrently; each one mostly waits on its imports.
    with ThreadPoolExecutor(max_workers=8) as pool:
        return dict(zip(SCRIPTS, pool.map(_run, SCRIPTS)))


@pytest.mark.parametrize("script", SCRIPTS)
def test_help(help_results, script):
    result = help_results[script]
    assert result is not None, f"{script} --help timed out"
    if result.returncode != 0 and "Missing package dependencies" in (result.stderr + result.stdout):
        pytest.skip("optional dependency missing")
    assert result.returncode == 0, result.stderr[-500:]
    assert "usage" in (result.stdout + result.stderr).lower()
