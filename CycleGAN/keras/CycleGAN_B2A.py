# CycleGan_B2A.py
"""
B → A inference (masks → SEM) using CycleGAN_Inference.
No config.yaml; paths come from the command line:

    python CycleGAN/keras/CycleGAN_B2A.py --model-path CycleGAN/Models/<run>/latest.keras [--mask-dir <masks>] [--out-dir <output>]

This script will:
    - load a trained CycleGAN checkpoint
    - load all B-domain masks
    - generate SEM-like A-domain images
    - save them in OUT_DIR
"""

import argparse
import os
import sys
from pathlib import Path

# -------------------------------------------------------------------------
# Backend: always torch unless overridden
# -------------------------------------------------------------------------
os.environ.setdefault("KERAS_BACKEND", "torch")

# -------------------------------------------------------------------------
# Path resolution relative to project layout
# -------------------------------------------------------------------------
CNT_SEM_ROOT = Path.cwd().resolve()
CYCLEGAN_ROOT = CNT_SEM_ROOT / "CycleGAN"
V0_DIR = CYCLEGAN_ROOT / "keras"
for p in (str(V0_DIR), str(CYCLEGAN_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

if CYCLEGAN_ROOT not in sys.path:
    sys.path.insert(0, CYCLEGAN_ROOT)

# -------------------------------------------------------------------------
# Paths (command-line arguments; the defaults below apply to the two folders)
# -------------------------------------------------------------------------
# 1) INPUT B-domain masks
DEFAULT_MASK_DIR = os.path.join(
    CNT_SEM_ROOT,
    "Datasets", "raw", "masks", "unet_orientation_7", "merge_full"
)

# 2) OUTPUT A-domain SEM-like images
DEFAULT_OUT_DIR = os.path.join(
    CNT_SEM_ROOT,
    "Datasets", "processed", "cyclegan", "Synthetic SEM", "keras_test"
)

# 3) MODEL CHECKPOINT (model.keras, latest.keras or a specific checkpoint): required.


def parse_args():
    """Parse the command line (--model-path required; --mask-dir, --out-dir)."""
    ap = argparse.ArgumentParser(description="CycleGAN B -> A inference (masks -> synthetic SEM), keras checkpoints.")
    ap.add_argument("--model-path", required=True, help="Path to the .keras checkpoint, e.g. CycleGAN/Models/<run>/latest.keras.")
    ap.add_argument("--mask-dir", default=DEFAULT_MASK_DIR, help="Folder with the B-domain masks.")
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Folder for the generated SEM-like images.")
    return ap.parse_args()


# -------------------------------------------------------------------------
# MAIN INFERENCE FUNCTION
# -------------------------------------------------------------------------
def main():
    """Translate the masks in --mask-dir to synthetic SEM (B -> A) with a `.keras` checkpoint, tiled with 50% overlap, into --out-dir."""
    args = parse_args()
    MASK_DIR, OUT_DIR, MODEL_PATH = args.mask_dir, args.out_dir, args.model_path

    try:
        from CycleGAN_Inference import cyclegan_infer_folder
    except Exception:
        print("ERROR: Could not import CycleGAN_Inference.cyclegan_infer_folder")
        print("Check that CycleGAN_Inference.py exists in CycleGAN/keras")
        raise

    print("----------------------------------------")
    print("    Hard-coded CycleGAN B -> A inference")
    print("----------------------------------------")
    print("CNT_SEM_ROOT :", CNT_SEM_ROOT)
    print("MASK_DIR     :", MASK_DIR)
    print("OUT_DIR      :", OUT_DIR)
    print("MODEL_PATH   :", MODEL_PATH)
    print("----------------------------------------")

    # Make sure output exists
    os.makedirs(OUT_DIR, exist_ok=True)

    # -----------------------------
    # Perform B → A inference
    # -----------------------------
    cyclegan_infer_folder(
        files=MASK_DIR,
        output_directory=OUT_DIR,
        source_domain="B",      # B (masks) → A (SEM)
        model_path=MODEL_PATH,
        tile_images=True,       # ALWAYS tile = avoids shape mismatch
        min_overlap=0.50,       # 50% overlap removes seams
        use_gpu=True,           # use GPU if available
        invert_images=False     # set True only if training used inverted images
    )

    print("DONE.")
    print("SEM-like images saved to:")
    print("   ", OUT_DIR)


# -------------------------------------------------------------------------
# Entry point
# -------------------------------------------------------------------------
if __name__ == "__main__":
    main()
