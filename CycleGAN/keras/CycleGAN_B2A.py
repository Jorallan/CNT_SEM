# CycleGan_B2A.py
"""
Hard-coded B → A inference (masks → SEM) using CycleGAN_Inference.
No config.yaml. No CLI arguments.

You only need to adjust:
    MASK_DIR
    OUT_DIR
    MODEL_PATH

This script will:
    - load your CycleGAN checkpoint
    - load all B-domain masks
    - generate SEM-like A-domain images
    - save them in OUT_DIR
"""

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
# Import inference helper
# -------------------------------------------------------------------------
try:
    from CycleGAN_Inference import cyclegan_infer_folder
except Exception:
    print("ERROR: Could not import CycleGAN_Inference.cyclegan_infer_folder")
    print("Check that CycleGAN_Inference.py exists in CycleGAN/keras")
    raise

# -------------------------------------------------------------------------
# HARD-CODE YOUR PATHS HERE
# -------------------------------------------------------------------------

# 1) INPUT B-domain masks
MASK_DIR = os.path.join(
    CNT_SEM_ROOT,
    "Datasets", "raw", "masks", "unet_orientation_3", "merge_full"
)

# 2) OUTPUT A-domain SEM-like images
OUT_DIR = os.path.join(
    CNT_SEM_ROOT,
    "Datasets", "processed", "cyclegan", "Synthetic SEM", "2026-02-20_15-58-55_0141ttt"
)

# 3) MODEL CHECKPOINT (use model.keras or a specific ckpt)
MODEL_PATH = os.path.join(
    CYCLEGAN_ROOT,
    "Models", "2026-02-20_15-58-55",
    "ckpt_epoch-0141_gmean-1.204777.keras"
)

# -------------------------------------------------------------------------
# MAIN INFERENCE FUNCTION
# -------------------------------------------------------------------------
def main():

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
        invert_images=False     # set True only if your training used inverted images
    )

    print("DONE.")
    print("SEM-like images saved to:")
    print("   ", OUT_DIR)


# -------------------------------------------------------------------------
# Entry point
# -------------------------------------------------------------------------
if __name__ == "__main__":
    main()
