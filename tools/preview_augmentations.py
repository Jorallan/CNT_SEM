# -*- coding: utf-8 -*-
"""
Generate a few offline augmented examples (image + mask) using data_augmentation. 

For each selected image/mask pair we save:
  - <basename>_image_split.png  (left: original image, right: augmented image)
  - <basename>_mask_split.png   (left: original mask,  right: augmented mask)

Assumptions:
  - Images and masks are single-channel (H, W) or (H, W, 1)
  - Mask filenames mirror image filenames (same name, different root dir)
"""

import os
import random

import numpy as np
from PIL import Image

import HelperFunctions          # your existing utilities :contentReference[oaicite:0]{index=0}
import data_augmentation        # our new augmentation module (AUGMENT, augment_pair)


# -------------------------------------------------------------------------
# USER SETTINGS
# -------------------------------------------------------------------------
# Point these to the SAME dirs you use for UNet training
IMAGE_DIR = r"CycleGAN\Datasets\processed\sem_cyclegan_merge\processed"
MASK_DIR  = r"CycleGAN\Datasets\raw\masks\unet_orientation\merge_lines"

OUTPUT_DIR = r"preview_augmented_pairs"   # will be created if missing
NUM_SAMPLES = 5                           # how many random pairs to visualize

# If True, script will temporarily override data_augmentation.AUGMENT to True
FORCE_AUGMENT_ON = True


# -------------------------------------------------------------------------
# Helper functions
# -------------------------------------------------------------------------
def _to_uint8_single(arr: np.ndarray) -> np.ndarray:
    """
    Normalize a single-channel float array to 0-255 uint8 for visualization.
    Accepts (H, W) or (H, W, 1).
    """
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]

    arr = np.array(arr, dtype="float32")
    vmin = float(arr.min())
    vmax = float(arr.max())

    if vmax > vmin:
        arr = (arr - vmin) / (vmax - vmin)
    else:
        arr = np.zeros_like(arr, dtype="float32")

    arr = (arr * 255.0).clip(0, 255).astype("uint8")
    return arr


def _concat_horiz(left: np.ndarray, right: np.ndarray) -> Image.Image:
    """
    Horizontally concatenate two single-channel arrays into one RGB image:

      [ left | right ]

    Inputs: (H, W) or (H, W, 1) float arrays.
    """
    left_u8  = _to_uint8_single(left)
    right_u8 = _to_uint8_single(right)

    h1, w1 = left_u8.shape
    h2, w2 = right_u8.shape

    # Basic sanity: if sizes mismatch, crop to min height/width
    H = min(h1, h2)
    W = min(w1, w2)
    left_u8  = left_u8[:H, :W]
    right_u8 = right_u8[:H, :W]

    # Create side-by-side RGB image
    canvas = Image.new("L", (2 * W, H))
    left_img = Image.fromarray(left_u8, mode="L")
    right_img = Image.fromarray(right_u8, mode="L")

    canvas.paste(left_img,  (0,     0))
    canvas.paste(right_img, (W,     0))

    return canvas.convert("RGB")


# -------------------------------------------------------------------------
# Main logic
# -------------------------------------------------------------------------
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Optionally force augmentation on for this script only
    old_augment_flag = getattr(data_augmentation, "AUGMENT", True)
    if FORCE_AUGMENT_ON:
        data_augmentation.AUGMENT = True

    # Get image file list
    image_files = HelperFunctions.get_image_file_paths_from_directory(IMAGE_DIR)
    if len(image_files) == 0:
        raise RuntimeError(f"No images found in IMAGE_DIR={IMAGE_DIR}")

    # Pick a few random samples
    num = min(NUM_SAMPLES, len(image_files))
    chosen_files = random.sample(image_files, num)

    print(f"[preview_augment] Using IMAGE_DIR={IMAGE_DIR}")
    print(f"[preview_augment] Using MASK_DIR ={MASK_DIR}")
    print(f"[preview_augment] Will generate {num} samples in {OUTPUT_DIR}")

    for idx, img_path in enumerate(chosen_files):
        base_name = os.path.basename(img_path)
        name_no_ext, _ = os.path.splitext(base_name)

        # Derive mask path by replacing root directory, as in your UNet dataset :contentReference[oaicite:1]{index=1}
        mask_path = img_path.replace(IMAGE_DIR, MASK_DIR)

        if not os.path.isfile(mask_path):
            print(f"[preview_augment] WARNING: no mask for {img_path}, skipping.")
            continue

        # --- Load original image and mask as float in [0,1], single-channel ---
        img_arr = HelperFunctions.load_and_preprocess_images(
            img_path,
            normalization_range=(0, 1),
            output_channels=1,
            contrast_optimization_range=None,
        )[0]  # shape (H, W, 1)

        mask_arr = HelperFunctions.load_and_preprocess_images(
            mask_path,
            normalization_range=(0, 1),
            output_channels=1,
            threshold_value=0.5,
            contrast_optimization_range=None,
        )[0]  # shape (H, W, 1)

        # Strip channel for augment_pair if needed
        if img_arr.ndim == 3 and img_arr.shape[-1] == 1:
            img_in = img_arr[..., 0]
        else:
            img_in = img_arr

        if mask_arr.ndim == 3 and mask_arr.shape[-1] == 1:
            mask_in = mask_arr[..., 0]
        else:
            mask_in = mask_arr

        # --- Apply our on-the-fly augmentation once ---
        # This uses exactly the same logic as during training.
        aug_img, aug_mask = data_augmentation.augment_pair(img_in, mask_in)

        # --- Build visualization panels (vertically split: left=orig, right=aug) ---
        img_split  = _concat_horiz(img_in,  aug_img)
        mask_split = _concat_horiz(mask_in, aug_mask)

        # --- Save results ---
        out_img_path  = os.path.join(OUTPUT_DIR, f"{name_no_ext}_image_split.png")
        out_mask_path = os.path.join(OUTPUT_DIR, f"{name_no_ext}_mask_split.png")

        img_split.save(out_img_path)
        mask_split.save(out_mask_path)

        print(f"[preview_augment] Saved: {out_img_path}")
        print(f"[preview_augment]         {out_mask_path}")

    # Restore original AUGMENT flag
    data_augmentation.AUGMENT = old_augment_flag
    print("[preview_augment] Done.")


if __name__ == "__main__":
    main()

