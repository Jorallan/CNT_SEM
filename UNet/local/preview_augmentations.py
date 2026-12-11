# -*- coding: utf-8 -*-
"""
Preview the local on-the-fly augmentation pipeline used by UNet_lines.

For each sampled image/mask pair this script writes two split panels:
  - original image | augmented image
  - original mask  | augmented mask
"""

import os
import random

import numpy as np
from PIL import Image

import data_augmentation
import unet_helpers as helpers


FILE_DIR = os.path.abspath(os.path.dirname(__file__))
ROOT_DIR = os.path.abspath(os.path.join(FILE_DIR, "..", ".."))

IMAGE_DIR = os.path.join(ROOT_DIR, "Datasets", "raw", "sem", "corrected")
MASK_DIR = os.path.join(ROOT_DIR, "Datasets", "raw", "masks", "unet_orientation", "merge_lines")
OUTPUT_DIR = os.path.join(FILE_DIR, "preview_augmented_pairs")

NUM_SAMPLES = 5


def _to_uint8_single(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    arr = np.asarray(arr, dtype="float32")
    arr_min = float(arr.min())
    arr_max = float(arr.max())
    if arr_max > arr_min:
        arr = (arr - arr_min) / (arr_max - arr_min)
    else:
        arr = np.zeros_like(arr, dtype="float32")
    return (arr * 255.0).clip(0, 255).astype("uint8")


def _concat_horiz(left: np.ndarray, right: np.ndarray) -> Image.Image:
    left_u8 = _to_uint8_single(left)
    right_u8 = _to_uint8_single(right)

    height = min(left_u8.shape[0], right_u8.shape[0])
    width = min(left_u8.shape[1], right_u8.shape[1])
    left_u8 = left_u8[:height, :width]
    right_u8 = right_u8[:height, :width]

    canvas = Image.new("L", (2 * width, height))
    canvas.paste(Image.fromarray(left_u8, mode="L"), (0, 0))
    canvas.paste(Image.fromarray(right_u8, mode="L"), (width, 0))
    return canvas.convert("RGB")


def main() -> None:
    """Save before/after augmentation comparisons (image and mask) for a few random pairs from IMAGE_DIR / MASK_DIR to OUTPUT_DIR."""
    helpers.ensure_dirs(OUTPUT_DIR)
    image_files = helpers.get_image_file_paths_from_directory(IMAGE_DIR)

    valid_pairs = []
    for image_path in image_files:
        mask_path = image_path.replace(IMAGE_DIR, MASK_DIR, 1)
        if os.path.isfile(mask_path):
            valid_pairs.append((image_path, mask_path))

    if not valid_pairs:
        raise RuntimeError(
            f"No image/mask pairs found for IMAGE_DIR={IMAGE_DIR}, MASK_DIR={MASK_DIR}"
        )

    sample_count = min(NUM_SAMPLES, len(valid_pairs))
    chosen_pairs = random.sample(valid_pairs, sample_count)

    for image_path, mask_path in chosen_pairs:
        base_name = os.path.splitext(os.path.basename(image_path))[0]

        image_arr = helpers.load_and_preprocess_images(
            image_path,
            normalization_range=(0, 1),
            output_channels=1,
            contrast_optimization_range=None,
        )[0]
        mask_arr = helpers.load_and_preprocess_images(
            mask_path,
            normalization_range=(0, 1),
            output_channels=1,
            threshold_value=0.5,
            contrast_optimization_range=None,
        )[0]

        image_in = image_arr[..., 0] if image_arr.ndim == 3 else image_arr
        mask_in = mask_arr[..., 0] if mask_arr.ndim == 3 else mask_arr

        image_aug, mask_aug = data_augmentation.augment_pair(image_in, mask_in, is_training=True)

        _concat_horiz(image_in, image_aug).save(
            os.path.join(OUTPUT_DIR, f"{base_name}_image_split.png")
        )
        _concat_horiz(mask_in, mask_aug).save(
            os.path.join(OUTPUT_DIR, f"{base_name}_mask_split.png")
        )


if __name__ == "__main__":
    main()
