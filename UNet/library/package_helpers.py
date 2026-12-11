import json
import os
import random
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image


IMAGE_EXTENSIONS = (".tif", ".tiff", ".png", ".bmp", ".jpg", ".jpeg", ".gif")


def ensure_dir(path):
    """Create `path` (and parents) if it does not exist."""
    Path(path).mkdir(parents=True, exist_ok=True)


def list_image_files(directory):
    """Return the sorted image paths (tif, png, bmp, jpg, gif) directly inside `directory`, or [] if it is missing."""
    directory = Path(directory)
    if not directory.is_dir():
        return []
    return sorted(
        str(path)
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def resolve_path(root_dir, path_str):
    """Resolve `path_str` against `root_dir` (or the working directory if empty) unless it is absolute; returns a string."""
    path = Path(path_str)
    if path.is_absolute():
        return str(path)
    base_dir = Path.cwd() if root_dir in {None, ""} else Path(root_dir)
    if not base_dir.is_absolute():
        base_dir = (Path.cwd() / base_dir).resolve()
    return str((base_dir / path).resolve())


def numeric_file_key(path):
    """Return the last number in a file stem as a string without leading zeros (e.g. 'tile_0007' -> '7'), or None."""
    stem = Path(path).stem
    numbers = re.findall(r"\d+", stem)
    if not numbers:
        return None
    return str(int(numbers[-1]))


def build_related_file_index(directory):
    """Index the images of a folder by lower-case stem and by trailing number, for matching images to masks."""
    by_stem = {}
    by_numeric = {}
    for path in list_image_files(directory):
        stem = Path(path).stem.lower()
        by_stem[stem] = path
        key = numeric_file_key(path)
        if key is not None:
            by_numeric.setdefault(key, []).append(path)
    for candidates in by_numeric.values():
        candidates.sort()
    return {"by_stem": by_stem, "by_numeric": by_numeric}


def find_related_file(source_path, target_index):
    """Find the file in `target_index` matching `source_path` by exact stem, else by trailing number; None if no match."""
    stem = Path(source_path).stem.lower()
    exact = target_index["by_stem"].get(stem)
    if exact is not None:
        return exact
    key = numeric_file_key(source_path)
    if key is None:
        return None
    candidates = target_index["by_numeric"].get(key, [])
    return candidates[0] if candidates else None


def pair_images_and_masks(image_dir, mask_dir):
    """Pair each image in `image_dir` with its mask in `mask_dir`; returns (list of {image_path, mask_path}, images without mask). Raises if no pair exists."""
    image_paths = list_image_files(image_dir)
    mask_index = build_related_file_index(mask_dir)
    pairs = []
    missing = []
    for image_path in image_paths:
        mask_path = find_related_file(image_path, mask_index)
        if mask_path is None:
            missing.append(image_path)
            continue
        pairs.append({"image_path": image_path, "mask_path": mask_path})
    if not pairs:
        raise FileNotFoundError(f"No image/mask pairs found for {image_dir} and {mask_dir}.")
    return pairs, missing


def split_pairs(pairs, train_fraction=0.8, seed=1234):
    """Shuffle the pairs with `seed` and split them into (train, validation) by `train_fraction`."""
    items = list(pairs)
    random.Random(seed).shuffle(items)
    split_index = int(len(items) * float(train_fraction))
    return items[:split_index], items[split_index:]


def load_grayscale_image(path, contrast_percentiles=None):
    """Load an image as float32 grayscale in [0, 1].

    Optionally clips to the (low, high) percentiles in `contrast_percentiles`, then
    shifts to zero minimum and divides by the maximum.
    """
    image = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    if contrast_percentiles is not None:
        low, high = contrast_percentiles
        if low is not None and high is not None and low < high:
            low_value = np.percentile(image, low)
            high_value = np.percentile(image, high)
            image = np.clip(image, low_value, high_value)
    image -= image.min()
    max_value = image.max()
    if max_value > 0:
        image /= max_value
    return image.astype(np.float32)


def load_binary_mask(path, target_hw=None):
    """Load a mask as float32 {0, 1} (any non-zero pixel is 1), nearest-neighbour resized to `target_hw` = (H, W) if given."""
    mask = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
    if target_hw is not None and mask.shape != tuple(target_hw):
        target_h, target_w = target_hw
        mask = np.asarray(
            Image.fromarray(mask).resize((target_w, target_h), resample=Image.Resampling.NEAREST),
            dtype=np.uint8,
        )
    return (mask > 0).astype(np.float32)


def pad_to_tile(image, tile_h, tile_w):
    """Reflect-pad an image on the bottom/right up to tile_h x tile_w; returns (padded image, (pad_h, pad_w))."""
    height, width = image.shape[:2]
    pad_h = max(0, tile_h - height)
    pad_w = max(0, tile_w - width)
    if pad_h == 0 and pad_w == 0:
        return image, (0, 0)
    if image.ndim == 2:
        padded = np.pad(image, ((0, pad_h), (0, pad_w)), mode="reflect")
    else:
        padded = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    return padded, (pad_h, pad_w)


def sliding_window_positions(length, tile_length, overlap):
    """Start offsets of tiles of `tile_length` along an axis of `length` with `overlap` pixels, the last one flush with the end."""
    if tile_length >= length:
        return [0]
    step = max(1, tile_length - overlap)
    starts = list(range(0, max(length - tile_length + 1, 1), step))
    last_start = length - tile_length
    if starts[-1] != last_start:
        starts.append(last_start)
    return starts


def sliding_window_predict(image, tile_hw, overlap, predict_tile_fn):
    """Predict a 2D image tile by tile and average the overlaps.

    `predict_tile_fn` maps a (tile_h, tile_w) float array to a same-sized
    probability map; `tile_hw` is (tile_h, tile_w) and `overlap` is in pixels.
    """
    tile_h, tile_w = tile_hw
    height, width = image.shape
    accum = np.zeros((height, width), dtype=np.float32)
    counts = np.zeros((height, width), dtype=np.float32)

    for y0 in sliding_window_positions(height, tile_h, overlap):
        for x0 in sliding_window_positions(width, tile_w, overlap):
            tile = image[y0 : y0 + tile_h, x0 : x0 + tile_w]
            padded_tile, (pad_h, pad_w) = pad_to_tile(tile, tile_h, tile_w)
            pred = predict_tile_fn(padded_tile)
            if pad_h or pad_w:
                pred = pred[: pred.shape[0] - pad_h, : pred.shape[1] - pad_w]
            accum[y0 : y0 + pred.shape[0], x0 : x0 + pred.shape[1]] += pred
            counts[y0 : y0 + pred.shape[0], x0 : x0 + pred.shape[1]] += 1.0

    counts = np.maximum(counts, 1.0)
    return accum / counts


def create_binary_overlay(input_path, prediction_path, output_path, threshold=0.5):
    """Save an RGB overlay of the thresholded prediction (red, 50% blend) on the input image."""
    original = Image.open(input_path).convert("RGB")
    prediction = np.asarray(Image.open(prediction_path).convert("L"), dtype=np.uint8)
    mask = prediction >= int(threshold * 255)
    original_np = np.asarray(original, dtype=np.uint8)
    overlay = original_np.copy()
    overlay[mask] = [255, 0, 0]
    blended = (0.5 * overlay + 0.5 * original_np).astype(np.uint8)
    Image.fromarray(blended).save(output_path)


def create_raw_overlay(input_path, raw_path, output_path):
    """Save an overlay where the raw probability map (min-max scaled) is the opacity of a red layer on the input image."""
    original = Image.open(input_path).convert("RGB")
    prediction = np.asarray(Image.open(raw_path), dtype=np.float32)
    pred_min = float(prediction.min())
    pred_max = float(prediction.max())
    if pred_max > pred_min:
        prediction = (prediction - pred_min) / (pred_max - pred_min)
    else:
        prediction = np.zeros_like(prediction)
    alpha = Image.fromarray((prediction * 255.0).astype(np.uint8), mode="L")
    original_rgba = original.convert("RGBA")
    red_layer = Image.new("RGBA", original.size, (255, 0, 0, 0))
    red_layer.putalpha(alpha)
    overlay = Image.alpha_composite(original_rgba, red_layer).convert("RGB")
    overlay.save(output_path)


def save_json(path, data):
    """Write `data` as indented JSON, creating the parent folder."""
    ensure_dir(Path(path).parent)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)


def load_json(path):
    """Read and return a JSON file."""
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def timestamp():
    """Current local time as YYYY-MM-DD_HH-MM-SS, used in run folder names."""
    return time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())
