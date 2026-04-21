import math
import os
import re
import time
from typing import Iterable, Optional

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu
from skimage.segmentation import watershed


IMAGE_EXTENSIONS = (".tif", ".tiff", ".png", ".bmp", ".jpg", ".jpeg", ".gif")


class Measure:
    """
    Minimal measurement helper used by the local UNet pipeline.

    The legacy project shipped a much larger ``Measurements.py`` module. For the
    self-contained ``UNet_lines`` refactor we only keep the segmentation logic
    that the training and inference scripts actually use.
    """

    @staticmethod
    def segment(
        image,
        threshold: float = -1.0,
        apply_watershed: bool = True,
        min_distance: int = 9,
        dark_background: bool = False,
    ) -> np.ndarray:
        """
        Convert a grayscale image into a binary mask.

        If ``threshold < 0`` we use Otsu thresholding. Optional watershed is
        applied to split touching regions before the final binary mask is
        returned.
        """
        img = np.asarray(image).copy()

        if threshold < 0:
            threshold = threshold_otsu(img)

        if dark_background:
            mask = img > threshold
        else:
            mask = img < threshold

        if (not apply_watershed) or np.min(mask) == np.max(mask):
            return np.asarray(mask * 255, dtype="uint8")

        distance = ndimage.distance_transform_edt(mask)
        distance = ndimage.gaussian_filter(distance, sigma=1)

        local_max = peak_local_max(distance, min_distance=min_distance)
        local_maxima = np.zeros_like(img, dtype="uint8")
        if local_max.size > 0:
            local_maxima[tuple(local_max.T)] = 1

        markers = ndimage.label(local_maxima)[0]
        labels = watershed(
            -distance,
            markers,
            connectivity=np.ones((3, 3)),
            mask=mask,
            watershed_line=apply_watershed,
        )
        return np.asarray((labels > 0) * 255, dtype="uint8")


def ensure_dirs(*paths) -> None:
    """Create one or more directories if they do not already exist."""
    for path in paths:
        if path is None:
            continue
        if isinstance(path, (list, tuple, set)):
            ensure_dirs(*path)
            continue
        os.makedirs(path, exist_ok=True)


def to_abs_path(root_dir: str, path_str: Optional[str]) -> Optional[str]:
    """Resolve a path relative to the CNT_SEM root."""
    if path_str is None:
        return None
    if os.path.isabs(path_str):
        return path_str
    return os.path.join(root_dir, path_str)


def get_image_file_paths_from_directory(directory: str) -> list[str]:
    """Return sorted image files from ``directory``."""
    if not os.path.isdir(directory):
        return []
    return sorted(
        os.path.join(directory, file_name)
        for file_name in os.listdir(directory)
        if file_name.lower().endswith(IMAGE_EXTENSIONS)
    )


def resolve_first_existing_path(root_dir: str, *relative_candidates: str) -> str:
    """
    Resolve the first existing path from a list of repo-relative candidates.

    This keeps the runner scripts easy to read while still tolerating small
    layout differences in local datasets.
    """
    checked_paths = []
    for relative_path in relative_candidates:
        absolute_path = to_abs_path(root_dir, relative_path)
        checked_paths.append(absolute_path)
        if absolute_path is not None and os.path.exists(absolute_path):
            return absolute_path
    raise FileNotFoundError(
        "None of the candidate paths exist: " + ", ".join(path for path in checked_paths if path)
    )


def _numeric_file_key(path: str) -> Optional[str]:
    """
    Extract the trailing numeric token from a file name.

    Examples:
    - ``sem_full_00032.tif`` -> ``32``
    - ``cnt_orient_0032_merge.png`` -> ``32``
    """
    stem = os.path.splitext(os.path.basename(path))[0]
    numbers = re.findall(r"\d+", stem)
    if not numbers:
        return None
    return str(int(numbers[-1]))


def build_related_file_index(directory: str) -> dict[str, dict[str, list[str]] | dict[str, str]]:
    """
    Index files by exact stem and by numeric tile id.

    The SEM images and mask files in this project do not always share the same
    file naming convention, so training pairs are matched through this index.
    """
    by_stem: dict[str, str] = {}
    by_numeric: dict[str, list[str]] = {}

    for path in get_image_file_paths_from_directory(directory):
        stem = os.path.splitext(os.path.basename(path))[0].lower()
        by_stem[stem] = path

        numeric_key = _numeric_file_key(path)
        if numeric_key is not None:
            by_numeric.setdefault(numeric_key, []).append(path)

    for candidates in by_numeric.values():
        candidates.sort()

    return {
        "by_stem": by_stem,
        "by_numeric": by_numeric,
    }


def find_related_file(
    source_path: str,
    target_dir: str,
    target_index: Optional[dict[str, dict[str, list[str]] | dict[str, str]]] = None,
) -> Optional[str]:
    """
    Find the most likely corresponding file in ``target_dir`` for ``source_path``.

    We first try an exact stem match. If the naming schemes differ, we fall back
    to the trailing numeric tile id, which matches the SEM and mask datasets
    used by ``UNet_lines``.
    """
    if target_index is None:
        target_index = build_related_file_index(target_dir)

    by_stem = target_index["by_stem"]
    by_numeric = target_index["by_numeric"]

    source_stem = os.path.splitext(os.path.basename(source_path))[0].lower()
    exact_match = by_stem.get(source_stem)
    if exact_match is not None:
        return exact_match

    numeric_key = _numeric_file_key(source_path)
    if numeric_key is None:
        return None

    candidates = by_numeric.get(numeric_key, [])
    if not candidates:
        return None

    return candidates[0]


def load_and_preprocess_images(
    input_dir_or_filelist,
    threshold_value=None,
    normalization_range=(-1, 1),
    output_channels=1,
    contrast_optimization_range=None,
) -> np.ndarray:
    """
    Load one or more images and normalize them into float32 tensors.

    This is the small subset of the original helper module that the UNet
    training and inference code actually relies on.
    """
    images = []
    if isinstance(input_dir_or_filelist, (str, os.PathLike)):
        if os.path.isdir(input_dir_or_filelist):
            file_list = get_image_file_paths_from_directory(str(input_dir_or_filelist))
        else:
            file_list = [str(input_dir_or_filelist)]
    else:
        file_list = list(input_dir_or_filelist)

    for file_name in file_list:
        image = np.array(Image.open(file_name), dtype="float32")

        if not (2 <= len(image.shape) <= 3 and output_channels in (1, 3)):
            raise ValueError(f"Invalid image format for {file_name}")

        if len(image.shape) == 3 and output_channels == 1:
            image = np.average(image, axis=-1)
        if len(image.shape) == 2:
            image = image[:, :, np.newaxis]

        if (
            contrast_optimization_range is not None
            and contrast_optimization_range[0] > 0
            and contrast_optimization_range[1] < 100
        ):
            lower_bound = np.percentile(image, contrast_optimization_range[0])
            upper_bound = np.percentile(image, contrast_optimization_range[1])
            image = np.where(image <= lower_bound, lower_bound, image)
            image = np.where(image >= upper_bound, upper_bound, image)

        if normalization_range is not None:
            image = image - np.min(image)
            max_value = np.max(image)
            if max_value > 0:
                image = image / max_value
            else:
                image = image * 0.0

            if threshold_value is not None:
                image = image > threshold_value

            image = normalization_range[0] + (
                normalization_range[1] - normalization_range[0]
            ) * image

        image = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)
        images.append(image)

    return np.array(images, dtype="float32")


def tile_image(
    img: np.ndarray,
    tile_size_w: int,
    tile_size_h: int,
    min_overlap: int = 2,
    normalization_range=None,
    normalize_tiles_individually: bool = True,
) -> np.ndarray:
    """Split an image into overlapping tiles."""
    image_size_w = img.shape[1]
    image_size_h = img.shape[0]

    no_of_x_tiles = math.ceil(image_size_w / tile_size_w)
    no_of_y_tiles = math.ceil(image_size_h / tile_size_h)

    if (no_of_x_tiles > 1) and (
        (tile_size_w - (image_size_w % tile_size_w)) % tile_size_w <= min_overlap
    ):
        no_of_x_tiles += 1
    if (no_of_y_tiles > 1) and (
        (tile_size_h - (image_size_h % tile_size_h)) % tile_size_h <= min_overlap
    ):
        no_of_y_tiles += 1

    no_of_tiles = no_of_x_tiles * no_of_y_tiles
    img_tiles = np.zeros((no_of_tiles, tile_size_h, tile_size_w, 1), dtype="float32")

    k = 0
    for i in range(no_of_x_tiles):
        if no_of_x_tiles > 1:
            offset_x = math.ceil(
                i
                * (
                    tile_size_w
                    - ((tile_size_w * no_of_x_tiles - image_size_w) / (no_of_x_tiles - 1))
                )
            )
        else:
            offset_x = 0

        for j in range(no_of_y_tiles):
            if no_of_y_tiles > 1:
                offset_y = math.ceil(
                    j
                    * (
                        tile_size_h
                        - ((tile_size_h * no_of_y_tiles - image_size_h) / (no_of_y_tiles - 1))
                    )
                )
            else:
                offset_y = 0

            img_tiles[k, :, :, :] = img[
                offset_y : min(offset_y + tile_size_h, image_size_h),
                offset_x : min(offset_x + tile_size_w, image_size_w),
                :,
            ]
            k += 1

    if normalization_range is not None:
        if normalize_tiles_individually:
            for i in range(img_tiles.shape[0]):
                img_tiles[i] -= np.min(img_tiles[i])
                max_value = np.max(img_tiles[i])
                if max_value > 0:
                    img_tiles[i] /= max_value
                img_tiles[i] = (
                    normalization_range[0]
                    + (normalization_range[1] - normalization_range[0]) * img_tiles[i]
                )
        else:
            img_tiles -= np.min(img)
            max_value = np.max(img)
            if max_value > 0:
                img_tiles /= max_value
            img_tiles = (
                normalization_range[0]
                + (normalization_range[1] - normalization_range[0]) * img_tiles
            )

    return img_tiles


def stitch_image(
    img: np.ndarray,
    image_size_w: int,
    image_size_h: int,
    min_overlap: int = 2,
    manage_overlap_mode: int = 2,
    return_8_bit_image: bool = False,
) -> np.ndarray:
    """Reassemble tiled predictions back into one image."""
    input_size_w = img.shape[2]
    input_size_h = img.shape[1]

    no_of_x_tiles = math.ceil(image_size_w / input_size_w)
    no_of_y_tiles = math.ceil(image_size_h / input_size_h)

    if (no_of_x_tiles > 1) and (
        (input_size_w - (image_size_w % input_size_w)) % input_size_w <= min_overlap
    ):
        no_of_x_tiles += 1
    if (no_of_y_tiles > 1) and (
        (input_size_h - (image_size_h % input_size_h)) % input_size_h <= min_overlap
    ):
        no_of_y_tiles += 1

    img_stitched = np.zeros((image_size_h, image_size_w, img.shape[-1]), dtype="float32")
    overlaps = np.zeros_like(img_stitched, dtype="uint8")

    k = 0
    overlap_size_x = 0
    overlap_size_y = 0
    if no_of_x_tiles > 1:
        overlap_size_x = (input_size_w * no_of_x_tiles - image_size_w) // (
            2 * (no_of_x_tiles - 1)
        )
    if no_of_y_tiles > 1:
        overlap_size_y = (input_size_h * no_of_y_tiles - image_size_h) // (
            2 * (no_of_y_tiles - 1)
        )

    for i in range(no_of_x_tiles):
        if no_of_x_tiles > 1:
            offset_x = math.ceil(
                i
                * (
                    input_size_w
                    - ((input_size_w * no_of_x_tiles - image_size_w) / (no_of_x_tiles - 1))
                )
            )
        else:
            offset_x = 0

        for j in range(no_of_y_tiles):
            if no_of_y_tiles > 1:
                offset_y = math.ceil(
                    j
                    * (
                        input_size_h
                        - ((input_size_h * no_of_y_tiles - image_size_h) / (no_of_y_tiles - 1))
                    )
                )
            else:
                offset_y = 0

            if manage_overlap_mode == 0:
                current = img_stitched[
                    offset_y : min(offset_y + input_size_h, image_size_h),
                    offset_x : min(offset_x + input_size_w, image_size_w),
                    :,
                ]
                img_stitched[
                    offset_y : min(offset_y + input_size_h, image_size_h),
                    offset_x : min(offset_x + input_size_w, image_size_w),
                    :,
                ] = np.maximum(img[k, :, :, :], current)
            elif manage_overlap_mode == 1:
                img_stitched[
                    offset_y : min(offset_y + input_size_h, image_size_h),
                    offset_x : min(offset_x + input_size_w, image_size_w),
                    :,
                ] += img[k, :, :, :]
                overlaps[
                    offset_y : min(offset_y + input_size_h, image_size_h),
                    offset_x : min(offset_x + input_size_w, image_size_w),
                    :,
                ] += np.ones((input_size_h, input_size_w, img.shape[-1]), dtype="uint8")
            elif manage_overlap_mode == 2:
                if i == 0:
                    crop_left = 0
                    crop_right = overlap_size_x
                elif i == no_of_x_tiles - 1:
                    crop_left = overlap_size_x
                    crop_right = 0
                else:
                    crop_left = overlap_size_x
                    crop_right = overlap_size_x

                if j == 0:
                    crop_top = 0
                    crop_bottom = overlap_size_y
                elif j == no_of_y_tiles - 1:
                    crop_top = overlap_size_y
                    crop_bottom = 0
                else:
                    crop_top = overlap_size_y
                    crop_bottom = overlap_size_y

                img_stitched[
                    offset_y + crop_top : min(offset_y + input_size_h - crop_bottom, image_size_h),
                    offset_x + crop_left : min(offset_x + input_size_w - crop_right, image_size_w),
                    :,
                ] = img[k, crop_top : input_size_h - crop_bottom, crop_left : input_size_w - crop_right, :]

            k += 1

    if manage_overlap_mode == 1:
        overlaps = np.maximum(overlaps, 1)
        img_stitched = np.asarray(img_stitched / overlaps, dtype="float32")
    else:
        img_stitched = np.asarray(img_stitched, dtype="float32")

    if return_8_bit_image:
        img_stitched = np.asarray(img_stitched * 255, dtype="uint8")

    return img_stitched


def eight_to_four_connected(img: np.ndarray) -> np.ndarray:
    """Remove diagonal-only connections for cleaner binary masks."""
    if np.count_nonzero(img) > 2 or np.count_nonzero(img) < img.size - 2:
        for x in range(0, img.shape[0] - 1):
            for y in range(0, img.shape[1] - 1):
                if (
                    img[x, y] == 0
                    and img[x + 1, y + 1] == 0
                    and img[x + 1, y] != 0
                    and img[x, y + 1] != 0
                ):
                    img[x + 1, y] = 0
                elif (
                    img[x + 1, y] == 0
                    and img[x, y + 1] == 0
                    and img[x, y] != 0
                    and img[x + 1, y + 1] != 0
                ):
                    img[x, y] = 0
    return img


def segment(
    image,
    threshold: float,
    watershed_lines: bool,
    min_distance: int = 9,
    use_four_connectivity: bool = True,
) -> np.ndarray:
    """Segment a prediction map into a binary output mask."""
    labels = Measure.segment(
        image=image,
        threshold=threshold,
        apply_watershed=watershed_lines,
        min_distance=min_distance,
        dark_background=True,
    )
    if use_four_connectivity:
        labels = eight_to_four_connected(labels)
    return labels


def dump_run_config(
    unet,
    task: str,
    root_dir: str,
    sem_tiles_dir: str,
    contrast_range,
    inference_defaults: dict,
) -> str:
    """Write a compact run config next to the model checkpoints."""
    run_dir = os.path.join(unet.model_dir, unet.prefix)
    ensure_dirs(run_dir)
    config = {
        "task": task,
        "run_prefix": unet.prefix,
        "paths": {
            "root_dir": root_dir,
            "sem_tiles_dir": sem_tiles_dir,
            "mask_dir": getattr(unet, "mask_dir", None),
            "model_root": unet.model_dir,
            "preview_root": unet.preview_root,
        },
        "training": {
            "architecture": getattr(unet, "architecture", None),
            "epochs": unet.epochs,
            "batch_size": unet.batch_size,
            "learning_rate": unet.learning_rate,
            "initial_filters": unet.filters,
            "lr_decay_mode": unet.lr_decay,
            "use_dataloader": getattr(unet, "use_dataloader", True),
            "image_shape": list(getattr(unet, "image_shape", (None, None))),
            "early_stop_patience": getattr(unet, "early_stop_patience", 0),
            "early_stop_patience_dice": getattr(unet, "early_stop_patience_dice", 0),
            "samples_per_epoch": getattr(unet, "samples_per_epoch", None),
            "augmentation_factor": getattr(unet, "augmentation_factor", None),
        },
        "data_preprocessing": {
            "contrast_range": contrast_range,
        },
        "preview": {
            "preview_every_n_epochs": unet.preview_every_n_epochs,
            "num_preview_images": unet.num_preview_images,
        },
        "snapshots": {
            "save_model_every_n_epochs": getattr(unet, "save_model_every_n_epochs", 0),
        },
        "inference_defaults": inference_defaults,
    }

    config_path = os.path.join(run_dir, "config.yaml")
    try:
        import yaml  # type: ignore

        with open(config_path, "w", encoding="utf-8") as handle:
            yaml.safe_dump(config, handle, sort_keys=False)
    except Exception:
        def _write_dict(data: dict, indent: int, handle) -> None:
            for key, value in data.items():
                if isinstance(value, dict):
                    handle.write(" " * indent + f"{key}:\n")
                    _write_dict(value, indent + 2, handle)
                else:
                    handle.write(" " * indent + f"{key}: {value}\n")

        with open(config_path, "w", encoding="utf-8") as handle:
            _write_dict(config, 0, handle)

    return config_path


def read_initial_filters_from_config(run_dir: str) -> Optional[int]:
    """Read ``training.initial_filters`` from a run config if it exists."""
    config_path = os.path.join(run_dir, "config.yaml")
    if not os.path.isfile(config_path):
        return None

    try:
        import yaml  # type: ignore

        with open(config_path, "r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle) or {}
        value = config.get("training", {}).get("initial_filters")
        return int(value) if value is not None else None
    except Exception:
        try:
            with open(config_path, "r", encoding="utf-8") as handle:
                for line in handle:
                    if "initial_filters" not in line:
                        continue
                    key, value = line.strip().split(":", 1)
                    if key.strip() == "initial_filters":
                        return int(value.strip())
        except Exception:
            return None
    return None


def _normalise_to_uint8(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    arr_min = float(arr.min())
    arr_max = float(arr.max())
    if arr_max > arr_min:
        arr = (arr - arr_min) / (arr_max - arr_min)
    else:
        arr = np.zeros_like(arr, dtype=np.float32)
    return (arr * 255.0).clip(0, 255).astype(np.uint8)


def create_raw_prediction_overlays(input_dir: str, pred_dir: str, overlay_dir: str) -> None:
    """Overlay raw prediction heatmaps onto the original SEM images."""
    ensure_dirs(overlay_dir)
    valid_exts = (".tif", ".tiff", ".png", ".jpg", ".jpeg")

    for file_name in os.listdir(pred_dir):
        if not file_name.lower().endswith("_raw.tif"):
            continue

        pred_path = os.path.join(pred_dir, file_name)
        base_name = file_name[:-8]

        original_path = None
        for ext in valid_exts:
            candidate = os.path.join(input_dir, base_name + ext)
            if os.path.isfile(candidate):
                original_path = candidate
                break
        if original_path is None:
            continue

        original = Image.open(original_path).convert("RGB")
        prediction = np.asarray(Image.open(pred_path), dtype=np.float32)

        pred_min = float(prediction.min())
        pred_max = float(prediction.max())
        if pred_max <= pred_min:
            continue

        prediction = (prediction - pred_min) / (pred_max - pred_min)
        alpha = Image.fromarray((prediction * 255.0).astype(np.uint8), mode="L")

        width, height = original.size
        original_rgba = original.convert("RGBA")
        red_layer = Image.new("RGBA", (width, height), (255, 0, 0, 0))
        red_layer.putalpha(alpha)
        overlay = Image.alpha_composite(original_rgba, red_layer).convert("RGB")
        overlay.save(os.path.join(overlay_dir, base_name + "_overlay_raw.png"))


def create_binary_overlays(
    input_dir: str,
    pred_dir: str,
    overlay_dir: str,
    threshold: int = 192,
) -> None:
    """Overlay thresholded binary predictions onto the original images."""
    ensure_dirs(overlay_dir)
    valid_pred_exts = (".tif", ".tiff", ".png")
    valid_orig_exts = valid_pred_exts + (".jpg", ".jpeg")

    for file_name in os.listdir(pred_dir):
        lower_name = file_name.lower()
        if lower_name.endswith("_raw.tif") or not lower_name.endswith(valid_pred_exts):
            continue

        pred_path = os.path.join(pred_dir, file_name)
        base_name, _ = os.path.splitext(file_name)

        original_path = None
        for ext in valid_orig_exts:
            candidate = os.path.join(input_dir, base_name + ext)
            if os.path.isfile(candidate):
                original_path = candidate
                break
        if original_path is None:
            continue

        original = Image.open(original_path).convert("RGB")
        prediction = np.array(Image.open(pred_path).convert("L"))
        mask = prediction >= int(threshold)

        original_np = np.array(original)
        overlay = original_np.copy()
        overlay[mask] = [255, 0, 0]
        blended = (0.5 * overlay + 0.5 * original_np).astype(np.uint8)
        Image.fromarray(blended).save(os.path.join(overlay_dir, base_name + "_overlay_binary.png"))


def write_inference_readme(
    output_dir_abs: str,
    title: str,
    model_path_abs: Optional[str],
    model_dir_abs: str,
    initial_filters: Optional[int],
    inference_params: dict,
    status: str = "COMPLETED",
    early: bool = False,
) -> str:
    """Write a human-readable README for an inference run."""
    timestamp_key = "timestamp_start" if early else "timestamp"
    lines = [
        title,
        "=" * len(title),
        f"{timestamp_key}: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}",
        "",
        "Model",
        "-----",
    ]

    if model_path_abs is None:
        lines += [
            "model_used: AUTO-SELECT",
            f"model_dir: {model_dir_abs}",
            "model_path: UNKNOWN (auto-selected internally)",
        ]
    else:
        lines += [
            f"model_path: {model_path_abs}",
            f"model_filename: {os.path.basename(model_path_abs)}",
        ]

    lines += [
        "",
        "Architecture-relevant settings",
        "------------------------------",
        f"initial_filters: {initial_filters}",
        "",
        "Inference parameters",
        "--------------------",
    ]
    for key, value in inference_params.items():
        lines.append(f"{key}: {value}")

    lines += [
        "",
        "Status",
        "------",
        f"status: {status}",
        "",
    ]

    readme_path = os.path.join(output_dir_abs, "README.txt")
    with open(readme_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    return readme_path
