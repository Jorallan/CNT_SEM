#!/usr/bin/env python3
"""Preview helpers for CNT_SEM datasets and generated metadata."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

from common_io import imread_any, iter_image_files, repo_path, to_gray_u8


DEFAULT_NPZ_PATH = repo_path("Datasets", "raw", "masks", "npz_full", "cnt_net_0001.npz")
DEFAULT_STATS_DIR = repo_path("Datasets", "raw", "masks", "unet_orientation_3", "merge_full")
DEFAULT_STATS_BASE = "cnt_orient_0000_merge"
DEFAULT_AUG_IMAGE_DIR = repo_path("Datasets", "processed", "cyclegan", "sem_cyclegan_merge", "processed")
DEFAULT_AUG_MASK_DIR = repo_path("Datasets", "raw", "masks", "unet_orientation", "merge_lines")
DEFAULT_AUG_OUTPUT_DIR = repo_path("preview_augmented_pairs")


def _imshow(ax, img, title, cmap="gray"):
    ax.imshow(img, cmap=cmap, interpolation="bicubic")
    ax.set_title(title)
    ax.axis("off")


def _colorize_instances(iid: np.ndarray) -> np.ndarray:
    iid = iid.astype(np.int32)
    if iid.size == 0:
        return np.zeros((*iid.shape, 3), np.uint8)
    rng = np.random.RandomState(0)
    lut = rng.randint(0, 255, (int(iid.max()) + 1, 3), dtype=np.uint8)
    lut[0] = 0
    return lut[iid]


def _load_npz_fields(z):
    keys = set(z.files)
    out = {}

    if "fg" in keys:
        out["fg"] = z["fg"]
    elif "fg_prob" in keys:
        out["fg"] = z["fg_prob"]

    if "boundary" in keys:
        out["boundary"] = z["boundary"]
    elif "boundary_prob" in keys:
        out["boundary"] = z["boundary_prob"]

    if "centerline" in keys:
        out["centerline"] = z["centerline"]
        out["center"] = z["centerline"]
    elif "center" in keys:
        out["center"] = z["center"]

    if "thickness" in keys:
        out["thickness"] = z["thickness"]
    if "orient" in keys:
        out["orient"] = z["orient"]

    if "instance_id" in keys:
        out["instance_id"] = z["instance_id"]
    elif "instance_id_pred" in keys:
        out["instance_id"] = z["instance_id_pred"]

    return out


def preview_npz(args) -> int:
    """Show the fields of a rich-label NPZ (fg, boundary, centreline, thickness, orientation, coloured instance ids) as a matplotlib grid. Returns 0."""
    import matplotlib.pyplot as plt

    path = Path(args.npz_path)
    z = np.load(path)
    fields = _load_npz_fields(z)

    print(f"\n=== NPZ FILE: {path} ===")
    print("All keys in file:", list(z.files))
    print("Recognized fields:", list(fields.keys()))
    print("====================================\n")

    panels = []
    if "fg" in fields:
        panels.append(("fg", fields["fg"], "gray"))
    if "boundary" in fields:
        panels.append(("boundary", fields["boundary"], "gray"))
    if "center" in fields:
        panels.append(("center", fields["center"], "gray"))
    if "centerline" in fields and "center" not in fields:
        panels.append(("centerline", fields["centerline"], "gray"))
    if "thickness" in fields:
        panels.append(("thickness", fields["thickness"], "gray"))

    if "orient" in fields and fields["orient"].ndim == 3 and fields["orient"].shape[-1] == 2:
        vxvy = fields["orient"].astype(np.float32)
        ang = np.degrees(np.arctan2(vxvy[..., 1], vxvy[..., 0]))
        panels.append(("orientation (deg)", ang, "hsv"))

    if "instance_id" in fields:
        panels.append(("instance_id (colored)", _colorize_instances(fields["instance_id"]), None))

    if not panels:
        print("No recognizable fields in the npz. Keys found:", list(z.files))
        return 1

    cols = 3
    rows = (len(panels) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes = np.atleast_2d(axes)

    for i, (title, img, cmap) in enumerate(panels):
        r, c = divmod(i, cols)
        ax = axes[r, c]
        if img.ndim == 2:
            _imshow(ax, img, title, cmap=cmap or "gray")
        else:
            ax.imshow(img)
            ax.set_title(title)
            ax.axis("off")

    for j in range(len(panels), rows * cols):
        r, c = divmod(j, cols)
        axes[r, c].axis("off")

    fig.suptitle(str(path), fontsize=9)
    plt.tight_layout()
    plt.show()
    return 0


def _plot_hist(ax, hist_dict, title, xlabel, drop_zero=False, eps=1e-12):
    edges = np.asarray(hist_dict.get("bin_edges", []), dtype=float)
    counts = np.asarray(hist_dict.get("hist", []), dtype=float)

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")

    if edges.size < 2 or counts.size == 0:
        ax.text(0.5, 0.5, "empty", ha="center", va="center", transform=ax.transAxes)
        return

    centers = 0.5 * (edges[:-1] + edges[1:])
    widths = np.diff(edges)

    if drop_zero:
        keep = centers > eps
        centers = centers[keep]
        widths = widths[keep]
        counts = counts[keep]

    ax.bar(centers, counts, width=widths, align="center")


def _stats_json_path(args) -> Path:
    if args.json_path:
        return Path(args.json_path)
    base = args.base if args.base.lower().endswith(".json") else args.base + ".json"
    return Path(args.dir) / base


def preview_stats_json(args) -> int:
    """Print the scalars of a generated orientation-statistics JSON and plot its arc-length, angle, tortuosity and contact-angle histograms. Returns 0."""
    import matplotlib.pyplot as plt

    path = _stats_json_path(args)
    if not path.is_file():
        raise FileNotFoundError(f"JSON not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    full = data["full"] if isinstance(data, dict) and "full" in data else data

    print("\n--- SCALARS ---")
    print("json_path:", path)
    print("id:", full.get("id"))
    print("image_size_hw:", full.get("image_size_hw"))
    print("total_filaments:", full.get("total_filaments"))
    print("total_pixels:", full.get("total_pixels"))
    print("unique_contacts:", full.get("unique_contacts"))

    op = full.get("overlap_proxy", {})
    if isinstance(op, dict):
        if "overlap_fraction_of_covered" in op:
            print("overlap_fraction_of_covered:", op["overlap_fraction_of_covered"])
        if "max_coverage" in op:
            print("max_coverage:", op["max_coverage"])

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.ravel()
    _plot_hist(axes[0], full.get("arc_length_distribution", {}), "Arc length distribution", "px")
    _plot_hist(axes[1], full.get("angle_distribution", {}), "Angle distribution", "radians")
    _plot_hist(axes[2], full.get("tortuosity_distribution", {}), "Tortuosity distribution", "arc / e2e", drop_zero=True)
    _plot_hist(axes[3], full.get("contact_angle_distribution", {}), "Contact angle distribution", "radians")
    plt.tight_layout()
    plt.show()
    return 0


def _load_float_gray(path: str, threshold: float | None = None) -> np.ndarray:
    img = imread_any(path)
    gray = to_gray_u8(img)
    if gray is None:
        raise RuntimeError(f"Could not read grayscale image: {path}")
    arr = gray.astype("float32") / 255.0
    if threshold is not None:
        arr = (arr >= threshold).astype("float32")
    return arr


def _to_uint8_single(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    arr = np.asarray(arr, dtype="float32")
    vmin, vmax = float(arr.min()), float(arr.max())
    if vmax > vmin:
        arr = (arr - vmin) / (vmax - vmin)
    else:
        arr = np.zeros_like(arr, dtype="float32")
    return (arr * 255.0).clip(0, 255).astype("uint8")


def _concat_horiz(left: np.ndarray, right: np.ndarray) -> Image.Image:
    from PIL import Image

    left_u8 = _to_uint8_single(left)
    right_u8 = _to_uint8_single(right)
    h = min(left_u8.shape[0], right_u8.shape[0])
    w = min(left_u8.shape[1], right_u8.shape[1])
    left_u8 = left_u8[:h, :w]
    right_u8 = right_u8[:h, :w]

    canvas = Image.new("L", (2 * w, h))
    canvas.paste(Image.fromarray(left_u8, mode="L"), (0, 0))
    canvas.paste(Image.fromarray(right_u8, mode="L"), (w, 0))
    return canvas.convert("RGB")


def preview_augmentations(args) -> int:
    """Apply `UNet/local/data_augmentation.augment_pair` to random image/mask pairs and save before/after side-by-side PNGs to `args.output_dir`. Returns 0."""
    sys.path.insert(0, repo_path("UNet", "local"))
    import data_augmentation

    image_files = iter_image_files(args.image_dir)
    if not image_files:
        raise RuntimeError(f"No images found in image_dir={args.image_dir}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    chosen = random.sample(image_files, min(args.num_samples, len(image_files)))
    print(f"[preview augmentations] image_dir={args.image_dir}")
    print(f"[preview augmentations] mask_dir ={args.mask_dir}")
    print(f"[preview augmentations] writing {len(chosen)} samples to {output_dir}")

    written = 0
    for img_path in chosen:
        img_path = Path(img_path)
        mask_path = Path(args.mask_dir) / img_path.name
        if not mask_path.is_file():
            print(f"[preview augmentations] WARNING: no mask for {img_path}, skipping.")
            continue

        img_arr = _load_float_gray(str(img_path))
        mask_arr = _load_float_gray(str(mask_path), threshold=0.5)
        aug_img, aug_mask = data_augmentation.augment_pair(img_arr, mask_arr, is_training=True)

        stem = img_path.stem
        img_out = output_dir / f"{stem}_image_split.png"
        mask_out = output_dir / f"{stem}_mask_split.png"
        _concat_horiz(img_arr, aug_img).save(img_out)
        _concat_horiz(mask_arr, aug_mask).save(mask_out)
        print(f"[preview augmentations] saved: {img_out}")
        print(f"[preview augmentations]        {mask_out}")
        written += 1

    print(f"[preview augmentations] done, wrote {written} pairs.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the argparse parser with the sub-commands `npz`, `stats-json` and `augmentations`."""
    parser = argparse.ArgumentParser(description="Preview CNT_SEM generated data and metadata.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_npz = sub.add_parser("npz", help="Preview an NPZ rich-label file.")
    p_npz.add_argument("npz_path", nargs="?", default=DEFAULT_NPZ_PATH)
    p_npz.set_defaults(func=preview_npz)

    p_json = sub.add_parser("stats-json", help="Preview generated orientation JSON stats.")
    p_json.add_argument("json_path", nargs="?")
    p_json.add_argument("--dir", default=DEFAULT_STATS_DIR)
    p_json.add_argument("--base", default=DEFAULT_STATS_BASE)
    p_json.set_defaults(func=preview_stats_json)

    p_aug = sub.add_parser("augmentations", help="Write side-by-side augmentation previews.")
    p_aug.add_argument("--image-dir", default=DEFAULT_AUG_IMAGE_DIR)
    p_aug.add_argument("--mask-dir", default=DEFAULT_AUG_MASK_DIR)
    p_aug.add_argument("--output-dir", default=DEFAULT_AUG_OUTPUT_DIR)
    p_aug.add_argument("--num-samples", type=int, default=5)
    p_aug.set_defaults(func=preview_augmentations)

    return parser


def main() -> int:
    """Parse the command line and run the selected sub-command; returns its exit code."""
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
