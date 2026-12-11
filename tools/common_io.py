#!/usr/bin/env python3
"""Small shared helpers for CNT_SEM tool scripts."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def repo_path(*parts: str) -> str:
    """Join `parts` onto the repository root and return the path as a string."""
    return str(REPO_ROOT.joinpath(*parts))


def iter_image_files(folder: str | Path, exts: Iterable[str] = IMAGE_EXTS) -> list[str]:
    """Sorted paths of the files directly inside `folder` whose suffix is in `exts` (case-insensitive); empty list if the folder is missing."""
    root = Path(folder)
    allowed = {e.lower() for e in exts}
    if not root.is_dir():
        return []
    return sorted(str(p) for p in root.iterdir() if p.is_file() and p.suffix.lower() in allowed)


def imread_any(path: str | Path, flags: int = -1):
    """Read an image with `cv2.imdecode`, so non-ASCII Windows paths work. `flags` are the cv2.IMREAD_* flags; returns None on failure."""
    import cv2

    path = Path(path)
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, flags)
    except Exception:
        return None


def imwrite_any(path: str | Path, img: np.ndarray) -> bool:
    """Write `img` with `cv2.imencode` (extension of `path`, default .png) and create parent folders. Returns True on success."""
    import cv2

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix if path.suffix else ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def to_gray_u8(img: np.ndarray | None) -> np.ndarray | None:
    """Convert an image to 2-D uint8 gray, or return None for None/unsupported shapes.

    BGR(A) is converted to gray; uint16 and float data are stretched between the
    0.5 and 99.5 percentiles; other integer types are scaled by their dtype maximum.
    """
    import cv2

    if img is None:
        return None

    if img.ndim == 3:
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if img.ndim != 2:
        return None

    if img.dtype == np.uint8:
        return img

    if img.dtype == np.uint16:
        lo, hi = np.percentile(img, [0.5, 99.5])
        if hi <= lo:
            lo, hi = float(img.min()), float(img.max())
        return np.clip((img - lo) * (255.0 / max(hi - lo, 1.0)), 0, 255).astype(np.uint8)

    if np.issubdtype(img.dtype, np.integer):
        info = np.iinfo(img.dtype)
        return (img.astype(np.float32) / max(info.max, 1) * 255).clip(0, 255).astype(np.uint8)

    arr = img.astype(np.float32)
    lo, hi = np.percentile(arr, [0.5, 99.5])
    if hi <= lo:
        lo, hi = float(arr.min()), float(arr.max())
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.uint8)
    return np.clip((arr - lo) * (255.0 / max(hi - lo, 1.0)), 0, 255).astype(np.uint8)
