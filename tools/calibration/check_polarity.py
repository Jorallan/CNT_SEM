#!/usr/bin/env python3
"""
check_polarity.py

Automated gate for the CycleGAN mask->SEM polarity failure.

The generator can settle into an inverted mode -- bundles rendered dark, pore
interiors bright. It is cycle-consistent and fools the discriminator just as
well as the correct polarity, so no loss value flags it. Nothing in the
objective pins the sign: cycle consistency is polarity-agnostic, Sobel
magnitude is polarity-invariant, and lambda_identity is only 0.1.

This reads a GANMonitor preview grid, finds the (mask, generated SEM) cell
pairs by detecting which cells are near-binary, and reports the contrast

    C = mean(SEM inside mask) - mean(SEM outside mask)      [in grey levels]

C > 0  => bundles brighter than background  => CORRECT
C < 0  => inverted

Usage:
    python tools/calibration/check_polarity.py CycleGAN/images/<run>/epoch_0010.png
    python tools/calibration/check_polarity.py --latest CycleGAN/images/<run>
    python tools/calibration/check_polarity.py --all-runs          # every run, newest preview

Author: Oday Allan
"""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
IMAGES_ROOT = REPO_ROOT / "CycleGAN" / "images"


def _cells(img: np.ndarray, n_cols: int = 4) -> Tuple[np.ndarray, int]:
    """Split a preview grid into equal cells. Returns (cells[r][c], cell_size)."""
    H, W = img.shape[:2]
    s = W // n_cols
    n_rows = H // s
    grid = np.empty((n_rows, n_cols), dtype=object)
    for r in range(n_rows):
        for c in range(n_cols):
            grid[r, c] = img[r * s:(r + 1) * s, c * s:(c + 1) * s]
    return grid, s


def _is_binary(cell: np.ndarray, tol: float = 0.90) -> bool:
    """A mask cell has almost all its mass at the extremes."""
    x = cell.astype(np.float32)
    return float(((x < 30) | (x > 225)).mean()) >= tol


def polarity_of_preview(path: str | Path, n_cols: int = 4) -> Optional[dict]:
    """Measure mask-to-SEM contrast in a GANMonitor preview grid.

    Finds (mask, generated SEM) cell pairs and returns a dict with n_pairs, mean_in, mean_out,
    contrast (grey levels), correct (contrast > 0) and agreement; None if no pair is found.
    """
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    grid, _ = _cells(img, n_cols)
    pairs: List[Tuple[float, float, float]] = []
    for r in range(grid.shape[0]):
        for c in range(grid.shape[1] - 1):
            m, s = grid[r, c], grid[r, c + 1]
            if not _is_binary(m) or _is_binary(s):
                continue
            fg = m > 127
            if fg.mean() < 0.05 or fg.mean() > 0.95:
                continue
            mu_in = float(s[fg].mean())
            mu_out = float(s[~fg].mean())
            pairs.append((mu_in, mu_out, mu_in - mu_out))

    if not pairs:
        return None
    contrasts = np.array([p[2] for p in pairs])
    return dict(
        path=str(path),
        n_pairs=len(pairs),
        mean_in=float(np.mean([p[0] for p in pairs])),
        mean_out=float(np.mean([p[1] for p in pairs])),
        contrast=float(contrasts.mean()),
        correct=bool(contrasts.mean() > 0),
        agreement=float((contrasts > 0).mean()),
    )


def latest_preview(run_dir: str | Path) -> Optional[str]:
    """Path of the newest `epoch_*.png` in `run_dir`, or None."""
    hits = sorted(glob.glob(os.path.join(str(run_dir), "epoch_*.png")))
    return hits[-1] if hits else None


def main() -> None:
    """Check the polarity of one preview, the latest preview of a run, or of all runs; the exit status is 1 if any is inverted."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("preview", nargs="?", help="Preview PNG, or a run dir with --latest")
    ap.add_argument("--latest", action="store_true", help="Treat the argument as a run dir")
    ap.add_argument("--all-runs", action="store_true", help="Newest preview of every run")
    ap.add_argument("--cols", type=int, default=4, help="Columns in the preview grid")
    args = ap.parse_args()

    targets: List[str] = []
    if args.all_runs:
        for d in sorted(glob.glob(str(IMAGES_ROOT / "*"))):
            p = latest_preview(d)
            if p:
                targets.append(p)
    elif args.latest:
        p = latest_preview(args.preview)
        if p:
            targets.append(p)
    elif args.preview:
        targets.append(args.preview)
    else:
        ap.error("give a preview PNG, a run dir with --latest, or --all-runs")

    print(f"{'run':<26}{'epoch':>10}{'mean_in':>9}{'mean_out':>10}{'contrast':>10}{'agree':>7}  verdict")
    worst = 0
    for t in targets:
        res = polarity_of_preview(t, args.cols)
        run = Path(t).parent.name
        if res is None:
            print(f"{run:<26}{Path(t).stem:>10}{'-':>9}{'-':>10}{'-':>10}{'-':>7}  no mask/SEM pair found")
            continue
        verdict = "OK  bundles bright" if res["correct"] else "INVERTED  <-- reject"
        worst = max(worst, 0 if res["correct"] else 1)
        print(f"{run:<26}{Path(t).stem.replace('epoch_',''):>10}{res['mean_in']:>9.1f}"
              f"{res['mean_out']:>10.1f}{res['contrast']:>+10.1f}{res['agreement']:>7.2f}  {verdict}")
    raise SystemExit(worst)


if __name__ == "__main__":
    main()
