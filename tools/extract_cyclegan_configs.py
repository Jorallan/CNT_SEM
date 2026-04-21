#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Extract CycleGAN-related config knobs from all runs.

Expected structure:
C:\\Repos\\CNT_SEM\\CycleGAN\\2_CycleGAN\\Models\\<RUN_ID>\\config.yaml

This script intentionally reads nested keys:
- tiling.tile_size
- cyclegan.* (NOT wgan.*)
"""

from __future__ import annotations

import os
import glob
import csv
from typing import Any, Dict, List, Optional, Tuple


MODELS_DIR = r"C:\Repos\CNT_SEM\CycleGAN\2_CycleGAN\Models"
OUT_CSV    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cyclegan_config_extract.csv")


# ----------------------------
# YAML loader (PyYAML or ruamel)
# ----------------------------
def load_yaml(path: str) -> Dict[str, Any]:
    try:
        import yaml  # type: ignore
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        pass

    try:
        from ruamel.yaml import YAML  # type: ignore
        y = YAML(typ="safe")
        with open(path, "r", encoding="utf-8") as f:
            data = y.load(f)
        return data if isinstance(data, dict) else {}
    except Exception as e:
        raise RuntimeError(
            "Could not parse YAML. Install one of:\n"
            "  pip install pyyaml\n"
            "or\n"
            "  pip install ruamel.yaml\n"
            f"Failed on: {path}\nError: {e}"
        )


# ----------------------------
# Robust getters for nested dicts
# ----------------------------
def get_dict(d: Dict[str, Any], key: str) -> Dict[str, Any]:
    v = d.get(key, {})
    return v if isinstance(v, dict) else {}


def get_any(d: Dict[str, Any], *keys: str) -> Any:
    """Return first present key in dict d (no fuzzy search; explicit only)."""
    for k in keys:
        if k in d:
            return d[k]
    return None


def norm_bool(v: Any) -> Optional[bool]:
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "yes", "y", "1", "on"):
            return True
        if s in ("false", "no", "n", "0", "off"):
            return False
    return None


def norm_int(v: Any) -> Optional[int]:
    if v is None:
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return int(v)
    if isinstance(v, str):
        try:
            return int(float(v.strip()))
        except Exception:
            return None
    return None


def norm_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v.strip())
        except Exception:
            return None
    return None


def parse_tile_size(tiling: Dict[str, Any]) -> Tuple[Optional[int], Optional[int]]:
    """
    Your YAML uses:
      tiling:
        tile_size: [512, 512]
    but we also support tile_size_w/h if present.
    """
    ts = get_any(tiling, "tile_size", "tileSize", "tile_size_px")
    if isinstance(ts, (list, tuple)) and len(ts) >= 2:
        return norm_int(ts[0]), norm_int(ts[1])

    w = get_any(tiling, "tile_size_w", "tile_w", "tile_width")
    h = get_any(tiling, "tile_size_h", "tile_h", "tile_height")
    return norm_int(w), norm_int(h)


# ----------------------------
# Extraction
# ----------------------------
def extract_run(run_id: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    cyc = get_dict(cfg, "cyclegan")   # IMPORTANT: do not read wgan.*
    til = get_dict(cfg, "tiling")

    tile_w, tile_h = parse_tile_size(til)

    # Key names based on your example YAML (with small fallbacks)
    batch_size = get_any(cyc, "batch_size", "batch")
    lr         = get_any(cyc, "learning_rate", "lr", "LR")
    filters    = get_any(cyc, "filters", "gen_filters", "generator_filters")

    lam_cyc_a  = get_any(cyc, "lambda_cycle_a", "lambda_cyc_a")
    lam_cyc_b  = get_any(cyc, "lambda_cycle_b", "lambda_cyc_b")

    lam_id_a   = get_any(cyc, "lambda_identity_a", "lambda_id_a", "lambda_identityA")
    lam_id_b   = get_any(cyc, "lambda_identity_b", "lambda_id_b", "lambda_identityB")

    use_skip   = get_any(cyc, "use_skip_connection", "use_skip", "skip_connection")

    label_sm   = get_any(cyc, "label_smoothing_factor", "label_smoothing", "smooth_factor")
    gauss_ns   = get_any(cyc, "gaussian_noise_value", "gaussian_noise", "noise_std")

    out: Dict[str, Any] = {
        "run_id": run_id,
        "tile_w": tile_w,
        "tile_h": tile_h,
        "batch_size": norm_int(batch_size),
        "lr": norm_float(lr),
        "g_filters": norm_int(filters),
        "lambda_cycle_a": norm_float(lam_cyc_a),
        "lambda_cycle_b": norm_float(lam_cyc_b),
        "lambda_id_a": norm_float(lam_id_a),
        "lambda_id_b": norm_float(lam_id_b),
        "use_skip": norm_bool(use_skip),
        "label_smoothing": norm_float(label_sm),
        "gaussian_noise": norm_float(gauss_ns),
        "config_path": "",  # filled by caller
    }
    return out


def fmt(v: Any) -> str:
    return "?" if v is None else str(v)


def main() -> int:
    pattern = os.path.join(MODELS_DIR, "*", "config.yaml")
    cfg_paths = sorted(glob.glob(pattern))

    if not cfg_paths:
        print(f"[ERROR] No configs found:\n  {pattern}")
        return 2

    rows: List[Dict[str, Any]] = []

    for cfg_path in cfg_paths:
        run_id = os.path.basename(os.path.dirname(cfg_path))
        try:
            cfg = load_yaml(cfg_path)
        except Exception as e:
            print(f"[WARN] Failed to load {cfg_path}: {e}")
            continue

        row = extract_run(run_id, cfg)
        row["config_path"] = cfg_path
        rows.append(row)

    # Console output (paste-friendly)
    print("\n=== CycleGAN config extract (paste into chat) ===\n")
    for r in rows:
        print(f"{r['run_id']}:")
        print(f"  tile_w: {fmt(r['tile_w'])}")
        print(f"  tile_h: {fmt(r['tile_h'])}")
        print(f"  batch_size: {fmt(r['batch_size'])}")
        print(f"  lr: {fmt(r['lr'])}")
        print(f"  g_filters: {fmt(r['g_filters'])}")
        print(f"  lambda_cycle_a: {fmt(r['lambda_cycle_a'])}")
        print(f"  lambda_cycle_b: {fmt(r['lambda_cycle_b'])}")
        print(f"  lambda_id_a: {fmt(r['lambda_id_a'])}")
        print(f"  lambda_id_b: {fmt(r['lambda_id_b'])}")
        print(f"  use_skip: {fmt(r['use_skip'])}")
        print(f"  label_smoothing: {fmt(r['label_smoothing'])}")
        print(f"  gaussian_noise: {fmt(r['gaussian_noise'])}")
        print("")

    # CSV output
    fieldnames = [
        "run_id", "tile_w", "tile_h", "batch_size", "lr", "g_filters",
        "lambda_cycle_a", "lambda_cycle_b", "lambda_id_a", "lambda_id_b",
        "use_skip", "label_smoothing", "gaussian_noise", "config_path",
    ]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, None) for k in fieldnames})

    print(f"[OK] Wrote CSV: {OUT_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
