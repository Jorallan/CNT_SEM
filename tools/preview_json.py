#!/usr/bin/env python
import os
import json
import numpy as np
import matplotlib.pyplot as plt


# =============================================================================
# USER INPUT (with defaults)
# =============================================================================

DEFAULT_DIR = r"C:\Repos\CNT_SEM\Datasets\raw\masks\unet_orientation_2\merge_full"
DEFAULT_BASE = "cnt_orient_0000_merge"

print("\n--- JSON PREVIEW ---")
user_dir = input(f"Dataset directory [{DEFAULT_DIR}]: ").strip()
user_base = input(f"JSON base name [{DEFAULT_BASE}]: ").strip()

DATASET_DIR = user_dir if user_dir else DEFAULT_DIR
BASE_NAME = user_base if user_base else DEFAULT_BASE

JSON_PATH = os.path.join(
    DATASET_DIR,
    BASE_NAME if BASE_NAME.lower().endswith(".json") else BASE_NAME + ".json",
)

print("\nUsing JSON:")
print(" ", JSON_PATH)


# =============================================================================
# LOAD
# =============================================================================

if not os.path.isfile(JSON_PATH):
    raise FileNotFoundError(f"JSON not found:\n{JSON_PATH}")

with open(JSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

# supports {"full":..., "branches":[...]} OR single dict
full = data["full"] if isinstance(data, dict) and "full" in data else data


# =============================================================================
# PLOTTING HELPERS
# =============================================================================

def plot_hist(ax, hist_dict, title, xlabel, drop_zero=False, eps=1e-12):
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


# =============================================================================
# PRINT SCALARS
# =============================================================================

print("\n--- SCALARS ---")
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


# =============================================================================
# SUBPLOTS (all at once)
# =============================================================================

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
axes = axes.ravel()

plot_hist(
    axes[0],
    full.get("arc_length_distribution", {}),
    "Arc length distribution",
    xlabel="px",
)

plot_hist(
    axes[1],
    full.get("angle_distribution", {}),
    "Angle distribution",
    xlabel="radians",
)

plot_hist(
    axes[2],
    full.get("tortuosity_distribution", {}),
    "Tortuosity distribution",
    xlabel="arc / e2e",
    drop_zero=True,   # <-- remove zero bin
)

plot_hist(
    axes[3],
    full.get("contact_angle_distribution", {}),
    "Contact angle distribution",
    xlabel="radians",
)

plt.tight_layout()
plt.show()
