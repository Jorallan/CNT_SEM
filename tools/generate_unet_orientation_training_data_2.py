#!/usr/bin/env python
"""
generate_unet_orientation_training_data_2.py

What changed vs generate_unet_orientation_training_data.py:
  - For every generated branch and for the full image, write a sidecar JSON with:
      total_filaments, arc_length_distribution, angle_distribution,
      mean_width_distribution, total_pixels, tortuosity_distribution,
      contact_angle_distribution, overlap_proxy, unique_contacts

  Notes on definitions (because you’ll later compare to “ground truth”):
    - “filament” here = one accepted synthetic bundle polyline.
    - arc length / tortuosity computed from the polyline axis points (not the raster mask).
    - width uses the drawn thickness used for that filament.
    - overlap proxy uses coverage_counts>1 pixel statistics.
    - unique contacts = connected components in (coverage_counts>1) mask.
    - contact angles are estimated from per-branch tangent-angle maps at overlap pixels.

Surgical fix for “staircase” tilted lines:
  - Your axis points were being quantized to int at every step (pts.append((int(x), int(y)))),
    which forces a Manhattan-like polyline even before drawing.
  - Fix: keep axis points in float (subpixel) throughout path generation, and draw polylines
    using OpenCV fixed-point coordinates via the `shift` argument (subpixel rasterization).
  - This reduces staircasing without changing your placement logic.

Small refactor to reduce repetition:
  - Factor bundle placement into a helper `_try_place_bundle(...)` used by both phases.
"""

import os
import json
import numpy as np
import cv2


# =============================================================================
# PATHS (relative to CNT_SEM)
# =============================================================================

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORIENT_ROOT = os.path.join(ROOT_DIR, "Datasets", "raw", "masks", "unet_orientation_2")

MERGE_FULL_DIR        = os.path.join(ORIENT_ROOT, "merge_full")
MERGE_FULL_COLOR_DIR  = os.path.join(ORIENT_ROOT, "merge_full_color")
MERGE_LINES_DIR       = os.path.join(ORIENT_ROOT, "merge_lines")

BRANCH_DIRS = [os.path.join(ORIENT_ROOT, f"branch_{k}") for k in range(1, 7)]

# --- NEW: stats output --------------------------------------------------------
STATS_DIR = os.path.join(ORIENT_ROOT, "stats")


def ensure_dirs():
    os.makedirs(ORIENT_ROOT, exist_ok=True)
    os.makedirs(MERGE_FULL_DIR, exist_ok=True)
    os.makedirs(MERGE_FULL_COLOR_DIR, exist_ok=True)
    os.makedirs(MERGE_LINES_DIR, exist_ok=True)
    for d in BRANCH_DIRS:
        os.makedirs(d, exist_ok=True)
    os.makedirs(STATS_DIR, exist_ok=True)


# =============================================================================
# USER KNOBS
# =============================================================================

N_IMAGES = 5

IMG_SIZE = (256, 256)
SEED = 123

# --- Zoom & geometry ---------------------------------------------------------
ZOOM_RANGE = (0.5, 3.0)
SCALE_WIDTH_WITH_ZOOM = True
SCALE_LENGTH_WITH_ZOOM = False

BASE_LENGTH_RANGE = (250, 500)  # px at zoom=1
BASE_WIDTH_RANGE  = (0.5, 1.5)  # full thickness (px) at zoom=1
STEP_PX = 4.0
MARGIN_OFFSET = 6

# curvature (OU / correlated turning)
CURV_STD_RANGE = (np.deg2rad(0.3), np.deg2rad(0.9))
CURV_MAX_DEG_PER_STEP = 2.0
CURV_CORR_STEPS_RANGE = (30, 90)

# orientation bins
NUM_BRANCHES = 6
BIN_WIDTH = np.pi / NUM_BRANCHES
BIN_JITTER_FRAC = 0.2

LINES_THICKNESS = 1
BRANCH_AS_LINES = True

BRANCH_COLORS = [
    (0,   0, 255),
    (0, 255,   0),
    (255, 0,   0),
    (0, 255, 255),
    (255, 0, 255),
    (255, 255, 0),
]

SAVE_PROGRESS = True
VERBOSE_PER_IMAGE = False

# --- Uniform fill targets ----------------------------------------------------
# Target fraction of pixels that remain empty (0.01 = 99% covered).
TARGET_EMPTY_FRACTION = 0.70

# Stop if we exceed this many accepted bundles (safety cap)
MAX_ACCEPTED_BUNDLES = 6000

# Placement attempts per accepted bundle
MAX_PLACEMENT_TRIES = 120

# Tile-based inverse-coverage start sampling
USE_TILE_BASED_START = True
UNIFORMITY_GRID = (16, 16)
UNIFORMITY_ALPHA = 3.0   # stronger bias toward emptier tiles

# Stacking control (keep it, but don’t let it block uniform fill)
LIMIT_MAX_STACK = True
MAX_STACK_PER_PIXEL = 6   # raise vs your old 4 to avoid “can’t fill the last holes”

# Hole-filling pass (distance transform)
ENABLE_HOLE_FILL_PASS = True
HOLE_FILL_ITERS = 400            # max extra placements targeting biggest holes
HOLE_FILL_MIN_RADIUS_PX = 10     # ignore tiny holes (speckles / AA artefacts)

# If True: coverage is based on "full width bundle pixels" (recommended)
# If False: based on skeleton pixels (can leave apparent holes)
COVERAGE_FROM_FULL_WIDTH = True

# --- NEW: subpixel rasterization control -------------------------------------
# OpenCV fixed-point polyline drawing: coordinates are interpreted as (x / 2^SHIFT_BITS).
# SHIFT_BITS=4 gives 1/16px precision; 8 gives 1/256px but can be overkill.
SHIFT_BITS = 4


# =============================================================================
# METRICS HELPERS (NEW)
# =============================================================================

def _to_py(x):
    if isinstance(x, (np.floating, np.float32, np.float64)):
        return float(x)
    if isinstance(x, (np.integer, np.int32, np.int64, np.uint16, np.uint32)):
        return int(x)
    if isinstance(x, (np.ndarray,)):
        return x.tolist()
    return x


def _histogram(data, bins=50, data_range=None):
    data = np.asarray(data, dtype=np.float32)
    if data.size == 0:
        return {
            "count": 0,
            "bins": int(bins),
            "range": None if data_range is None else [float(data_range[0]), float(data_range[1])],
            "bin_edges": [],
            "hist": [],
            "summary": {"min": None, "max": None, "mean": None, "std": None},
        }
    hist, edges = np.histogram(data, bins=bins, range=data_range)
    return {
        "count": int(data.size),
        "bins": int(bins),
        "range": None if data_range is None else [float(data_range[0]), float(data_range[1])],
        "bin_edges": edges.astype(np.float32).tolist(),
        "hist": hist.astype(np.int32).tolist(),
        "summary": {
            "min": float(np.min(data)),
            "max": float(np.max(data)),
            "mean": float(np.mean(data)),
            "std": float(np.std(data)),
        },
    }


def _polyline_arc_length(axis_xy):
    """axis_xy: (N,2) float/int"""
    if axis_xy is None or len(axis_xy) < 2:
        return 0.0
    pts = np.asarray(axis_xy, dtype=np.float32)
    d = pts[1:] - pts[:-1]
    seg = np.sqrt((d[:, 0] ** 2) + (d[:, 1] ** 2))
    return float(seg.sum())


def _polyline_end_to_end(axis_xy):
    if axis_xy is None or len(axis_xy) < 2:
        return 0.0
    pts = np.asarray(axis_xy, dtype=np.float32)
    v = pts[-1] - pts[0]
    return float(np.sqrt(v[0] ** 2 + v[1] ** 2))


def _polyline_mean_angle(axis_xy):
    """
    Single angle per filament: atan2(dy, dx) from endpoints.
    Wrapped to [-pi/2, pi/2] for a directionless orientation.
    """
    if axis_xy is None or len(axis_xy) < 2:
        return 0.0
    pts = np.asarray(axis_xy, dtype=np.float32)
    dx = float(pts[-1, 0] - pts[0, 0])
    dy = float(pts[-1, 1] - pts[0, 1])
    ang = float(np.arctan2(dy, dx))
    # map to [-pi/2, pi/2] ignoring direction (theta ~ theta+pi)
    if ang > np.pi / 2:
        ang -= np.pi
    if ang < -np.pi / 2:
        ang += np.pi
    return float(ang)


def _tangent_angle_map_from_mask(mask_u8):
    """
    Estimate local tangent angle map from image gradients.
    Tangent is perpendicular to gradient: theta_tan = atan2(dy, dx) + pi/2.
    Returns:
      theta (float32, radians), valid (bool)
    """
    if mask_u8 is None or mask_u8.size == 0:
        return None, None

    m = (mask_u8 > 0).astype(np.uint8) * 255
    # mild blur to stabilize gradients on AA edges
    m_blur = cv2.GaussianBlur(m, (5, 5), 0)

    gx = cv2.Sobel(m_blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(m_blur, cv2.CV_32F, 0, 1, ksize=3)

    mag = cv2.magnitude(gx, gy)
    valid = mag > 1.0  # threshold to avoid noise
    ang_norm = cv2.phase(gx, gy, angleInDegrees=False)  # [0, 2pi)
    ang_tan = ang_norm + (np.pi / 2.0)
    # wrap to [-pi/2, pi/2] ignoring direction
    ang_tan = ((ang_tan + np.pi / 2) % np.pi) - np.pi / 2
    return ang_tan.astype(np.float32), valid


def _angle_diff_abs(a, b):
    """Absolute orientation difference in [0, pi/2], with directionless wrap."""
    d = np.abs(a - b)
    d = np.minimum(d, np.pi - d)
    return np.minimum(d, np.pi / 2.0)


def _connected_components_count(mask_bool):
    m = (mask_bool.astype(np.uint8) * 255)
    if m.max() == 0:
        return 0
    n, _ = cv2.connectedComponents(m, connectivity=8)
    return int(max(0, n - 1))


def _write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


# =============================================================================
# HELPERS
# =============================================================================

def _axis_float_to_fixed(axis_f, shift_bits):
    """
    Convert float axis (Nx2) to OpenCV fixed-point int32 coords for cv2.polylines(..., shift=shift_bits).
    """
    s = float(1 << int(shift_bits))
    pts = np.asarray(axis_f, dtype=np.float32)
    pts_fixed = np.round(pts * s).astype(np.int32)
    return pts_fixed


def generate_bundle_path(h, w, base_theta, target_len_px,
                         step_px, curv_std, curv_max_deg,
                         margin, corr_steps, start_xy=None):
    """
    Returns axis in FLOAT coords (Nx2, float32) to preserve subpixel geometry.
    """
    n_steps = max(20, int(target_len_px / step_px))

    if start_xy is None:
        x = np.random.uniform(margin, w - margin)
        y = np.random.uniform(margin, h - margin)
    else:
        x, y = start_xy
        x = float(np.clip(x, margin, w - margin))
        y = float(np.clip(y, margin, h - margin))

    theta = float(base_theta)
    pts = [(float(x), float(y))]
    max_rad = np.deg2rad(curv_max_deg)

    corr_steps = max(1.0, float(corr_steps))
    rho = np.exp(-1.0 / corr_steps)
    sigma = curv_std * np.sqrt(1.0 - rho ** 2)
    kappa = 0.0

    for _ in range(n_steps):
        kappa = rho * kappa + sigma * np.random.randn()
        kappa = float(np.clip(kappa, -max_rad, max_rad))
        theta += kappa

        nx = x + step_px * np.cos(theta)
        ny = y + step_px * np.sin(theta)

        if (nx < margin) or (nx > w - margin) or (ny < margin) or (ny > h - margin):
            break

        x, y = float(nx), float(ny)
        pts.append((x, y))

    if len(pts) < 2:
        pts.append((float(x), float(y)))

    return np.asarray(pts, dtype=np.float32)


def _compute_zoom_scaled_geom():
    zoom = np.random.uniform(*ZOOM_RANGE)

    if SCALE_WIDTH_WITH_ZOOM:
        width_min = BASE_WIDTH_RANGE[0] * zoom
        width_max = BASE_WIDTH_RANGE[1] * zoom
    else:
        width_min, width_max = BASE_WIDTH_RANGE

    if SCALE_LENGTH_WITH_ZOOM:
        length_min = BASE_LENGTH_RANGE[0] * zoom
        length_max = BASE_LENGTH_RANGE[1] * zoom
    else:
        length_min, length_max = BASE_LENGTH_RANGE

    return zoom, (length_min, length_max), (width_min, width_max)


def _rasterize_polyline_mask(axis_f, H, W, thickness):
    """
    Rasterize using subpixel fixed-point drawing to reduce staircasing.
    """
    tmp = np.zeros((H, W), np.uint8)
    axis_fixed = _axis_float_to_fixed(axis_f, SHIFT_BITS)
    cv2.polylines(
        tmp, [axis_fixed], isClosed=False, color=255,
        thickness=int(thickness), lineType=cv2.LINE_AA, shift=int(SHIFT_BITS)
    )
    return tmp > 0


def _tile_weights_from_coverage(coverage_counts, grid_rows, grid_cols, alpha):
    """
    Build sampling weights for tiles from mean coverage.
    Lower coverage => higher weight.
    """
    H, W = coverage_counts.shape
    grid_rows = max(1, int(grid_rows))
    grid_cols = max(1, int(grid_cols))

    cov = coverage_counts.astype(np.float32)

    # downsample by area averaging (continuous density)
    cov_small = cv2.resize(cov, (grid_cols, grid_rows), interpolation=cv2.INTER_AREA)

    # inverse coverage weight: 1/(cov+eps)
    eps = 1e-3
    inv = 1.0 / (cov_small + eps)

    # normalize for numerical stability
    inv = inv / (inv.max() + 1e-9)

    weights = inv ** float(alpha)
    total = float(weights.sum())
    if total <= 0.0:
        return None, grid_rows, grid_cols

    probs = (weights / total).ravel()
    return probs, grid_rows, grid_cols


def _sample_point_from_tile(H, W, margin, grid_rows, grid_cols, tile_index):
    row = tile_index // grid_cols
    col = tile_index % grid_cols

    x0 = col * (W / grid_cols)
    x1 = (col + 1) * (W / grid_cols)
    y0 = row * (H / grid_rows)
    y1 = (row + 1) * (H / grid_rows)

    x0 = max(x0, margin)
    x1 = min(x1, W - margin)
    y0 = max(y0, margin)
    y1 = min(y1, H - margin)

    if (x1 <= x0) or (y1 <= y0):
        x = np.random.uniform(margin, W - margin)
        y = np.random.uniform(margin, H - margin)
        return float(x), float(y)

    x = np.random.uniform(x0, x1)
    y = np.random.uniform(y0, y1)
    return float(x), float(y)


def _choose_start_point(H, W, margin, coverage_counts):
    if (not USE_TILE_BASED_START) or coverage_counts is None:
        x = np.random.uniform(margin, W - margin)
        y = np.random.uniform(margin, H - margin)
        return float(x), float(y)

    probs, gr, gc = _tile_weights_from_coverage(
        coverage_counts, UNIFORMITY_GRID[0], UNIFORMITY_GRID[1], UNIFORMITY_ALPHA
    )
    if probs is None:
        x = np.random.uniform(margin, W - margin)
        y = np.random.uniform(margin, H - margin)
        return float(x), float(y)

    idx = np.random.choice(probs.size, p=probs)
    return _sample_point_from_tile(H, W, margin, gr, gc, idx)


def _choose_start_point_from_biggest_hole(H, W, margin, covered_mask):
    """
    Pick a point deep inside empty space using distance transform.
    covered_mask: bool array where True=covered.
    """
    empty = (~covered_mask).astype(np.uint8) * 255

    # clean AA speckles a bit (optional but helps DT)
    kernel = np.ones((3, 3), np.uint8)
    empty = cv2.morphologyEx(empty, cv2.MORPH_OPEN, kernel, iterations=1)

    dist = cv2.distanceTransform(empty, distanceType=cv2.DIST_L2, maskSize=5)
    if dist.size == 0:
        x = np.random.uniform(margin, W - margin)
        y = np.random.uniform(margin, H - margin)
        return float(x), float(y), 0.0

    # suppress borders so DT peak isn't right at boundary
    dist[:margin, :] = 0
    dist[-margin:, :] = 0
    dist[:, :margin] = 0
    dist[:, -margin:] = 0

    max_val = float(dist.max())
    if max_val <= 0.0:
        x = np.random.uniform(margin, W - margin)
        y = np.random.uniform(margin, H - margin)
        return float(x), float(y), 0.0

    y, x = np.unravel_index(np.argmax(dist), dist.shape)
    return float(x), float(y), max_val


def draw_one_orientation_image(idx, H, W):
    branch_masks = [np.zeros((H, W), np.uint8) for _ in range(NUM_BRANCHES)]

    merge_full       = np.zeros((H, W), np.uint8)
    merge_full_color = np.zeros((H, W, 3), np.uint8)
    merge_lines      = np.zeros((H, W), np.uint8)

    coverage_counts = np.zeros((H, W), np.uint16)
    margin = MARGIN_OFFSET

    zoom, length_range, width_range = _compute_zoom_scaled_geom()

    # --- store per-filament records for branch stats --------------------------
    filament_records = []  # each: {"branch": int, "axis": (N,2) float32, "width": int}

    def covered_fraction():
        if COVERAGE_FROM_FULL_WIDTH:
            covered = coverage_counts > 0
        else:
            covered = merge_lines > 0
        return float(covered.mean())

    target_covered = 1.0 - float(TARGET_EMPTY_FRACTION)

    accepted = 0
    attempts_global = 0

    # local stack limit that can be relaxed without mutating module globals
    max_stack_local = int(MAX_STACK_PER_PIXEL)

    if VERBOSE_PER_IMAGE:
        print(f"[img {idx:04d}] zoom={zoom:.3f}, target_covered={target_covered:.3f}")

    def _draw_polyline(img_u8_or_u8c3, axis_f, color, thickness):
        axis_fixed = _axis_float_to_fixed(axis_f, SHIFT_BITS)
        cv2.polylines(
            img_u8_or_u8c3, [axis_fixed], False, color,
            thickness=int(thickness), lineType=cv2.LINE_AA, shift=int(SHIFT_BITS)
        )

    def _try_place_bundle(start_xy=None, prefer_new_coverage=False):
        """
        Attempt to place ONE bundle (up to MAX_PLACEMENT_TRIES tries).
        If placed, updates images, coverage_counts, filament_records, accepted (nonlocal).
        Returns True if placed.
        """
        nonlocal accepted, attempts_global, max_stack_local

        for _try in range(MAX_PLACEMENT_TRIES):
            attempts_global += 1

            bin_idx = np.random.randint(0, NUM_BRANCHES)
            base_theta_center = bin_idx * BIN_WIDTH + BIN_WIDTH / 2.0
            jitter = np.random.uniform(-BIN_JITTER_FRAC, BIN_JITTER_FRAC) * BIN_WIDTH
            base_theta = base_theta_center + jitter

            if start_xy is None:
                sx, sy = _choose_start_point(H, W, margin, coverage_counts)
            else:
                sx, sy = float(start_xy[0]), float(start_xy[1])

            target_len = np.random.uniform(*length_range)

            full_thickness = int(np.round(np.random.uniform(*width_range)))
            full_thickness = max(1, full_thickness)
            line_thickness = max(1, int(LINES_THICKNESS))

            curv_std = np.random.uniform(*CURV_STD_RANGE)
            corr_steps = np.random.uniform(*CURV_CORR_STEPS_RANGE)

            axis_f = generate_bundle_path(
                H, W,
                base_theta=base_theta,
                target_len_px=target_len,
                step_px=STEP_PX,
                curv_std=curv_std,
                curv_max_deg=CURV_MAX_DEG_PER_STEP,
                margin=margin,
                corr_steps=corr_steps,
                start_xy=(sx, sy),
            )
            if axis_f.shape[0] < 2:
                continue

            cand_mask = _rasterize_polyline_mask(axis_f, H, W, full_thickness)
            bundle_area = int(cand_mask.sum())
            if bundle_area == 0:
                continue

            if LIMIT_MAX_STACK:
                if np.any(coverage_counts[cand_mask] >= max_stack_local):
                    continue

            if prefer_new_coverage:
                new_cov = np.logical_and(cand_mask, coverage_counts == 0)
                if int(new_cov.sum()) < 0.15 * bundle_area:
                    continue

            # Accept
            accepted += 1
            coverage_counts[cand_mask] += 1

            _draw_polyline(merge_full, axis_f, 255, full_thickness)
            _draw_polyline(merge_full_color, axis_f, BRANCH_COLORS[bin_idx], full_thickness)
            _draw_polyline(merge_lines, axis_f, 255, line_thickness)

            branch_thickness = line_thickness if BRANCH_AS_LINES else full_thickness
            _draw_polyline(branch_masks[bin_idx], axis_f, 255, branch_thickness)

            filament_records.append({
                "branch": int(bin_idx),
                "axis": axis_f.copy(),          # float axis for metrics
                "width": int(full_thickness),
            })
            return True

        return False

    # -------------------------------------------------------------------------
    # Phase 1: coverage-equalized placement until target coverage reached
    # -------------------------------------------------------------------------
    while (covered_fraction() < target_covered) and (accepted < MAX_ACCEPTED_BUNDLES):
        placed = _try_place_bundle(start_xy=None, prefer_new_coverage=False)

        if not placed:
            # If we can't place anything (usually due to stack limit), relax slightly:
            if LIMIT_MAX_STACK and max_stack_local < 12:
                max_stack_local = min(12, max_stack_local + 1)
            else:
                # hard stop to avoid infinite loops
                break

    # -------------------------------------------------------------------------
    # Phase 2: explicit hole filling (targets the biggest empty pocket)
    # -------------------------------------------------------------------------
    if ENABLE_HOLE_FILL_PASS and (covered_fraction() < target_covered) and (accepted < MAX_ACCEPTED_BUNDLES):
        for _ in range(HOLE_FILL_ITERS):
            if covered_fraction() >= target_covered:
                break
            if accepted >= MAX_ACCEPTED_BUNDLES:
                break

            covered = (coverage_counts > 0) if COVERAGE_FROM_FULL_WIDTH else (merge_lines > 0)
            sx, sy, radius = _choose_start_point_from_biggest_hole(H, W, margin, covered)

            # If the largest hole is tiny, you're basically done
            if radius < HOLE_FILL_MIN_RADIUS_PX:
                break

            placed = _try_place_bundle(start_xy=(sx, sy), prefer_new_coverage=True)
            if not placed:
                # If we can't fill the biggest hole, stop rather than spinning
                break

    if VERBOSE_PER_IMAGE:
        cov = covered_fraction()
        print(f"[img {idx:04d}] accepted={accepted}, covered={cov:.3f}, empty={1.0-cov:.3f}")

    base = f"cnt_orient_{idx:04d}"

    # -------------------------------------------------------------------------
    # SAVE IMAGES
    # -------------------------------------------------------------------------
    for k, bm in enumerate(branch_masks):
        out_path = os.path.join(BRANCH_DIRS[k], f"{base}_branch_{k+1}.png")
        cv2.imwrite(out_path, bm)

    mf_path  = os.path.join(MERGE_FULL_DIR,       f"{base}_merge.png")
    mfc_path = os.path.join(MERGE_FULL_COLOR_DIR, f"{base}_merge.png")
    ml_path  = os.path.join(MERGE_LINES_DIR,      f"{base}_merge.png")

    cv2.imwrite(mf_path,  merge_full)
    cv2.imwrite(mfc_path, merge_full_color)
    cv2.imwrite(ml_path,  merge_lines)

    # -------------------------------------------------------------------------
    # COMPUTE + SAVE METRICS (branch-wise + full image)
    # -------------------------------------------------------------------------
    covered_mask = (coverage_counts > 0) if COVERAGE_FROM_FULL_WIDTH else (merge_lines > 0)
    overlap_mask = coverage_counts > 1

    total_pixels_full = int((merge_full > 0).sum())
    covered_pixels = int(covered_mask.sum())
    overlap_pixels = int(overlap_mask.sum())

    overlap_proxy = {
        "overlap_pixels": overlap_pixels,
        "covered_pixels": covered_pixels,
        "overlap_fraction_of_covered": float(overlap_pixels / (covered_pixels + 1e-9)),
        "sum_excess_coverage": int(np.maximum(coverage_counts.astype(np.int32) - 1, 0).sum()),
        "max_coverage": int(coverage_counts.max()) if coverage_counts.size > 0 else 0,
    }
    unique_contacts_full = _connected_components_count(overlap_mask)

    # Tangent maps per branch for contact angle estimation
    tan_maps = []
    tan_valids = []
    for k in range(NUM_BRANCHES):
        th, va = _tangent_angle_map_from_mask(branch_masks[k])
        tan_maps.append(th)
        tan_valids.append(va)

    contact_angles_full = []
    contact_angles_by_branch = [[] for _ in range(NUM_BRANCHES)]

    for i in range(NUM_BRANCHES):
        for j in range(i + 1, NUM_BRANCHES):
            mi = branch_masks[i] > 0
            mj = branch_masks[j] > 0
            ov = mi & mj
            if not np.any(ov):
                continue

            thi = tan_maps[i]
            thj = tan_maps[j]
            vai = tan_valids[i]
            vaj = tan_valids[j]
            if thi is None or thj is None or vai is None or vaj is None:
                continue

            valid = ov & vai & vaj
            if not np.any(valid):
                continue

            a = thi[valid]
            b = thj[valid]
            d = _angle_diff_abs(a, b)

            # light subsample if huge (avoid giant JSONs)
            if d.size > 200000:
                sel = np.random.choice(d.size, size=200000, replace=False)
                d = d[sel]

            d_list = d.astype(np.float32).tolist()
            contact_angles_full.extend(d_list)
            contact_angles_by_branch[i].extend(d_list)
            contact_angles_by_branch[j].extend(d_list)

    # Per-filament distributions per branch
    arc_by_branch = [[] for _ in range(NUM_BRANCHES)]
    ang_by_branch = [[] for _ in range(NUM_BRANCHES)]
    wid_by_branch = [[] for _ in range(NUM_BRANCHES)]
    tor_by_branch = [[] for _ in range(NUM_BRANCHES)]

    arc_all = []
    ang_all = []
    wid_all = []
    tor_all = []

    for rec in filament_records:
        b = int(rec["branch"])
        axis = rec["axis"]  # float axis
        wid = float(rec["width"])

        arc = _polyline_arc_length(axis)
        e2e = _polyline_end_to_end(axis)
        tor = float(arc / (e2e + 1e-9))
        ang = _polyline_mean_angle(axis)

        arc_by_branch[b].append(arc)
        ang_by_branch[b].append(ang)
        wid_by_branch[b].append(wid)
        tor_by_branch[b].append(tor)

        arc_all.append(arc)
        ang_all.append(ang)
        wid_all.append(wid)
        tor_all.append(tor)

    branch_pixel_counts = [int((branch_masks[k] > 0).sum()) for k in range(NUM_BRANCHES)]
    overlap_pixels_by_branch = []
    for k in range(NUM_BRANCHES):
        overlap_pixels_by_branch.append(int(((branch_masks[k] > 0) & overlap_mask).sum()))

    full_stats = {
        "id": base,
        "image_size_hw": [int(H), int(W)],
        "total_filaments": int(len(filament_records)),
        "total_pixels": total_pixels_full,
        "arc_length_distribution": _histogram(arc_all, bins=60, data_range=None),
        "angle_distribution": _histogram(ang_all, bins=36, data_range=[-np.pi / 2, np.pi / 2]),
        "mean_width_distribution": _histogram(wid_all, bins=30, data_range=None),
        "tortuosity_distribution": _histogram(tor_all, bins=50, data_range=None),
        "contact_angle_distribution": _histogram(contact_angles_full, bins=36, data_range=[0.0, np.pi / 2]),
        "overlap_proxy": overlap_proxy,
        "unique_contacts": int(unique_contacts_full),
        "coverage": {
            "covered_fraction": float(covered_mask.mean()),
            "empty_fraction": float(1.0 - covered_mask.mean()),
        },
        "rendering": {  # helpful provenance for later comparisons
            "subpixel_shift_bits": int(SHIFT_BITS),
            "step_px": float(STEP_PX),
            "line_type": "LINE_AA",
        },
    }

    branch_stats = []
    for k in range(NUM_BRANCHES):
        bs = {
            "id": base,
            "branch_index": int(k + 1),
            "total_filaments": int(len(arc_by_branch[k])),
            "total_pixels": int(branch_pixel_counts[k]),
            "arc_length_distribution": _histogram(arc_by_branch[k], bins=60, data_range=None),
            "angle_distribution": _histogram(ang_by_branch[k], bins=36, data_range=[-np.pi / 2, np.pi / 2]),
            "mean_width_distribution": _histogram(wid_by_branch[k], bins=30, data_range=None),
            "tortuosity_distribution": _histogram(tor_by_branch[k], bins=50, data_range=None),
            "contact_angle_distribution": _histogram(contact_angles_by_branch[k], bins=36, data_range=[0.0, np.pi / 2]),
            "overlap_proxy": {
                "overlap_pixels_branch_participates": int(overlap_pixels_by_branch[k]),
                "branch_pixels": int(branch_pixel_counts[k]),
                "overlap_fraction_of_branch": float(overlap_pixels_by_branch[k] / (branch_pixel_counts[k] + 1e-9)),
            },
            # number of CCs in (branch_k & overlap_mask)
            "unique_contacts": int(_connected_components_count((branch_masks[k] > 0) & overlap_mask)),
        }
        branch_stats.append(bs)

    # Write JSONs:
    stats_path = os.path.join(STATS_DIR, f"{base}_stats.json")
    combined = {"full": full_stats, "branches": branch_stats}
    _write_json(stats_path, combined)

    for k in range(NUM_BRANCHES):
        out_path = os.path.join(BRANCH_DIRS[k], f"{base}_branch_{k+1}.json")
        _write_json(out_path, branch_stats[k])

    full_sidecar = os.path.join(MERGE_FULL_DIR, f"{base}_merge.json")
    _write_json(full_sidecar, full_stats)


# =============================================================================
# MAIN
# =============================================================================

def main():
    np.random.seed(SEED)
    ensure_dirs()

    if isinstance(IMG_SIZE, int):
        H = W = int(IMG_SIZE)
    else:
        H = int(IMG_SIZE[0])
        W = int(IMG_SIZE[1])

    print(f"Generating {N_IMAGES} orientation images ({H}x{W}) with UNIFORM FILL...")
    print(f"Target empty fraction: {TARGET_EMPTY_FRACTION}  (target covered: {1.0 - TARGET_EMPTY_FRACTION:.3f})")
    print(f"Zoom range: {ZOOM_RANGE}")
    print(f"Tile-based start: {USE_TILE_BASED_START}, grid={UNIFORMITY_GRID}, alpha={UNIFORMITY_ALPHA}")
    if LIMIT_MAX_STACK:
        print(f"Local stacking limit: MAX_STACK_PER_PIXEL = {MAX_STACK_PER_PIXEL}")
    if ENABLE_HOLE_FILL_PASS:
        print(f"Hole-fill pass: iters={HOLE_FILL_ITERS}, min_radius={HOLE_FILL_MIN_RADIUS_PX}px")
    print(f"Branch mode: {'lines' if BRANCH_AS_LINES else 'full-width'}")
    print(f"Subpixel drawing: SHIFT_BITS={SHIFT_BITS} (1/{1<<SHIFT_BITS} px)")
    print("Output root:", ORIENT_ROOT)
    print("Stats dir:", STATS_DIR)

    for i in range(N_IMAGES):
        draw_one_orientation_image(i, H, W)
        if SAVE_PROGRESS and ((i + 1) % 20 == 0 or i == N_IMAGES - 1):
            print(f"  -> {i + 1}/{N_IMAGES} done")

    print("Done.")


if __name__ == "__main__":
    main()
