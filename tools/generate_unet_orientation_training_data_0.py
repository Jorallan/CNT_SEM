#!/usr/bin/env python
"""
generate_unet_orientation_training_data.py

Synthetic CNT-like bundle masks for orientation UNet (OverpassNet-style),
with uniform fill enforced.

Requested changes (ONLY):
  1) Write JSON stats files for future comparison (full + per-branch sidecars).
  2) Improve line resolution using subpixel axis + OpenCV fixed-point drawing (shift).

Refactor:
  - Factor bundle placement into _try_place_bundle used by both phases.
  - Keep logic identical: tile-based inverse-coverage starts + hole-fill DT pass + stack limiting.
"""

import os
import json
import numpy as np
import cv2


# =============================================================================
# PATHS (relative to CNT_SEM)
# =============================================================================
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORIENT_ROOT = os.path.join(ROOT_DIR, "Datasets", "raw", "masks", "unet_orientation_7")

MERGE_FULL_DIR       = os.path.join(ORIENT_ROOT, "merge_full")
MERGE_FULL_COLOR_DIR = os.path.join(ORIENT_ROOT, "merge_full_color")
MERGE_LINES_DIR      = os.path.join(ORIENT_ROOT, "merge_lines")
BRANCH_DIRS          = [os.path.join(ORIENT_ROOT, f"branch_{k}") for k in range(1, 7)]

# NEW: stats output
STATS_DIR = os.path.join(ORIENT_ROOT, "stats")


def ensure_dirs():
    for d in [ORIENT_ROOT, MERGE_FULL_DIR, MERGE_FULL_COLOR_DIR, MERGE_LINES_DIR, STATS_DIR, *BRANCH_DIRS]:
        os.makedirs(d, exist_ok=True)


# =============================================================================
# USER KNOBS
# =============================================================================
N_IMAGES = 50
IMG_SIZE = (1094, 1536)
SEED = 123

# --- Zoom & geometry ---------------------------------------------------------
ZOOM_RANGE = (0.5, 3.0)
SCALE_WIDTH_WITH_ZOOM = True
SCALE_LENGTH_WITH_ZOOM = False

BASE_LENGTH_RANGE = (1000, 2000)  # px at zoom=1
BASE_WIDTH_RANGE  = (1.0, 8.0)    # full thickness (px) at zoom=1
STEP_PX = 2.0
MARGIN_OFFSET = 6

# curvature (OU / correlated turning)
CURV_STD_RANGE = (np.deg2rad(0.02), np.deg2rad(0.25))
CURV_MAX_DEG_PER_STEP = 0.8
CURV_CORR_STEPS_RANGE = (80, 220)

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
TARGET_EMPTY_FRACTION = 0.50
MAX_ACCEPTED_BUNDLES = 4000
MAX_PLACEMENT_TRIES = 60

# Tile-based inverse-coverage start sampling
USE_TILE_BASED_START = True
UNIFORMITY_GRID = (32, 32)
UNIFORMITY_ALPHA = 3.0

# Stacking control
LIMIT_MAX_STACK = True
MAX_STACK_PER_PIXEL = 6  # local relaxation up to 12 is allowed

# Hole-filling pass (distance transform)
ENABLE_HOLE_FILL_PASS = True
HOLE_FILL_ITERS = 400
HOLE_FILL_MIN_RADIUS_PX = 10

# Coverage definition
COVERAGE_FROM_FULL_WIDTH = True

# NEW: subpixel polyline drawing
SHIFT_BITS = 4  # 1/16 px


# =============================================================================
# STATS HELPERS (NEW)
# =============================================================================
def _histogram(data, bins=50, data_range=None):
    data = np.asarray(data, dtype=np.float32)
    if data.size == 0:
        return {
            "count": 0, "bins": int(bins),
            "range": None if data_range is None else [float(data_range[0]), float(data_range[1])],
            "bin_edges": [], "hist": [],
            "summary": {"min": None, "max": None, "mean": None, "std": None},
        }
    hist, edges = np.histogram(data, bins=bins, range=data_range)
    return {
        "count": int(data.size), "bins": int(bins),
        "range": None if data_range is None else [float(data_range[0]), float(data_range[1])],
        "bin_edges": edges.astype(np.float32).tolist(),
        "hist": hist.astype(np.int32).tolist(),
        "summary": {
            "min": float(np.min(data)), "max": float(np.max(data)),
            "mean": float(np.mean(data)), "std": float(np.std(data)),
        },
    }


def _polyline_arc_length(axis_xy):
    if axis_xy is None or len(axis_xy) < 2:
        return 0.0
    pts = np.asarray(axis_xy, dtype=np.float32)
    d = pts[1:] - pts[:-1]
    seg = np.sqrt(d[:, 0] ** 2 + d[:, 1] ** 2)
    return float(seg.sum())


def _polyline_end_to_end(axis_xy):
    if axis_xy is None or len(axis_xy) < 2:
        return 0.0
    pts = np.asarray(axis_xy, dtype=np.float32)
    v = pts[-1] - pts[0]
    return float(np.sqrt(v[0] ** 2 + v[1] ** 2))


def _polyline_mean_angle(axis_xy):
    if axis_xy is None or len(axis_xy) < 2:
        return 0.0
    pts = np.asarray(axis_xy, dtype=np.float32)
    dx = float(pts[-1, 0] - pts[0, 0])
    dy = float(pts[-1, 1] - pts[0, 1])
    ang = float(np.arctan2(dy, dx))
    # directionless wrap: theta ~ theta + pi
    if ang > np.pi / 2:
        ang -= np.pi
    if ang < -np.pi / 2:
        ang += np.pi
    return float(ang)


def _angle_diff_abs(a, b):
    d = np.abs(a - b)
    d = np.minimum(d, np.pi - d)
    return np.minimum(d, np.pi / 2.0)


def _connected_components_count(mask_bool):
    m = (mask_bool.astype(np.uint8) * 255)
    if m.max() == 0:
        return 0
    n, _ = cv2.connectedComponents(m, connectivity=8)
    return int(max(0, n - 1))


def _tangent_angle_map_from_mask(mask_u8):
    if mask_u8 is None or mask_u8.size == 0:
        return None, None
    m = (mask_u8 > 0).astype(np.uint8) * 255
    m_blur = cv2.GaussianBlur(m, (5, 5), 0)
    gx = cv2.Sobel(m_blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(m_blur, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    valid = mag > 1.0
    ang_norm = cv2.phase(gx, gy, angleInDegrees=False)  # [0, 2pi)
    ang_tan = ang_norm + (np.pi / 2.0)
    ang_tan = ((ang_tan + np.pi / 2) % np.pi) - np.pi / 2  # [-pi/2, pi/2]
    return ang_tan.astype(np.float32), valid


def _write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


# =============================================================================
# GEOMETRY / RASTER HELPERS
# =============================================================================
def _compute_zoom_scaled_geom():
    zoom = np.random.uniform(*ZOOM_RANGE)
    width_min, width_max = (BASE_WIDTH_RANGE[0] * zoom, BASE_WIDTH_RANGE[1] * zoom) if SCALE_WIDTH_WITH_ZOOM else BASE_WIDTH_RANGE
    length_min, length_max = (BASE_LENGTH_RANGE[0] * zoom, BASE_LENGTH_RANGE[1] * zoom) if SCALE_LENGTH_WITH_ZOOM else BASE_LENGTH_RANGE
    return zoom, (length_min, length_max), (width_min, width_max)


def _axis_float_to_fixed(axis_f, shift_bits):
    s = float(1 << int(shift_bits))
    return np.round(np.asarray(axis_f, dtype=np.float32) * s).astype(np.int32)


def _draw_polyline(img, axis_f, color, thickness):
    axis_fixed = _axis_float_to_fixed(axis_f, SHIFT_BITS)
    cv2.polylines(img, [axis_fixed], False, color, thickness=int(thickness), lineType=cv2.LINE_AA, shift=int(SHIFT_BITS))


def _rasterize_polyline_mask(axis_f, H, W, thickness):
    tmp = np.zeros((H, W), np.uint8)
    _draw_polyline(tmp, axis_f, 255, thickness)
    return tmp > 0


def generate_bundle_path(h, w, base_theta, target_len_px,
                         step_px, curv_std, curv_max_deg,
                         margin, corr_steps, start_xy=None):
    """
    Returns axis in FLOAT coords (Nx2) to preserve subpixel geometry.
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


# =============================================================================
# PLACEMENT SAMPLERS (unchanged logic)
# =============================================================================
def _tile_weights_from_coverage(coverage_counts, grid_rows, grid_cols, alpha):
    H, W = coverage_counts.shape
    gr, gc = max(1, int(grid_rows)), max(1, int(grid_cols))
    cov_small = cv2.resize(coverage_counts.astype(np.float32), (gc, gr), interpolation=cv2.INTER_AREA)
    inv = 1.0 / (cov_small + 1e-3)
    inv = inv / (inv.max() + 1e-9)
    weights = inv ** float(alpha)
    total = float(weights.sum())
    if total <= 0.0:
        return None, gr, gc
    return (weights / total).ravel(), gr, gc


def _sample_point_from_tile(H, W, margin, gr, gc, tile_index):
    row, col = tile_index // gc, tile_index % gc
    x0, x1 = col * (W / gc), (col + 1) * (W / gc)
    y0, y1 = row * (H / gr), (row + 1) * (H / gr)
    x0, x1 = max(x0, margin), min(x1, W - margin)
    y0, y1 = max(y0, margin), min(y1, H - margin)
    if (x1 <= x0) or (y1 <= y0):
        return float(np.random.uniform(margin, W - margin)), float(np.random.uniform(margin, H - margin))
    return float(np.random.uniform(x0, x1)), float(np.random.uniform(y0, y1))


def _choose_start_point(H, W, margin, coverage_counts):
    if (not USE_TILE_BASED_START) or coverage_counts is None:
        return float(np.random.uniform(margin, W - margin)), float(np.random.uniform(margin, H - margin))
    probs, gr, gc = _tile_weights_from_coverage(coverage_counts, UNIFORMITY_GRID[0], UNIFORMITY_GRID[1], UNIFORMITY_ALPHA)
    if probs is None:
        return float(np.random.uniform(margin, W - margin)), float(np.random.uniform(margin, H - margin))
    idx = np.random.choice(probs.size, p=probs)
    return _sample_point_from_tile(H, W, margin, gr, gc, idx)


def _choose_start_point_from_biggest_hole(H, W, margin, covered_mask):
    empty = (~covered_mask).astype(np.uint8) * 255
    empty = cv2.morphologyEx(empty, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
    dist = cv2.distanceTransform(empty, distanceType=cv2.DIST_L2, maskSize=5)
    if dist.size == 0:
        return float(np.random.uniform(margin, W - margin)), float(np.random.uniform(margin, H - margin)), 0.0

    dist[:margin, :] = 0; dist[-margin:, :] = 0; dist[:, :margin] = 0; dist[:, -margin:] = 0
    max_val = float(dist.max())
    if max_val <= 0.0:
        return float(np.random.uniform(margin, W - margin)), float(np.random.uniform(margin, H - margin)), 0.0
    y, x = np.unravel_index(np.argmax(dist), dist.shape)
    return float(x), float(y), max_val


# =============================================================================
# IMAGE GENERATION
# =============================================================================
def draw_one_orientation_image(idx, H, W):
    branch_masks = [np.zeros((H, W), np.uint8) for _ in range(NUM_BRANCHES)]
    merge_full = np.zeros((H, W), np.uint8)
    merge_full_color = np.zeros((H, W, 3), np.uint8)
    merge_lines = np.zeros((H, W), np.uint8)
    coverage_counts = np.zeros((H, W), np.uint16)

    margin = int(MARGIN_OFFSET)
    zoom, length_range, width_range = _compute_zoom_scaled_geom()
    target_covered = 1.0 - float(TARGET_EMPTY_FRACTION)

    filament_records = []  # each: {"branch": int, "axis": float(N,2), "width": int}
    max_stack_local = int(MAX_STACK_PER_PIXEL)
    accepted = 0

    def covered_fraction():
        covered = (coverage_counts > 0) if COVERAGE_FROM_FULL_WIDTH else (merge_lines > 0)
        return float(covered.mean())

    def _try_place_bundle(start_xy=None, prefer_new_coverage=False):
        nonlocal accepted, max_stack_local

        for _ in range(MAX_PLACEMENT_TRIES):
            bin_idx = np.random.randint(0, NUM_BRANCHES)
            base_theta_center = bin_idx * BIN_WIDTH + BIN_WIDTH / 2.0
            base_theta = base_theta_center + np.random.uniform(-BIN_JITTER_FRAC, BIN_JITTER_FRAC) * BIN_WIDTH

            if start_xy is None:
                sx, sy = _choose_start_point(H, W, margin, coverage_counts)
            else:
                sx, sy = float(start_xy[0]), float(start_xy[1])

            target_len = np.random.uniform(*length_range)
            full_thickness = max(1, int(np.round(np.random.uniform(*width_range))))
            line_thickness = max(1, int(LINES_THICKNESS))
            curv_std = np.random.uniform(*CURV_STD_RANGE)
            corr_steps = np.random.uniform(*CURV_CORR_STEPS_RANGE)

            axis_f = generate_bundle_path(
                H, W, base_theta, target_len, STEP_PX, curv_std, CURV_MAX_DEG_PER_STEP, margin, corr_steps, (sx, sy)
            )
            if axis_f.shape[0] < 2:
                continue

            cand_mask = _rasterize_polyline_mask(axis_f, H, W, full_thickness)
            bundle_area = int(cand_mask.sum())
            if bundle_area == 0:
                continue

            if LIMIT_MAX_STACK and np.any(coverage_counts[cand_mask] >= max_stack_local):
                continue

            if prefer_new_coverage:
                new_cov = np.logical_and(cand_mask, coverage_counts == 0)
                if int(new_cov.sum()) < 0.15 * bundle_area:
                    continue

            # accept
            accepted += 1
            coverage_counts[cand_mask] += 1

            _draw_polyline(merge_full, axis_f, 255, full_thickness)
            _draw_polyline(merge_full_color, axis_f, BRANCH_COLORS[bin_idx], full_thickness)
            _draw_polyline(merge_lines, axis_f, 255, line_thickness)

            branch_thickness = line_thickness if BRANCH_AS_LINES else full_thickness
            _draw_polyline(branch_masks[bin_idx], axis_f, 255, branch_thickness)

            filament_records.append({"branch": int(bin_idx), "axis": axis_f.copy(), "width": int(full_thickness)})
            return True

        return False

    if VERBOSE_PER_IMAGE:
        print(f"[img {idx:04d}] zoom={zoom:.3f}, target_covered={target_covered:.3f}")

    # Phase 1: fill to target coverage
    while (covered_fraction() < target_covered) and (accepted < MAX_ACCEPTED_BUNDLES):
        if _try_place_bundle(start_xy=None, prefer_new_coverage=False):
            continue
        # relax local stack limit slightly to prevent deadlock near the end
        if LIMIT_MAX_STACK and max_stack_local < 12:
            max_stack_local = min(12, max_stack_local + 1)
        else:
            break

    # Phase 2: hole-filling using distance transform peaks
    if ENABLE_HOLE_FILL_PASS and (covered_fraction() < target_covered) and (accepted < MAX_ACCEPTED_BUNDLES):
        for _ in range(HOLE_FILL_ITERS):
            if covered_fraction() >= target_covered or accepted >= MAX_ACCEPTED_BUNDLES:
                break
            covered = (coverage_counts > 0) if COVERAGE_FROM_FULL_WIDTH else (merge_lines > 0)
            sx, sy, radius = _choose_start_point_from_biggest_hole(H, W, margin, covered)
            if radius < HOLE_FILL_MIN_RADIUS_PX:
                break
            if not _try_place_bundle(start_xy=(sx, sy), prefer_new_coverage=True):
                break

    if VERBOSE_PER_IMAGE:
        cov = covered_fraction()
        print(f"[img {idx:04d}] accepted={accepted}, covered={cov:.3f}, empty={1.0-cov:.3f}")

    base = f"cnt_orient_{idx:04d}"

    # --- save images ----------------------------------------------------------
    for k, bm in enumerate(branch_masks):
        cv2.imwrite(os.path.join(BRANCH_DIRS[k], f"{base}_branch_{k+1}.png"), bm)

    cv2.imwrite(os.path.join(MERGE_FULL_DIR,       f"{base}_merge.png"), merge_full)
    cv2.imwrite(os.path.join(MERGE_FULL_COLOR_DIR, f"{base}_merge.png"), merge_full_color)
    cv2.imwrite(os.path.join(MERGE_LINES_DIR,      f"{base}_merge.png"), merge_lines)

    # --- compute + save stats (NEW) ------------------------------------------
    covered_mask = (coverage_counts > 0) if COVERAGE_FROM_FULL_WIDTH else (merge_lines > 0)
    overlap_mask = coverage_counts > 1

    # Tangent maps per branch for contact angle estimation
    tan_maps, tan_valids = [], []
    for k in range(NUM_BRANCHES):
        th, va = _tangent_angle_map_from_mask(branch_masks[k])
        tan_maps.append(th); tan_valids.append(va)

    contact_angles_full = []
    contact_angles_by_branch = [[] for _ in range(NUM_BRANCHES)]
    for i in range(NUM_BRANCHES):
        for j in range(i + 1, NUM_BRANCHES):
            ov = (branch_masks[i] > 0) & (branch_masks[j] > 0)
            if not np.any(ov):
                continue
            thi, thj = tan_maps[i], tan_maps[j]
            vai, vaj = tan_valids[i], tan_valids[j]
            if thi is None or thj is None or vai is None or vaj is None:
                continue
            valid = ov & vai & vaj
            if not np.any(valid):
                continue
            d = _angle_diff_abs(thi[valid], thj[valid])
            if d.size > 200000:
                sel = np.random.choice(d.size, size=200000, replace=False)
                d = d[sel]
            d_list = d.astype(np.float32).tolist()
            contact_angles_full.extend(d_list)
            contact_angles_by_branch[i].extend(d_list)
            contact_angles_by_branch[j].extend(d_list)

    # Per-filament distributions
    arc_by_branch = [[] for _ in range(NUM_BRANCHES)]
    ang_by_branch = [[] for _ in range(NUM_BRANCHES)]
    wid_by_branch = [[] for _ in range(NUM_BRANCHES)]
    tor_by_branch = [[] for _ in range(NUM_BRANCHES)]

    arc_all, ang_all, wid_all, tor_all = [], [], [], []
    for rec in filament_records:
        b = int(rec["branch"])
        axis = rec["axis"]
        wid = float(rec["width"])
        arc = _polyline_arc_length(axis)
        e2e = _polyline_end_to_end(axis)
        tor = float(arc / (e2e + 1e-9))
        ang = _polyline_mean_angle(axis)

        arc_by_branch[b].append(arc); ang_by_branch[b].append(ang)
        wid_by_branch[b].append(wid); tor_by_branch[b].append(tor)

        arc_all.append(arc); ang_all.append(ang); wid_all.append(wid); tor_all.append(tor)

    branch_pixel_counts = [int((branch_masks[k] > 0).sum()) for k in range(NUM_BRANCHES)]
    overlap_pixels = int(overlap_mask.sum())
    covered_pixels = int(covered_mask.sum())

    overlap_proxy = {
        "overlap_pixels": int(overlap_pixels),
        "covered_pixels": int(covered_pixels),
        "overlap_fraction_of_covered": float(overlap_pixels / (covered_pixels + 1e-9)),
        "sum_excess_coverage": int(np.maximum(coverage_counts.astype(np.int32) - 1, 0).sum()),
        "max_coverage": int(coverage_counts.max()) if coverage_counts.size else 0,
    }

    full_stats = {
        "id": base,
        "image_size_hw": [int(H), int(W)],
        "total_filaments": int(len(filament_records)),
        "total_pixels": int((merge_full > 0).sum()),
        "arc_length_distribution": _histogram(arc_all, bins=60),
        "angle_distribution": _histogram(ang_all, bins=36, data_range=[-np.pi / 2, np.pi / 2]),
        "mean_width_distribution": _histogram(wid_all, bins=30),
        "tortuosity_distribution": _histogram(tor_all, bins=50),
        "contact_angle_distribution": _histogram(contact_angles_full, bins=36, data_range=[0.0, np.pi / 2]),
        "overlap_proxy": overlap_proxy,
        "unique_contacts": int(_connected_components_count(overlap_mask)),
        "coverage": {"covered_fraction": float(covered_mask.mean()), "empty_fraction": float(1.0 - covered_mask.mean())},
        "rendering": {"subpixel_shift_bits": int(SHIFT_BITS), "step_px": float(STEP_PX), "line_type": "LINE_AA"},
    }

    branch_stats = []
    for k in range(NUM_BRANCHES):
        ovk = int(((branch_masks[k] > 0) & overlap_mask).sum())
        bs = {
            "id": base,
            "branch_index": int(k + 1),
            "total_filaments": int(len(arc_by_branch[k])),
            "total_pixels": int(branch_pixel_counts[k]),
            "arc_length_distribution": _histogram(arc_by_branch[k], bins=60),
            "angle_distribution": _histogram(ang_by_branch[k], bins=36, data_range=[-np.pi / 2, np.pi / 2]),
            "mean_width_distribution": _histogram(wid_by_branch[k], bins=30),
            "tortuosity_distribution": _histogram(tor_by_branch[k], bins=50),
            "contact_angle_distribution": _histogram(contact_angles_by_branch[k], bins=36, data_range=[0.0, np.pi / 2]),
            "overlap_proxy": {
                "overlap_pixels_branch_participates": int(ovk),
                "branch_pixels": int(branch_pixel_counts[k]),
                "overlap_fraction_of_branch": float(ovk / (branch_pixel_counts[k] + 1e-9)),
            },
            "unique_contacts": int(_connected_components_count((branch_masks[k] > 0) & overlap_mask)),
        }
        branch_stats.append(bs)

    # Write stats JSONs
    _write_json(os.path.join(STATS_DIR, f"{base}_stats.json"), {"full": full_stats, "branches": branch_stats})
    for k in range(NUM_BRANCHES):
        _write_json(os.path.join(BRANCH_DIRS[k], f"{base}_branch_{k+1}.json"), branch_stats[k])
    _write_json(os.path.join(MERGE_FULL_DIR, f"{base}_merge.json"), full_stats)


# =============================================================================
# MAIN
# =============================================================================
def main():
    np.random.seed(SEED)
    ensure_dirs()

    H, W = (int(IMG_SIZE), int(IMG_SIZE)) if isinstance(IMG_SIZE, int) else (int(IMG_SIZE[0]), int(IMG_SIZE[1]))

    print(f"Generating {N_IMAGES} orientation images ({H}x{W}) with UNIFORM FILL...")
    print(f"Target empty fraction: {TARGET_EMPTY_FRACTION}  (target covered: {1.0 - TARGET_EMPTY_FRACTION:.3f})")
    print(f"Zoom range: {ZOOM_RANGE}")
    print(f"Tile-based start: {USE_TILE_BASED_START}, grid={UNIFORMITY_GRID}, alpha={UNIFORMITY_ALPHA}")
    if LIMIT_MAX_STACK:
        print(f"Local stacking limit: MAX_STACK_PER_PIXEL = {MAX_STACK_PER_PIXEL} (relaxes up to 12 if needed)")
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