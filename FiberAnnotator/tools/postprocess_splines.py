import os
import glob
import json
import math
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# CONFIG – repo-relative paths
# ----------------------------------------------------------------------
# This file lives in CNT_SEM/FiberAnnotator/
# Project root = CNT_SEM
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = PROJECT_ROOT / "Datasets"
ANN_BASE = DATASETS_DIR / "processed" / "annotator"

IMAGE_DIR = str(ANN_BASE)                 # folder with the annotated images
SPLINE_CSV_DIR = str(ANN_BASE / "csv")    # spline CSVs from FiberAnnotator
MASK_OUT_DIR = str(ANN_BASE / "masks")    # one binary mask per fibre
OVERLAY_OUT_DIR = str(ANN_BASE / "overlays")  # original + coloured fibres
COCO_JSON_PATH = str(ANN_BASE / "fiber_annotations_coco.json")
CATEGORY_NAME = "fiber"

os.makedirs(MASK_OUT_DIR, exist_ok=True)
os.makedirs(OVERLAY_OUT_DIR, exist_ok=True)
os.makedirs(SPLINE_CSV_DIR, exist_ok=True)  # safe even if already exists



# Cap local half-width to this multiple of annotated half-width
WIDTH_LIMIT_FACTOR = 1.1  # 1.2–1.5 usually OK; lower = more aggressive trimming
# ----------------------------------------------------------------------
# CSV READER
# ----------------------------------------------------------------------
def read_spline_csv(path):
    """
    Read a spline CSV produced by Spline.save().

    Assumption:
      - CSV has header row
      - At least 'x' and 'y' columns
      - Optional 'width' column
    """
    import csv

    xs, ys = [], []
    width = None

    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        if fieldnames is None:
            raise RuntimeError(f"No header in spline CSV: {path}")

        if "x" not in fieldnames or "y" not in fieldnames:
            raise RuntimeError(
                f"Spline CSV {path} does not have 'x'/'y' columns. "
                f"Found columns: {fieldnames}"
            )

        for row in reader:
            xs.append(float(row["x"]))
            ys.append(float(row["y"]))
            if width is None and "width" in row:
                width = float(row["width"])

    if width is None:
        width = 1.0

    coords = np.stack([xs, ys], axis=1)  # (N, 2)
    return coords, width


# ----------------------------------------------------------------------
# GEOMETRY / METRICS
# ----------------------------------------------------------------------
def polyline_length(coords):
    """Length of an (N, 2) polyline in px."""
    diffs = np.diff(coords, axis=0)
    seg_lengths = np.linalg.norm(diffs, axis=1)
    return float(seg_lengths.sum())


def tortuosity(coords):
    """Arc length divided by end-to-end distance of a polyline (1.0 if degenerate)."""
    if len(coords) < 2:
        return 1.0
    L = polyline_length(coords)
    d = np.linalg.norm(coords[-1] - coords[0])
    if d == 0:
        return 1.0
    return float(L / d)


def mean_curvature_discrete(coords):
    """
    Simple discrete curvature estimate: mean |theta / l|.
    """
    if len(coords) < 3:
        return 0.0
    curvatures = []
    for i in range(1, len(coords) - 1):
        p_prev = coords[i - 1]
        p = coords[i]
        p_next = coords[i + 1]

        v1 = p - p_prev
        v2 = p_next - p

        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        if norm1 == 0 or norm2 == 0:
            continue

        cos_theta = np.clip(np.dot(v1, v2) / (norm1 * norm2), -1.0, 1.0)
        theta = math.acos(cos_theta)
        l = 0.5 * (norm1 + norm2)
        if l > 0:
            curvatures.append(theta / l)

    if not curvatures:
        return 0.0
    return float(np.mean(np.abs(curvatures)))


def resample_polyline(coords, step=1.0):
    """
    Resample polyline to roughly uniform spacing (step ~ 1 px).
    coords: (N, 2)
    returns: (M, 2)
    """
    coords = np.asarray(coords, dtype=float)
    if len(coords) < 2:
        return coords.copy()

    diffs = np.diff(coords, axis=0)
    seg_lengths = np.linalg.norm(diffs, axis=1)
    cumlen = np.concatenate([[0.0], np.cumsum(seg_lengths)])
    total_len = cumlen[-1]
    if total_len == 0:
        return coords.copy()

    n_samples = max(int(total_len / step), 2)
    s_new = np.linspace(0, total_len, n_samples)

    xs = np.interp(s_new, cumlen, coords[:, 0])
    ys = np.interp(s_new, cumlen, coords[:, 1])
    return np.stack([xs, ys], axis=1)



# ----------------------------------------------------------------------
# FIBRE MASK VIA BAND + OTSU + WATERSHED
# ----------------------------------------------------------------------
def make_fiber_mask_watershed(coords, width_init, img_gray, band_factor=3.0):
    """
    Build a variable-width fibre mask constrained to the fibre edges using:

      - band ROI around spline
      - Gaussian blur + Otsu threshold
      - candidate = Otsu foreground ∧ band
      - watershed with centreline as foreground marker and (candidate==0) as background
      - final = watershed label==2 ∧ candidate (+ safety tube along spline)

    coords: (N, 2)
    width_init: initial thickness from annotation (px)
    img_gray: (H, W) float32 in [0,1]

    Returns:
      mask_fiber (uint8 0/255),
      mean_width_px (float) ≈ area / centreline_length
    """
    H, W = img_gray.shape
    mask_fiber = np.zeros((H, W), dtype=np.uint8)

    # Resample spline for smoother centreline
    centerline = resample_polyline(coords, step=1.0)
    if len(centerline) < 2:
        return mask_fiber, float(width_init)

    L = polyline_length(centerline)
    if L <= 0:
        return mask_fiber, float(width_init)

    # --- band ROI around centreline ---
    band_thickness = max(int(round(band_factor * width_init)), int(width_init) + 6)
    band_thickness = max(band_thickness, 3)

    band_mask = np.zeros((H, W), dtype=np.uint8)
    pts = np.round(centerline).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(band_mask, [pts], isClosed=False, color=255, thickness=band_thickness)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    band_mask = cv2.dilate(band_mask, kernel, iterations=1)

    # --- blur + Otsu threshold ---
    blur = cv2.GaussianBlur(img_gray, (0, 0), sigmaX=1.0)
    gray_u8 = np.clip(blur * 255.0, 0, 255).astype(np.uint8)

    _, bin_img = cv2.threshold(
        gray_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # ensure fibre is foreground (bright)
    inside_vals = bin_img[band_mask > 0]
    outside_vals = bin_img[band_mask == 0]
    if inside_vals.size > 0 and outside_vals.size > 0:
        if inside_vals.mean() < outside_vals.mean():
            bin_img = 255 - bin_img

    candidate_band = cv2.bitwise_and(bin_img, band_mask)
    candidate_band = cv2.morphologyEx(candidate_band, cv2.MORPH_OPEN, kernel, iterations=1)
    candidate_band = cv2.morphologyEx(candidate_band, cv2.MORPH_CLOSE, kernel, iterations=1)

    if np.count_nonzero(candidate_band) == 0:
        # fallback: just the band
        mask_fiber = band_mask.copy()
        area_px = np.count_nonzero(mask_fiber)
        mean_width = area_px / max(L, 1e-6)
        return mask_fiber, float(mean_width)

    # --- crop to bounding box of candidate/band ---
    ys, xs = np.where(candidate_band > 0)
    y0 = max(0, ys.min() - 5)
    y1 = min(H, ys.max() + 6)
    x0 = max(0, xs.min() - 5)
    x1 = min(W, xs.max() + 6)

    cand_crop = candidate_band[y0:y1, x0:x1]
    band_crop = band_mask[y0:y1, x0:x1]
    gray_crop = gray_u8[y0:y1, x0:x1]

    # --- markers for watershed ---
    markers = np.zeros_like(gray_crop, dtype=np.int32)
    # sure background inside crop: outside candidate
    markers[cand_crop == 0] = 1

    # sure foreground: thin centreline in crop
    centreline_img = np.zeros_like(gray_crop, dtype=np.uint8)
    pts_crop = np.round(centerline - np.array([x0, y0])).astype(np.int32).reshape(-1, 1, 2)
    thin_thickness = max(1, int(round(width_init / 3.0)))
    cv2.polylines(centreline_img, [pts_crop], isClosed=False, color=255, thickness=thin_thickness)
    centreline_img = cv2.bitwise_and(centreline_img, cand_crop)  # keep only inside candidate
    markers[centreline_img > 0] = 2

    # If somehow we have no foreground marker, fallback to band
    if np.count_nonzero(markers == 2) == 0:
        markers[cand_crop > 0] = 2

    # watershed expects 3-channel image
    color_crop = cv2.cvtColor(gray_crop, cv2.COLOR_GRAY2BGR)
    cv2.watershed(color_crop, markers)  # modifies markers in-place

    mask_crop = np.zeros_like(gray_crop, dtype=np.uint8)
    mask_crop[markers == 2] = 255

    # final mask constrained to candidate AND band (no overflow)
    mask_crop = cv2.bitwise_and(mask_crop, cand_crop)
    mask_crop = cv2.bitwise_and(mask_crop, band_crop)

    # ------------------------------------------------------------------
    # enforce continuous filled “tube” along the spline
    # ------------------------------------------------------------------
    safety = np.zeros_like(mask_crop, dtype=np.uint8)
    safety_thick = max(1, int(round(0.6 * width_init)))  # ~60% of annotated width
    cv2.polylines(
        safety,
        [pts_crop],
        isClosed=False,
        color=255,
        thickness=safety_thick,
    )
    safety = cv2.bitwise_and(safety, band_crop)

    # Union watershed mask with safety tube
    mask_crop = cv2.bitwise_or(mask_crop, safety)

    # ------------------------------------------------------------------
    # Clamp local half-width using distance to centreline
    #      → prunes protrusions that stray far from the spline
    # ------------------------------------------------------------------
    if width_init > 0:
        centreline_thin = np.zeros_like(mask_crop, dtype=np.uint8)
        cv2.polylines(
            centreline_thin,
            [pts_crop],
            isClosed=False,
            color=255,
            thickness=1,
        )
        # distanceTransform: distance of each pixel to nearest zero
        # so make centreline = 0, everything else = 255
        bg = 255 - centreline_thin
        dist = cv2.distanceTransform(bg, cv2.DIST_L2, 3)

        max_half = max(2.0, 0.5 * float(width_init) * float(WIDTH_LIMIT_FACTOR))
        too_far = (mask_crop > 0) & (dist > max_half)
        mask_crop[too_far] = 0

    # ------------------------------------------------------------------
    # Prune thin protrusions outside the safety tube by a light
    #      erosion that does NOT touch the core tube itself
    # ------------------------------------------------------------------
    outer = mask_crop.copy()
    outer[safety > 0] = 0          # only the "halo" outside the core
    if np.any(outer):
        outer = cv2.erode(outer, kernel, iterations=4)
    mask_crop = cv2.bitwise_or(outer, safety)

    # Smooth edges, fill small teeth / gaps
    mask_crop = cv2.morphologyEx(mask_crop, cv2.MORPH_CLOSE, kernel, iterations=1)
    mask_crop = cv2.morphologyEx(mask_crop, cv2.MORPH_OPEN,  kernel, iterations=1)


    mask_fiber[y0:y1, x0:x1] = mask_crop

    area_px = np.count_nonzero(mask_fiber)
    mean_width = area_px / max(L, 1e-6)

    return mask_fiber, float(mean_width)


# ----------------------------------------------------------------------
# OVERLAY + HISTOGRAMS
# ----------------------------------------------------------------------
def build_overlay(image_bgr, masks):
    """
    Draws clearly visible coloured fibres on top of the original image.

    - interior of mask: strongly tinted (0.3 * original + 0.7 * color)
    - edges of mask: pure color (no blending)
    """
    overlay = image_bgr.copy()

    # Strong, non-white colours (BGR)
    palette = np.array([
        [  0,   0, 255],  # red
        [  0, 255,   0],  # green
        [255,   0,   0],  # blue
        [  0, 255, 255],  # yellow
        [255,   0, 255],  # magenta
        [255, 255,   0],  # cyan
    ], dtype=np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    for i, m in enumerate(masks):
        if m is None:
            continue

        m = m.astype(np.uint8)
        color = palette[i % len(palette)]

        # Edge of fibre (1-pixel band)
        edges = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, kernel)

        # Tint interior
        interior = m > 0
        if np.any(interior):
            orig = overlay[interior].astype(np.float32)
            overlay[interior] = (
                0.3 * orig + 0.7 * color.astype(np.float32)
            ).clip(0, 255).astype(np.uint8)

        # Strong edge (pure color)
        edge_mask = edges > 0
        overlay[edge_mask] = color

    return overlay



def save_hist(data, title, xlabel, out_name, bins=30):
    """Save a histogram of `data` with `bins` bins to `out_name` (PNG, 200 dpi); skips empty data with a warning."""
    if not data:
        print(f"[WARN] No data for {title}")
        return
    arr = np.array(data, dtype=float)
    plt.figure()
    plt.hist(arr, bins=bins)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_name, dpi=200)
    plt.close()


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
def main():
    """Rasterise every annotated spline of the images in IMAGE_DIR with a watershed, then write the per-fibre masks, overlays, a COCO JSON and the width, length, tortuosity and curvature histograms."""
    # Accept common image extensions
    exts = ("*.jpg", "*.jpeg", "*.png", "*.tif", "*.tiff", "*.bmp")
    image_files = []
    for ext in exts:
        image_files.extend(glob.glob(os.path.join(IMAGE_DIR, ext)))
    image_files = sorted(image_files)

    print(f"[INFO] Found {len(image_files)} images in {IMAGE_DIR}")

    coco_images = []
    coco_annotations = []
    coco_categories = [{"id": 1, "name": CATEGORY_NAME, "supercategory": "fiber"}]

    next_image_id = 1
    next_ann_id = 1

    all_lengths = []
    all_tortuosities = []
    all_curvatures = []
    all_widths = []  # refined mean width per fibre

    for image_path in image_files:
        img_basename = os.path.basename(image_path)
        stem = os.path.splitext(img_basename)[0]  # e.g. "foo" or "foo_image"
        image_id = stem.replace("_image", "")     # mirrors annotator logic

        # find spline CSVs for this image_id in the global CSV directory
        spline_glob = os.path.join(SPLINE_CSV_DIR, f"{image_id}_spline*.csv")
        spline_files = sorted(glob.glob(spline_glob))



        print(
            f"[INFO] Image {img_basename}: image_id='{image_id}', "
            f"{len(spline_files)} spline files"
        )

        if not spline_files:
            continue

        # load image
        img = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if img is None:
            print(f"[WARN] Could not read image {image_path}")
            continue
        H, W = img.shape[:2]

        # grayscale in [0,1]
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

        # COCO image entry
        coco_images.append(
            {
                "id": next_image_id,
                "file_name": img_basename,
                "width": W,
                "height": H,
            }
        )

        fiber_masks = []

        for fiber_idx, spline_path in enumerate(spline_files):
            print(f"    [INFO] Reading spline {spline_path}")
            coords, width_init = read_spline_csv(spline_path)

            # metrics in coordinate space
            L = polyline_length(coords)
            T = tortuosity(coords)
            K = mean_curvature_discrete(coords)

            all_lengths.append(L)
            all_tortuosities.append(T)
            all_curvatures.append(K)

            # mask via band + Otsu + watershed
            mask, width_refined = make_fiber_mask_watershed(
                coords, width_init, img_gray, band_factor=3.0
            )
            all_widths.append(width_refined)
            fiber_masks.append(mask)

            # save mask
            mask_name = f"{image_id}_fiber{fiber_idx:03d}.png"
            mask_path = os.path.join(MASK_OUT_DIR, mask_name)
            cv2.imwrite(mask_path, mask)

            # COCO annotation
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if not contours:
                continue
            contour = max(contours, key=cv2.contourArea)
            area = float(cv2.contourArea(contour))
            x, y, w_box, h_box = cv2.boundingRect(contour)
            seg = contour.reshape(-1, 2).astype(float)
            seg_flat = seg.flatten().tolist()

            ann = {
                "id": next_ann_id,
                "image_id": next_image_id,
                "category_id": 1,
                "segmentation": [seg_flat],
                "area": area,
                "bbox": [float(x), float(y), float(w_box), float(h_box)],
                "iscrowd": 0,
            }
            coco_annotations.append(ann)
            next_ann_id += 1

        # overlay
        overlay = build_overlay(img, fiber_masks)
        overlay_name = f"{image_id}_overlay.png"
        overlay_path = os.path.join(OVERLAY_OUT_DIR, overlay_name)
        cv2.imwrite(overlay_path, overlay)

        next_image_id += 1

    # COCO JSON
    coco = {
        "images": coco_images,
        "annotations": coco_annotations,
        "categories": coco_categories,
    }
    with open(COCO_JSON_PATH, "w") as f:
        json.dump(coco, f, indent=2)
    print(f"[INFO] Wrote COCO JSON to {COCO_JSON_PATH}")
    print(f"[INFO] Total annotations: {len(coco_annotations)}")

    # ------------------------------------------------------------------
    # PLOTS: width, length, tortuosity, curvature
    # ------------------------------------------------------------------
    DIST_OUT_DIR = os.path.join(OVERLAY_OUT_DIR, "distributions")
    os.makedirs(DIST_OUT_DIR, exist_ok=True)

    save_hist(
        all_widths,
        "Fiber width distribution (refined, variable)",
        "Width [px]",
        os.path.join(DIST_OUT_DIR, "dist_width.png"),
    )
    save_hist(
        all_lengths,
        "Fiber length distribution",
        "Length [px]",
        os.path.join(DIST_OUT_DIR, "dist_length.png"),
    )
    save_hist(
        all_tortuosities,
        "Fiber tortuosity distribution",
        "L / chord length [-]",
        os.path.join(DIST_OUT_DIR, "dist_tortuosity.png"),
    )
    save_hist(
        all_curvatures,
        "Fiber mean curvature distribution",
        "Mean |k| [1/px]",
        os.path.join(DIST_OUT_DIR, "dist_curvature.png"),
    )


if __name__ == "__main__":
    main()
