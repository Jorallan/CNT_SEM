#!/usr/bin/env python3
"""
cnt_geom_stats.py

Instance-level geometric descriptors for CNT bundle networks, computed
identically for

  * the manual FiberAnnotator ground truth
    (``*_centerlines.json`` + ``*_multilabel.npz`` + ``*_labels.tif``), and
  * synthetic masks from ``tools/generate_unet_orientation_training_data.py``
    (``instances/*_instances.json``, same schema as the GT centerline file).

Both sources are reduced to the same intermediate representation
(:class:`Sample`), so every descriptor is apples-to-apples by construction.

Descriptors
-----------
per instance : width, arc length, chord, tortuosity, RMS curvature at a fixed
               arc-length sampling step, endpoint class, coordination number
per network  : coverage fraction, stack ratio, endpoint-class fractions,
               contact-angle distribution, orientation distribution

Comparison uses two-sample KS and Wasserstein (EMD) distances, so a
calibration change is verifiable rather than eyeballed.

The npz emitter (``--emit-npz``) writes the ``instance_id/fg/boundary/
centerline/thickness/orient`` bundle that ``tools/calibration/cnt_descriptors.py``
consumes, so the existing descriptor/plot code runs unchanged on either source.

Author: Oday Allan
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]

# --------------------------------------------------------------------------- #
# Measurement knobs. These are measurement-scale choices: curvature in
# particular is only meaningful relative to the arc-length step it is
# evaluated at, so GT and synthetic must always share the same value.
# --------------------------------------------------------------------------- #
CURV_DS_PX = 5.0          # arc-length resampling step for curvature (px)
MIN_LEN_FOR_CURV = 3 * CURV_DS_PX
EDGE_BAND_PX = 8          # endpoint counts as "edge" within this of the border
TOUCH_RADIUS_PX = 6       # endpoint counts as "touch" within this of another id
CONTACT_MIN_FRONTIER_PX = 3
SHIFT_BITS = 4

# Rendering convention, kept in step with the generator. cv2's anti-aliased
# polyline renders a stroke `RENDER_WIDTH_BIAS_PX` wider than the requested
# thickness once binarised at BINARIZE_THR, so `Instance.width_px` always means
# the true rendered width and the bias is removed at draw time. Without this,
# synthetic instances measure ~17% wider than they claim while the GT's own
# rasteriser is faithful to 2%, and the two are not comparable.
BINARIZE_THR = 127
RENDER_WIDTH_BIAS_PX = 2.0


# =========================================================================== #
# Intermediate representation
# =========================================================================== #

@dataclass
class Instance:
    """One fibre: id, centreline `xy` ((N, 2) float, x/y px) and width in px."""
    id: int
    xy: np.ndarray          # (N,2) float centreline, image coords (x, y)
    width_px: float


@dataclass
class Sample:
    """One image: its instances plus rasterised flat label map and per-pixel stack count (computed on construction)."""
    name: str
    shape_hw: Tuple[int, int]
    instances: List[Instance]
    flat_labels: Optional[np.ndarray] = None   # (H,W) int32, 0 = background
    cov_count: Optional[np.ndarray] = None     # (H,W) uint8, instances per pixel
    _inst_index: Dict[int, Instance] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self._inst_index = {int(i.id): i for i in self.instances}
        if self.flat_labels is None or self.cov_count is None:
            self.rasterize()

    # -- rasterisation ----------------------------------------------------- #
    def rasterize(self) -> None:
        """Draw every instance to build a flat label map and a stack count."""
        H, W = self.shape_hw
        flat = np.zeros((H, W), np.int32)
        cov = np.zeros((H, W), np.uint16)
        tmp = np.zeros((H, W), np.uint8)
        for inst in self.instances:
            tmp[:] = 0
            draw_polyline(tmp, inst.xy, 255, inst.width_px)
            m = tmp > BINARIZE_THR
            flat[m] = int(inst.id)
            cov[m] += 1
        self.flat_labels = flat
        self.cov_count = np.minimum(cov, 255).astype(np.uint8)

    def instance_mask(self, iid: int, box: Optional[Tuple[int, int, int, int]] = None) -> np.ndarray:
        """Rasterise one instance, optionally only inside (y0, y1, x0, x1)."""
        H, W = self.shape_hw
        inst = self._inst_index[int(iid)]
        tmp = np.zeros((H, W), np.uint8)
        draw_polyline(tmp, inst.xy, 255, inst.width_px)
        if box is None:
            return tmp > BINARIZE_THR
        y0, y1, x0, x1 = box
        return tmp[y0:y1, x0:x1] > BINARIZE_THR

    @property
    def foreground(self) -> np.ndarray:
        """Boolean (H, W) map of pixels covered by at least one instance."""
        return self.cov_count > 0


def draw_polyline(img: np.ndarray, xy: np.ndarray, color, thickness: float,
                  correct_bias: bool = True) -> None:
    """Sub-pixel anti-aliased polyline, matching the generator's renderer.

    ``thickness`` is the desired *rendered* width; the cv2 stroke bias is
    removed here so that binarising at BINARIZE_THR yields that width.
    """
    t = float(thickness) - (RENDER_WIDTH_BIAS_PX if correct_bias else 0.0)
    s = 1 << SHIFT_BITS
    pts = np.round(np.asarray(xy, np.float32) * s).astype(np.int32)
    cv2.polylines(img, [pts], False, color,
                  thickness=max(1, int(round(t))),
                  lineType=cv2.LINE_AA, shift=SHIFT_BITS)


# =========================================================================== #
# Loaders
# =========================================================================== #

def _find_gt_base(gt_dir: Path) -> Path:
    hits = sorted(gt_dir.glob("*_centerlines.json"))
    if not hits:
        raise FileNotFoundError(f"No *_centerlines.json under {gt_dir}")
    return Path(str(hits[0])[: -len("_centerlines.json")])


def load_manual_gt(gt_dir: str | Path, include_blobs: bool = False) -> Sample:
    """Load the FiberAnnotator manual annotation as a :class:`Sample`.

    The true (overlap-preserving) per-instance masks from ``_multilabel.npz``
    are used for the flat map and stack count instead of re-rasterising, so GT
    geometry is never approximated by our own renderer.
    """
    gt_dir = Path(gt_dir)
    base = _find_gt_base(gt_dir)

    cl = json.loads((Path(str(base) + "_centerlines.json")).read_text())
    H, W = int(cl["image_shape_rc"][0]), int(cl["image_shape_rc"][1])

    instances = [
        Instance(id=int(f["id"]),
                 xy=np.asarray(f["centerline_xy"], np.float64),
                 width_px=float(f.get("width_px", cl.get("default_width_px", 5.0))))
        for f in cl["filaments"]
        if len(f["centerline_xy"]) >= 2
    ]

    flat = np.zeros((H, W), np.int32)
    cov = np.zeros(H * W, np.uint16)

    ml_path = Path(str(base) + "_multilabel.npz")
    if ml_path.exists():
        d = np.load(ml_path)
        ids, indptr, indices = d["ids"], d["indptr"], d["indices"]
        flat_flat = flat.reshape(-1)
        for k, iid in enumerate(ids):
            idx = indices[indptr[k]:indptr[k + 1]]
            flat_flat[idx] = int(iid)
            cov[idx] += 1
    else:  # fall back to the flattened label image
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        flat = np.array(Image.open(str(base) + "_labels.tif")).astype(np.int32)
        cov = (flat.reshape(-1) > 0).astype(np.uint16)

    if include_blobs:
        blob_path = Path(str(base) + "_blobs.tif")
        if blob_path.exists():
            from PIL import Image
            Image.MAX_IMAGE_PIXELS = None
            blobs = np.array(Image.open(blob_path)).astype(np.int32)
            m = blobs > 0
            flat[m] = blobs[m]
            cov.reshape(H, W)[m] += 1

    return Sample(name=gt_dir.name, shape_hw=(H, W), instances=instances,
                  flat_labels=flat, cov_count=np.minimum(cov, 255).astype(np.uint8).reshape(H, W))


def load_instances_json(path: str | Path) -> Sample:
    """Load a synthetic ``*_instances.json`` written by the mask generator."""
    path = Path(path)
    d = json.loads(path.read_text())
    H, W = int(d["image_shape_rc"][0]), int(d["image_shape_rc"][1])
    instances = [
        Instance(id=int(f["id"]),
                 xy=np.asarray(f["centerline_xy"], np.float64),
                 width_px=float(f["width_px"]))
        for f in d["filaments"]
        if len(f["centerline_xy"]) >= 2
    ]
    return Sample(name=path.stem, shape_hw=(H, W), instances=instances)


def load_synthetic_dir(mask_root: str | Path, limit: Optional[int] = None) -> List[Sample]:
    """Load every ``instances/*_instances.json`` under a generated mask folder."""
    root = Path(mask_root)
    inst_dir = root / "instances"
    files = sorted(inst_dir.glob("*_instances.json"))
    if not files:
        raise FileNotFoundError(
            f"No *_instances.json under {inst_dir}. Regenerate the masks with the "
            "current generator (it writes per-instance centrelines)."
        )
    if limit:
        files = files[:limit]
    return [load_instances_json(f) for f in files]


# =========================================================================== #
# Per-instance geometry
# =========================================================================== #

def resample_uniform(xy: np.ndarray, ds: float) -> Optional[np.ndarray]:
    """Resample a polyline to uniform arc-length spacing ``ds``."""
    d = np.diff(xy, axis=0)
    seg = np.hypot(d[:, 0], d[:, 1])
    s = np.concatenate([[0.0], np.cumsum(seg)])
    L = float(s[-1])
    if L < 2 * ds:
        return None
    n = int(L // ds) + 1
    su = np.linspace(0.0, L, n)
    return np.column_stack([np.interp(su, s, xy[:, 0]), np.interp(su, s, xy[:, 1])])


def arc_length(xy: np.ndarray) -> float:
    """Polyline length in px of an (N, 2) array."""
    d = np.diff(xy, axis=0)
    return float(np.hypot(d[:, 0], d[:, 1]).sum())


def chord_length(xy: np.ndarray) -> float:
    """Straight-line distance in px between the first and last point of an (N, 2) polyline."""
    return float(np.hypot(*(xy[-1] - xy[0])))


def curvature_stats(xy: np.ndarray, ds: float = CURV_DS_PX) -> Tuple[float, float]:
    """(k_rms, k_abs_mean) in rad/px, evaluated at arc-length step ``ds``."""
    L = arc_length(xy)
    if L < MIN_LEN_FOR_CURV:
        return float("nan"), float("nan")
    r = resample_uniform(xy, ds)
    if r is None or len(r) < 4:
        return float("nan"), float("nan")
    d = np.diff(r, axis=0)
    th = np.arctan2(d[:, 1], d[:, 0])
    dth = np.diff(th)
    dth = (dth + np.pi) % (2 * np.pi) - np.pi
    step = L / (len(r) - 1)
    k = dth / step
    return float(np.sqrt(np.mean(k * k))), float(np.mean(np.abs(k)))


CURV_WINDOW_PX = 100.0
CURV_STRIDE_PX = 50.0


def curvature_windowed(xy: np.ndarray, window_px: float = CURV_WINDOW_PX,
                       ds: float = CURV_DS_PX,
                       stride_px: float = CURV_STRIDE_PX) -> List[float]:
    """RMS curvature over fixed-length sliding windows (rad/px).

    Whole-path ``k_rms`` is biased by path length (short traces give noisier,
    systematically larger estimates), and GT traces are far shorter than
    generated bundles. Evaluating over a *fixed* arc-length window makes the
    statistic comparable regardless of how long the traced object is.
    """
    r = resample_uniform(xy, ds)
    if r is None or len(r) < 4:
        return []
    d = np.diff(r, axis=0)
    th = np.arctan2(d[:, 1], d[:, 0])
    dth = np.diff(th)
    dth = (dth + np.pi) % (2 * np.pi) - np.pi
    step = arc_length(xy) / (len(r) - 1)
    k = dth / step
    nwin = max(2, int(round(window_px / step)))
    if len(k) < nwin:
        return []
    stride = max(1, int(round(stride_px / step)))
    return [float(np.sqrt(np.mean(k[i:i + nwin] ** 2)))
            for i in range(0, len(k) - nwin + 1, stride)]


def mean_orientation(xy: np.ndarray) -> float:
    """Undirected chord orientation folded to [-pi/2, pi/2)."""
    v = xy[-1] - xy[0]
    a = math.atan2(float(v[1]), float(v[0]))
    if a >= np.pi / 2:
        a -= np.pi
    if a < -np.pi / 2:
        a += np.pi
    return a


# =========================================================================== #
# Endpoint classification and topology
# =========================================================================== #

def classify_endpoint(sample: Sample, inst: Instance, which: int,
                      edge_band: float = EDGE_BAND_PX,
                      touch_radius: int = TOUCH_RADIUS_PX) -> str:
    """Return 'edge', 'touch' or 'free' for one endpoint of one instance."""
    H, W = sample.shape_hw
    pt = inst.xy[0] if which == 0 else inst.xy[-1]
    x, y = float(pt[0]), float(pt[1])
    if x <= edge_band or y <= edge_band or x >= W - 1 - edge_band or y >= H - 1 - edge_band:
        return "edge"

    xi, yi = int(round(x)), int(round(y))
    r = int(touch_radius)
    y0, y1 = max(0, yi - r), min(H, yi + r + 1)
    x0, x1 = max(0, xi - r), min(W, xi + r + 1)

    cov_win = sample.cov_count[y0:y1, x0:x1].astype(np.int16)
    own_win = sample.instance_mask(inst.id, (y0, y1, x0, x1)).astype(np.int16)
    return "touch" if int((cov_win - own_win).max()) > 0 else "free"


def endpoint_fractions(sample: Sample) -> Dict[str, float]:
    """Fractions of instance ends classified as 'edge', 'touch' or 'free' (keys end_*_frac), plus n_endpoints."""
    counts = {"edge": 0, "touch": 0, "free": 0}
    for inst in sample.instances:
        for which in (0, 1):
            counts[classify_endpoint(sample, inst, which)] += 1
    total = max(1, sum(counts.values()))
    out = {f"end_{k}_frac": v / total for k, v in counts.items()}
    out["n_endpoints"] = total
    return out


def _adjacency_pairs(flat: np.ndarray) -> np.ndarray:
    """Unique touching label pairs via 8-neighbour shifts (from cnt_descriptors)."""
    H, W = flat.shape
    pairs = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            ylen, xlen = H - abs(dy), W - abs(dx)
            y0a, x0a = max(0, dy), max(0, dx)
            y0b, x0b = max(0, -dy), max(0, -dx)
            a = flat[y0a:y0a + ylen, x0a:x0a + xlen]
            b = flat[y0b:y0b + ylen, x0b:x0b + xlen]
            m = (a != 0) & (b != 0) & (a != b)
            if not np.any(m):
                continue
            pa, pb = a[m].astype(np.int64), b[m].astype(np.int64)
            pairs.append(np.stack([np.minimum(pa, pb), np.maximum(pa, pb)], 1))
    if not pairs:
        return np.empty((0, 2), np.int64)
    return np.unique(np.concatenate(pairs, 0), axis=0)


def coordination_and_contacts(sample: Sample) -> Tuple[Dict[int, int], List[float]]:
    """Coordination number per instance and contact angles (deg, acute)."""
    flat = sample.flat_labels
    pairs = _adjacency_pairs(flat)

    # frontier length per pair, cheaply, from the shift masks
    counts: Dict[Tuple[int, int], int] = {}
    H, W = flat.shape
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            ylen, xlen = H - abs(dy), W - abs(dx)
            y0a, x0a = max(0, dy), max(0, dx)
            y0b, x0b = max(0, -dy), max(0, -dx)
            a = flat[y0a:y0a + ylen, x0a:x0a + xlen]
            b = flat[y0b:y0b + ylen, x0b:x0b + xlen]
            m = (a != 0) & (b != 0) & (a != b)
            if not np.any(m):
                continue
            pa, pb = a[m].astype(np.int64), b[m].astype(np.int64)
            key = np.stack([np.minimum(pa, pb), np.maximum(pa, pb)], 1)
            uq, cnt = np.unique(key, axis=0, return_counts=True)
            for (i, j), c in zip(uq, cnt):
                counts[(int(i), int(j))] = counts.get((int(i), int(j)), 0) + int(c)

    theta = {int(i.id): mean_orientation(i.xy) for i in sample.instances}
    degree: Dict[int, int] = {int(i.id): 0 for i in sample.instances}
    angles: List[float] = []

    for (i, j) in map(tuple, pairs):
        i, j = int(i), int(j)
        if counts.get((i, j), 0) < CONTACT_MIN_FRONTIER_PX:
            continue
        if i in degree:
            degree[i] += 1
        if j in degree:
            degree[j] += 1
        if i in theta and j in theta:
            d = abs(theta[i] - theta[j])
            d = min(d, np.pi - d)
            angles.append(float(np.degrees(d)))
    return degree, angles


# =========================================================================== #
# Crossing decomposition
# =========================================================================== #

def split_at_crossings(sample: Sample, min_seg_px: float = 10.0,
                       resample_ds: float = 2.0) -> Sample:
    """Cut every instance where another instance covers it.

    A human annotator generally stops tracing a filament where it disappears
    under another one and restarts on the far side, so raw GT "filaments" are
    inter-crossing segments rather than whole bundles. The generator instead
    draws whole bundles. Applying this decomposition to both sides makes the
    length / coordination comparison independent of that convention.
    """
    H, W = sample.shape_hw
    out: List[Instance] = []
    next_id = 1

    for inst in sample.instances:
        r = resample_uniform(inst.xy, resample_ds)
        if r is None:
            r = inst.xy
        own = sample.instance_mask(inst.id)
        xi = np.clip(np.round(r[:, 0]).astype(int), 0, W - 1)
        yi = np.clip(np.round(r[:, 1]).astype(int), 0, H - 1)
        covered_by_other = (sample.cov_count[yi, xi].astype(np.int16)
                            - own[yi, xi].astype(np.int16)) > 0

        start = None
        for t in range(len(r)):
            if not covered_by_other[t]:
                if start is None:
                    start = t
            else:
                if start is not None and t - start >= 2:
                    seg = r[start:t]
                    if arc_length(seg) >= min_seg_px:
                        out.append(Instance(next_id, seg, inst.width_px)); next_id += 1
                start = None
        if start is not None and len(r) - start >= 2:
            seg = r[start:]
            if arc_length(seg) >= min_seg_px:
                out.append(Instance(next_id, seg, inst.width_px)); next_id += 1

    return Sample(name=sample.name + "_split", shape_hw=sample.shape_hw,
                  instances=out, flat_labels=sample.flat_labels,
                  cov_count=sample.cov_count)


# =========================================================================== #
# Sample -> descriptor table
# =========================================================================== #

METRICS = ["width_px", "arc_len_px", "chord_px", "tortuosity",
           "k_rms", "k_rms_win", "coordination"]


def describe(sample: Sample, with_topology: bool = True) -> Dict[str, object]:
    """Descriptor bundle for one Sample.

    Returns a dict with `network` (coverage, stack ratio, endpoint fractions, ...), `instances`
    (per-fibre width, arc length, tortuosity, curvature, orientation, coordination),
    `contact_angles_deg` and `k_rms_windows`. Topology is skipped if `with_topology` is False.
    """
    rows: List[Dict[str, float]] = []
    degree: Dict[int, int] = {}
    angles: List[float] = []
    if with_topology:
        degree, angles = coordination_and_contacts(sample)

    windowed: List[float] = []
    for inst in sample.instances:
        L = arc_length(inst.xy)
        ch = chord_length(inst.xy)
        k_rms, k_abs = curvature_stats(inst.xy)
        kw = curvature_windowed(inst.xy)
        windowed.extend(kw)
        rows.append(dict(
            id=int(inst.id),
            width_px=float(inst.width_px),
            arc_len_px=L,
            chord_px=ch,
            tortuosity=float(L / ch) if ch > 1e-6 else float("nan"),
            k_rms=k_rms,
            k_abs=k_abs,
            k_rms_win=float(np.mean(kw)) if kw else float("nan"),
            n_windows=len(kw),
            orientation_rad=mean_orientation(inst.xy),
            coordination=float(degree.get(int(inst.id), 0)),
        ))

    fg = sample.foreground
    cov = float(fg.mean())
    stack = float(sample.cov_count.sum() / max(1, fg.sum()))

    net = dict(
        name=sample.name,
        shape_hw=list(sample.shape_hw),
        n_instances=len(sample.instances),
        coverage_fraction=cov,
        empty_fraction=1.0 - cov,
        stack_ratio=stack,
        max_stack=int(sample.cov_count.max()),
        total_centerline_px=float(sum(r["arc_len_px"] for r in rows)),
    )
    net.update(endpoint_fractions(sample))
    if angles:
        net["contact_angle_deg_median"] = float(np.median(angles))
    return dict(network=net, instances=rows, contact_angles_deg=angles,
                k_rms_windows=windowed)


def pool(descs: Sequence[Dict[str, object]], metric: str) -> np.ndarray:
    """Concatenate the finite values of `metric` over the instances of several descriptor dicts."""
    vals: List[float] = []
    for d in descs:
        vals.extend(float(r[metric]) for r in d["instances"])  # type: ignore[index]
    a = np.asarray(vals, float)
    return a[np.isfinite(a)]


# =========================================================================== #
# Statistical comparison
# =========================================================================== #

def compare_distributions(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    """KS + Wasserstein between two samples. ``a`` is the reference (GT)."""
    from scipy import stats

    a = np.asarray(a, float); a = a[np.isfinite(a)]
    b = np.asarray(b, float); b = b[np.isfinite(b)]
    if a.size < 2 or b.size < 2:
        return dict(n_ref=a.size, n_test=b.size, ks=float("nan"), ks_p=float("nan"),
                    wasserstein=float("nan"), wasserstein_norm=float("nan"),
                    ref_median=float("nan"), test_median=float("nan"))
    ks = stats.ks_2samp(a, b)
    w = float(stats.wasserstein_distance(a, b))
    scale = float(np.median(np.abs(a - np.median(a)))) * 1.4826
    if scale <= 1e-9:
        scale = float(np.std(a)) or 1.0
    return dict(
        n_ref=int(a.size), n_test=int(b.size),
        ref_median=float(np.median(a)), test_median=float(np.median(b)),
        ref_mean=float(a.mean()), test_mean=float(b.mean()),
        ks=float(ks.statistic), ks_p=float(ks.pvalue),
        wasserstein=w, wasserstein_norm=w / scale,
    )


def width_curvature_coupling(desc: Dict[str, object]) -> Dict[str, float]:
    """Does curvature fall with width, controlling for length?

    Bending stiffness scales steeply with bundle width, so thicker bundles
    should be measurably straighter. Reported as Spearman rho and a
    length-partialled rho, plus per-quartile median curvature.
    """
    from scipy import stats

    key = "k_rms_win"
    rows = [r for r in desc["instances"]  # type: ignore[index]
            if np.isfinite(r.get(key, np.nan)) and np.isfinite(r["width_px"])]
    if len(rows) < 20:   # fall back to whole-path curvature for short-trace sets
        key = "k_rms"
        rows = [r for r in desc["instances"]  # type: ignore[index]
                if np.isfinite(r["k_rms"]) and np.isfinite(r["width_px"])]
    if len(rows) < 20:
        return {}
    w = np.array([r["width_px"] for r in rows])
    k = np.array([r[key] for r in rows])
    L = np.array([r["arc_len_px"] for r in rows])

    rho_wk = stats.spearmanr(w, k)
    rho_wL = stats.spearmanr(w, L)
    rho_Lk = stats.spearmanr(L, k)
    denom = math.sqrt(max(1e-12, (1 - rho_wL.statistic ** 2) * (1 - rho_Lk.statistic ** 2)))
    partial = (rho_wk.statistic - rho_wL.statistic * rho_Lk.statistic) / denom

    out = dict(
        n=len(rows), curvature_metric=key,
        spearman_width_krms=float(rho_wk.statistic),
        spearman_width_krms_p=float(rho_wk.pvalue),
        spearman_width_krms_partial_len=float(partial),
        spearman_len_krms=float(rho_Lk.statistic),
    )
    qs = np.quantile(w, [0.0, 0.25, 0.5, 0.75, 1.0])
    for qi, (lo, hi) in enumerate(zip(qs[:-1], qs[1:])):
        sel = (w >= lo) & (w <= hi)
        if sel.sum() >= 5:
            out[f"q{qi + 1}_width_range"] = [float(lo), float(hi)]
            out[f"q{qi + 1}_median_krms"] = float(np.median(k[sel]))
            out[f"q{qi + 1}_median_len"] = float(np.median(L[sel]))
    # log-log slope of k_rms vs width (the stiffness exponent proxy)
    good = (w > 0) & (k > 0)
    if good.sum() >= 20:
        sl, ic = np.polyfit(np.log(w[good]), np.log(k[good]), 1)
        out["loglog_slope_krms_vs_width"] = float(sl)
    return out


# =========================================================================== #
# npz emitter for tools/calibration/cnt_descriptors.py
# =========================================================================== #

def emit_descriptor_npz(sample: Sample, out_path: str | Path) -> Path:
    """Write the instance_id/fg/boundary/centerline/thickness/orient bundle."""
    from skimage.morphology import skeletonize

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    iid = sample.flat_labels.astype(np.uint16)
    fg = (sample.cov_count > 0).astype(np.uint8) * 255

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    boundary = cv2.morphologyEx(fg, cv2.MORPH_GRADIENT, k)

    skel = skeletonize((fg > 0)).astype(np.float32)
    centerline = np.clip(cv2.GaussianBlur(skel, (0, 0), 1.0), 0.0, 1.0)

    dt = cv2.distanceTransform((fg > 0).astype(np.uint8), cv2.DIST_L2, 3).astype(np.float32)
    norm = float(np.percentile(dt[dt > 0], 95)) if (dt > 0).any() else 1.0
    thickness = (dt / (norm + 1e-6)) * (dt > 0)

    dts = cv2.GaussianBlur(dt, (0, 0), 1.0)
    gx = cv2.Sobel(dts, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(dts, cv2.CV_32F, 0, 1, ksize=3)
    tx, ty = -gy, gx
    mag = np.sqrt(tx * tx + ty * ty) + 1e-8
    orient = np.zeros((*fg.shape, 2), np.float32)
    in_fg = fg > 0
    orient[..., 0] = (tx / mag) * in_fg
    orient[..., 1] = (ty / mag) * in_fg

    np.savez_compressed(out_path, instance_id=iid, fg=(fg > 0).astype(np.uint8),
                        boundary=boundary.astype(np.uint8), centerline=centerline,
                        thickness=thickness.astype(np.float32), orient=orient)
    return out_path


# =========================================================================== #
# Report
# =========================================================================== #

def merge_descs(descs: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Pool several annotations into one descriptor set."""
    if len(descs) == 1:
        return descs[0]
    out = dict(network=dict(descs[0]["network"]),
               instances=[r for d in descs for r in d["instances"]],
               contact_angles_deg=[a for d in descs for a in d.get("contact_angles_deg", [])],
               k_rms_windows=[k for d in descs for k in d.get("k_rms_windows", [])])
    for key in ("coverage_fraction", "stack_ratio", "end_edge_frac",
                "end_touch_frac", "end_free_frac", "n_instances"):
        out["network"][key] = float(np.mean([float(d["network"][key]) for d in descs]))
    out["network"]["name"] = "+".join(str(d["network"]["name"]) for d in descs)
    return out


def build_report(gt_desc: Dict[str, object], syn_descs: List[Dict[str, object]],
                 label: str) -> Dict[str, object]:
    """Compare the pooled ground-truth distributions with the synthetic ones (KS and Wasserstein per metric, network-level errors); returns the report dict."""
    metrics_report = {}
    for m in METRICS:
        ref = pool([gt_desc], m)
        test = pool(syn_descs, m)
        metrics_report[m] = compare_distributions(ref, test)

    # pooled fixed-window curvature: length-independent, best-powered curvature test
    metrics_report["k_rms_window"] = compare_distributions(
        np.asarray(gt_desc.get("k_rms_windows", []), float),
        np.concatenate([np.asarray(d.get("k_rms_windows", []), float) for d in syn_descs])
        if syn_descs else np.array([]))

    gt_net = gt_desc["network"]              # type: ignore[index]
    syn_nets = [d["network"] for d in syn_descs]

    def agg(key: str) -> Dict[str, float]:
        vals = np.array([float(n[key]) for n in syn_nets], float)  # type: ignore[index]
        return dict(gt=float(gt_net[key]), syn_mean=float(vals.mean()),  # type: ignore[index]
                    syn_std=float(vals.std()),
                    abs_err=abs(float(vals.mean()) - float(gt_net[key])))  # type: ignore[index]

    network_report = {k: agg(k) for k in
                      ["coverage_fraction", "stack_ratio",
                       "end_edge_frac", "end_touch_frac", "end_free_frac"]}
    network_report["n_instances"] = dict(
        gt=float(gt_net["n_instances"]),                      # type: ignore[index]
        syn_mean=float(np.mean([n["n_instances"] for n in syn_nets])),  # type: ignore[index]
        syn_std=float(np.std([n["n_instances"] for n in syn_nets])),    # type: ignore[index]
        abs_err=float("nan"))

    return dict(
        label=label,
        metrics=metrics_report,
        network=network_report,
        width_curvature_gt=width_curvature_coupling(gt_desc),
        width_curvature_syn=width_curvature_coupling(
            dict(instances=[r for d in syn_descs for r in d["instances"]])),  # type: ignore[index]
        gt_network_raw=gt_net,
        syn_networks_raw=syn_nets,
    )


def print_report(rep: Dict[str, object]) -> None:
    """Print the report from build_report as aligned text tables."""
    print(f"\n=== {rep['label']} ===")
    print(f"{'metric':<14}{'GT med':>10}{'SYN med':>10}{'KS':>8}{'KS p':>10}"
          f"{'EMD':>10}{'EMD/MAD':>9}")
    for m, s in rep["metrics"].items():                       # type: ignore[index]
        print(f"{m:<14}{s['ref_median']:>10.3f}{s['test_median']:>10.3f}"
              f"{s['ks']:>8.3f}{s['ks_p']:>10.2e}{s['wasserstein']:>10.3f}"
              f"{s['wasserstein_norm']:>9.2f}")
    print(f"\n{'network':<22}{'GT':>10}{'SYN mean':>10}{'SYN std':>10}{'|err|':>10}")
    for k, s in rep["network"].items():                       # type: ignore[index]
        print(f"{k:<22}{s['gt']:>10.3f}{s['syn_mean']:>10.3f}"
              f"{s['syn_std']:>10.3f}{s['abs_err']:>10.3f}")
    wc = rep.get("width_curvature_gt") or {}
    if wc:
        print("\nwidth -> curvature coupling (GT):")
        print(f"  spearman(width, k_rms)          = {wc['spearman_width_krms']:+.3f} "
              f"(p={wc['spearman_width_krms_p']:.3g}, n={wc['n']})")
        print(f"  partialled on length            = {wc['spearman_width_krms_partial_len']:+.3f}")
        print(f"  log-log slope k_rms ~ width^s   = {wc.get('loglog_slope_krms_vs_width', float('nan')):+.3f}")
        for q in (1, 2, 3, 4):
            if f"q{q}_median_krms" in wc:
                lo, hi = wc[f"q{q}_width_range"]
                print(f"  width q{q} [{lo:5.1f},{hi:5.1f}] median k_rms = "
                      f"{wc[f'q{q}_median_krms']:.5f} rad/px "
                      f"({np.degrees(wc[f'q{q}_median_krms']):.3f} deg/px)")
    wcs = rep.get("width_curvature_syn") or {}
    if wcs:
        print("\nwidth -> curvature coupling (SYN):")
        print(f"  spearman(width, k_rms)          = {wcs['spearman_width_krms']:+.3f} "
              f"(p={wcs['spearman_width_krms_p']:.3g}, n={wcs['n']})")
        print(f"  log-log slope k_rms ~ width^s   = {wcs.get('loglog_slope_krms_vs_width', float('nan')):+.3f}")


def save_plots(gt_desc: Dict[str, object], syn_descs: List[Dict[str, object]],
               out_png: str | Path, label: str) -> None:
    """Save the distribution comparison figure (ground truth versus synthetic) to `out_png`."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    specs = [
        ("width_px", "bundle width (px)", None),
        ("arc_len_px", "arc length (px)", (0, 800)),
        ("tortuosity", "tortuosity (arc/chord)", (1.0, 1.3)),
        ("k_rms", "RMS curvature (rad/px)", (0, 0.03)),
        ("coordination", "coordination number", None),
        ("orientation_rad", "orientation (rad)", (-np.pi / 2, np.pi / 2)),
    ]
    fig, axs = plt.subplots(2, 3, figsize=(16, 8), constrained_layout=True)
    for ax, (m, xlabel, rng) in zip(axs.ravel(), specs):
        a = pool([gt_desc], m)
        b = pool(syn_descs, m)
        if a.size == 0 or b.size == 0:
            ax.axis("off")
            continue
        lo = rng[0] if rng else float(min(a.min(), b.min()))
        hi = rng[1] if rng else float(np.percentile(np.concatenate([a, b]), 99))
        bins = np.linspace(lo, hi, 40)
        ax.hist(a, bins=bins, density=True, alpha=0.55, label=f"manual GT (n={a.size})")
        ax.hist(b, bins=bins, density=True, alpha=0.55, label=f"synthetic (n={b.size})")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("density")
        ax.legend(fontsize=8)
    fig.suptitle(label)
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def write_instance_csv(descs: Sequence[Dict[str, object]], out_csv: str | Path) -> None:
    """Write one CSV row per instance of the descriptor dicts (source, id, width_px, arc_len_px, ..., coordination)."""
    import csv
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = ["source", "id", "width_px", "arc_len_px", "chord_px", "tortuosity",
              "k_rms", "k_abs", "orientation_rad", "coordination"]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for d in descs:
            src = d["network"]["name"]                        # type: ignore[index]
            for r in d["instances"]:                          # type: ignore[index]
                row = {k: r.get(k) for k in fields if k != "source"}
                row["source"] = src
                w.writerow(row)


# =========================================================================== #
# CLI
# =========================================================================== #

# Both manually annotated 1.66 um images. Calibration targets should be pooled
# over all of them; the KS distance BETWEEN them is the irreducible floor.
DEFAULT_GT = [
    REPO_ROOT / "Datasets/processed/annotations/B58-B3-S2_100_Electron_TLD_Custom_1.66_um__manual",
    REPO_ROOT / "Datasets/processed/annotations/B58-B3-S2_110_Electron_TLD_Custom_1.66um_manual",
]


def main() -> None:
    """Describe the manual annotation(s) and, with --syn, compare a generated mask set against them.

    Writes report.json, distributions.png and the instance CSVs when --out is given.
    """
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", nargs="+", default=[str(d) for d in DEFAULT_GT],
                    help="Manual annotation folder(s). Pass several to pool them: "
                         "calibrating to one image overfits it, and the KS distance "
                         "BETWEEN annotations is the floor any synthetic set can "
                         "meaningfully reach.")
    ap.add_argument("--syn", default=None,
                    help="Generated mask root (must contain instances/)")
    ap.add_argument("--syn-limit", type=int, default=12,
                    help="Max synthetic images to analyse")
    ap.add_argument("--out", default=None, help="Report output folder")
    ap.add_argument("--label", default=None, help="Report label")
    ap.add_argument("--emit-npz", default=None,
                    help="Also write a cnt_descriptors-compatible npz for the GT here")
    ap.add_argument("--split-at-crossings", action="store_true",
                    help="Cut both GT and synthetic instances at crossings before "
                         "measuring, so lengths do not depend on tracing convention")
    args = ap.parse_args()

    gt_samples = []
    for d in args.gt:
        g = load_manual_gt(d)
        print(f"[gt ] {g.name}: {len(g.instances)} instances, shape {g.shape_hw}")
        if args.split_at_crossings:
            g = split_at_crossings(g)
            print(f"[gt ] split at crossings -> {len(g.instances)} segments")
        gt_samples.append(g)
    gt_descs = [describe(g) for g in gt_samples]
    gt_desc = merge_descs(gt_descs)
    gt = gt_samples[0]
    if len(gt_descs) > 1:
        from scipy import stats as _st
        print(f"[gt ] pooled {len(gt_descs)} annotations -> {len(gt_desc['instances'])} instances")
        for m in ("width_px", "arc_len_px", "coordination"):
            a, b = pool([gt_descs[0]], m), pool([gt_descs[1]], m)
            print(f"       GT-vs-GT floor  KS({m:<12}) = {_st.ks_2samp(a, b).statistic:.3f}")

    if args.emit_npz:
        p = emit_descriptor_npz(gt, args.emit_npz)
        print(f"[gt ] cnt_descriptors npz -> {p}")

    if not args.syn:
        print(json.dumps(gt_desc["network"], indent=2))
        return

    syn = load_synthetic_dir(args.syn, limit=args.syn_limit)
    print(f"[syn] {len(syn)} images from {args.syn}")
    if args.split_at_crossings:
        syn = [split_at_crossings(s) for s in syn]
        print(f"[syn] split at crossings -> {np.mean([len(s.instances) for s in syn]):.0f} segments/image")
    syn_descs = [describe(s) for s in syn]

    label = args.label or f"GT vs {Path(args.syn).name}"
    rep = build_report(gt_desc, syn_descs, label)
    print_report(rep)

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(json.dumps(rep, indent=2, default=float))
        save_plots(gt_desc, syn_descs, out / "distributions.png", label)
        write_instance_csv([gt_desc], out / "instances_gt.csv")
        write_instance_csv(syn_descs, out / "instances_syn.csv")
        print(f"\n[out] {out}")


if __name__ == "__main__":
    main()
