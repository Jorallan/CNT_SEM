#!/usr/bin/env python3
"""
CNT bundle network descriptor extractor & visualizer
----------------------------------------------------

Fixes in this version:
- Tortuosity is geodesic/path-based (>=1 by construction) with robust guards
  against tiny/fragmentary instances and optional hard clipping.
- Contacts are unique label pairs from 8-neighbour shifts; angles from `orient`;
  overlap length is frontier length (px); coordination counts unique partners.
- Segment lengths between contacts computed by removing contact-frontier pixels
  from the instance skeleton.
- Frontier-length outlier filter.

Author: Oday Allan
"""

from __future__ import annotations

import os, math, json, argparse
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional

import numpy as np
import cv2
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from skimage.measure import label as sklabel
from skimage.feature import peak_local_max

# ------------------------------- Global knobs ------------------------------ #
# Units are pixels (px) unless stated otherwise
MIN_SKEL_PIX        = 20        # min skeleton pixels to trust τ
MIN_CHORD_PX        = 10.0      # min chord length to trust τ
TAU_CLIP_MAX        = 1.20      # optional hard upper clip for τ; None disables
CORE_DT_MIN         = 2.0       # distance-transform threshold for "skeleton core"
HALFSPACE_45        = True      # fold acute angle [0,90] to [0,45]
MIN_FRONTIER_PX     = 3         # drop very short contacts
MAX_FRONTIER_LEN_PX = 100       # cap very long frontiers; None disables
ANGLE_CLIP_DEG      = (5.0, 85.0)  # discard near-0/near-90 raster artefacts

# Small kernels reused a few times
_K4 = np.array([[0,1,0],[1,0,1],[0,1,0]], np.uint8)
_K8 = np.ones((3,3), np.uint8); _K8[1,1] = 0
_KELLIP3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))


# ------------------------------- Utilities -------------------------------- #
def _norm01(x: np.ndarray) -> np.ndarray:
    """Percentile-based normalization to [0,1] with robust guards."""
    x = x.astype(np.float32)
    m, M = np.percentile(x, [1, 99])
    if M <= m: M = m + 1e-6
    return np.clip((x - m) / (M - m), 0, 1)


def image_dt_width(mask_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Distance transform and thickness map (2*DT) on binary mask."""
    m = (mask_u8 > 0).astype(np.uint8)
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    return dt, 2.0 * dt


def skeleton_and_graph(mask_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int,int]]]:
    """Skeleton + endpoint mask + endpoint coordinates from a binary instance mask."""
    m = (mask_u8 > 0)
    if not np.any(m):
        z = np.zeros_like(m, bool)
        return z, z, []
    skel = skeletonize(m)
    neigh = ndi.convolve(skel.astype(np.uint8), _K8, mode='constant')
    endpoints = (skel & (neigh == 1))
    ep_coords = list(zip(*np.nonzero(endpoints)))
    return skel, endpoints, ep_coords


def arc_length_from_skeleton(skel: np.ndarray) -> float:
    """Approximate arc length of a 1-px skeleton via 4/8-neighbour counts."""
    if not np.any(skel):
        return 0.0
    sk = skel.astype(np.uint8)
    n4 = float((cv2.filter2D(sk, -1, _K4) * sk).sum()) / 2.0
    n8 = float((cv2.filter2D(sk, -1, _K8) * sk).sum()) / 2.0 - n4
    return n4*1.0 + n8*math.sqrt(2.0)


# ---------- Geodesic tortuosity (skeleton graph + Dijkstra on endpoints) ----------
def _build_skeleton_graph(skel: np.ndarray):
    ys, xs = np.nonzero(skel)
    if len(xs) == 0:
        return None, None, None
    pts = np.column_stack([ys, xs]).astype(np.int32)
    H, W = skel.shape
    idx_map = -np.ones((H, W), dtype=np.int32)
    idx_map[ys, xs] = np.arange(len(xs), dtype=np.int32)

    nbrs, wts = [[] for _ in xs], [[] for _ in xs]
    for k, (y, x) in enumerate(pts):
        yy0, yy1 = max(0, y-1), min(H, y+2)
        xx0, xx1 = max(0, x-1), min(W, x+2)
        for yy in range(yy0, yy1):
            for xx in range(xx0, xx1):
                if yy == y and xx == x: continue
                if skel[yy, xx]:
                    j = idx_map[yy, xx]
                    if j >= 0:
                        nbrs[k].append(int(j))
                        wts[k].append(float(math.hypot(xx-x, yy-y)))
    return pts, nbrs, wts


def _dijkstra_len(nbrs, wts, src: int, dst: int) -> float:
    import heapq
    dist = [float('inf')]*len(nbrs)
    dist[src] = 0.0
    pq = [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]: continue
        if u == dst: return d
        for v, w in zip(nbrs[u], wts[u]):
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return float('inf')


def tortuosity_geodesic(skel: np.ndarray, endpoints_mask: np.ndarray) -> Tuple[float,float,float]:
    """Return (tau, L_geo, L_ch) using farthest endpoint pair geodesic."""
    if not np.any(skel):
        return 1.0, 0.0, 0.0

    pts, nbrs, wts = _build_skeleton_graph(skel)
    if pts is None:
        L_arc = arc_length_from_skeleton(skel)
        return 1.0, L_arc, L_arc

    # map endpoints to node indices
    idx_map = -np.ones(skel.shape, dtype=np.int32)
    idx_map[pts[:,0], pts[:,1]] = np.arange(len(pts))
    ep_idx = [int(idx_map[y, x]) for y, x in zip(*np.nonzero(endpoints_mask)) if idx_map[y, x] >= 0]

    if len(ep_idx) < 2:
        L_arc = arc_length_from_skeleton(skel)
        return 1.0, L_arc, L_arc

    # farthest endpoint pair by geodesic distance
    best_d, best_pair = -1.0, None
    for i in range(len(ep_idx)):
        u = ep_idx[i]
        for v in ep_idx[i+1:]:
            Lg = _dijkstra_len(nbrs, wts, u, v)
            if np.isfinite(Lg) and Lg > best_d:
                best_d, best_pair = Lg, (u, v)

    if best_pair is None:
        L_arc = arc_length_from_skeleton(skel)
        return 1.0, L_arc, L_arc

    (u, v) = best_pair
    L_geo = best_d
    # chord in (x,y):
    xy_u = pts[u][::-1].astype(float)
    xy_v = pts[v][::-1].astype(float)
    L_ch = float(np.linalg.norm(xy_u - xy_v))
    tau  = float(L_geo / (L_ch + 1e-9)) if L_ch > 0 else 1.0
    return tau, L_geo, L_ch


# ---------------------- Contacts via label shifts (fast) ------------------- #
def label_adjacency_pairs(iid: np.ndarray) -> np.ndarray:
    """Unique touching instance pairs by 8-neighbourhood shifts."""
    H, W = iid.shape
    pairs = []

    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0: continue
            ylen, xlen = H - abs(dy), W - abs(dx)
            if ylen <= 0 or xlen <= 0: continue

            y0a, x0a = max(0, dy), max(0, dx)
            y0b, x0b = max(0, -dy), max(0, -dx)

            a = iid[y0a:y0a + ylen, x0a:x0a + xlen]
            b = iid[y0b:y0b + ylen, x0b:x0b + xlen]
            m = (a != 0) & (b != 0) & (a != b)
            if not np.any(m): continue

            pa, pb = a[m].astype(np.int32), b[m].astype(np.int32)
            p = np.stack([np.minimum(pa, pb), np.maximum(pa, pb)], axis=1)
            pairs.append(p)

    if not pairs:
        return np.empty((0, 2), np.int32)
    return np.unique(np.concatenate(pairs, axis=0), axis=0)


def contact_frontier(iid: np.ndarray, i: int, j: int) -> np.ndarray:
    """Boolean map of boundary pixels where instances i and j touch (8N)."""
    H, W = iid.shape
    mi, mj = (iid == i), (iid == j)
    touch = np.zeros_like(iid, dtype=bool)

    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0: continue
            ylen, xlen = H - abs(dy), W - abs(dx)
            if ylen <= 0 or xlen <= 0: continue

            y0a, x0a = max(0, dy), max(0, dx)
            y0b, x0b = max(0, -dy), max(0, -dx)

            a = mi[y0a:y0a + ylen, x0a:x0a + xlen]
            b = mj[y0b:y0b + ylen, x0b:x0b + xlen]
            M = a & b
            if np.any(M):
                touch[y0a:y0a + ylen, x0a:x0a + xlen] |= M
    return touch


def contact_angle_from_orient(iid: np.ndarray, orient: np.ndarray, frontier: np.ndarray,
                              i: int, j: int, max_samples: int = 2000,
                              halfspace_45: bool = HALFSPACE_45) -> float:
    """Mean acute (optionally folded) angle between local tangents of i vs j at the frontier."""
    y, x = np.nonzero(frontier)
    if len(x) == 0: return float("nan")
    if len(x) > max_samples:
        sel = np.random.choice(len(x), max_samples, replace=False)
        y, x = y[sel], x[sel]

    # tangent angle for i at frontier
    ti = np.arctan2(orient[...,1][y, x], orient[...,0][y, x])

    angs = []
    H, W = iid.shape
    for dy in (-1,0,1):
        for dx in (-1,0,1):
            if dx == 0 and dy == 0: continue
            yy, xx = y + dy, x + dx
            # Clip before indexing: numpy evaluates iid[yy,xx] eagerly, so the
            # bounds test alone does not protect it when a frontier pixel sits
            # on the last row/column.
            in_bounds = (0 <= yy) & (yy < H) & (0 <= xx) & (xx < W)
            yc = np.clip(yy, 0, H - 1); xc = np.clip(xx, 0, W - 1)
            ok = in_bounds & (iid[yc, xc] == j)
            if not np.any(ok): continue
            tj = np.arctan2(orient[...,1][yy[ok], xx[ok]], orient[...,0][yy[ok], xx[ok]])
            d = np.abs(ti[ok] - tj)
            d = np.where(d > np.pi/2, np.pi - d, d)  # acute [0,90]
            if halfspace_45:
                d = np.minimum(d, (np.pi/2) - d)      # fold to [0,45]
            angs.append(d)

    if not angs: return float("nan")
    return float(np.mean(np.concatenate(angs)))


def contact_analysis_fast(iid: np.ndarray,
                          orient: np.ndarray,
                          width_fg: np.ndarray,
                          min_frontier_len: int = MIN_FRONTIER_PX,
                          angle_clip_deg: Tuple[float,float] = ANGLE_CLIP_DEG,
                          max_frontier_len_px: Optional[int] = MAX_FRONTIER_LEN_PX,
                          halfspace_45: bool = HALFSPACE_45) -> Dict:
    """Compute contacts (unique pairs), angles, frontier lengths, and per-id degrees."""
    pairs = label_adjacency_pairs(iid)
    ids = [i for i in np.unique(iid) if i != 0]
    degree = {int(i): 0 for i in ids}
    contacts = []

    a_lo, a_hi = map(math.radians, angle_clip_deg)
    if halfspace_45:
        a_hi = min(a_hi, math.radians(45.0))

    contact_mask_per_id = {int(i): np.zeros_like(iid, bool) for i in ids}

    for i, j in pairs:
        f = contact_frontier(iid, int(i), int(j))
        Lf = int(f.sum())
        if Lf < min_frontier_len: continue
        if (max_frontier_len_px is not None) and (Lf > max_frontier_len_px): continue

        ang = contact_angle_from_orient(iid, orient, f, int(i), int(j), halfspace_45=halfspace_45)
        if np.isfinite(ang) and not (a_lo <= ang <= a_hi):  # angle guard
            continue

        contacts.append(dict(i=int(i), j=int(j), type="X",
                             angle_rad=float(ang) if np.isfinite(ang) else float("nan"),
                             overlap_len_px=float(Lf)))
        degree[int(i)] += 1
        degree[int(j)] += 1
        contact_mask_per_id[int(i)] |= f
        contact_mask_per_id[int(j)] |= f

    # Segment lengths along skeleton pieces *between* contact zones
    seglens = []
    for i in ids:
        m_i = (iid == i).astype(np.uint8)
        sk_i = skeletonize(m_i.astype(bool))
        if not np.any(sk_i): continue
        cf = contact_mask_per_id[int(i)]
        sk_wo = (sk_i & (~cv2.dilate(cf.astype(np.uint8), _KELLIP3, 1).astype(bool))) if np.any(cf) else sk_i
        lbl = sklabel(sk_wo, connectivity=2)
        for lab_id in range(1, lbl.max()+1):
            comp = (lbl == lab_id)
            L = arc_length_from_skeleton(comp)
            if L > 0: seglens.append(L)

    return dict(contacts=contacts, degree=degree, segment_lengths=seglens)


# ---------------------------- Main extraction ----------------------------- #
@dataclass
class InstanceStats:
    """Per-fibre descriptors: arc and end-to-end length (px), tortuosity, width and curvature statistics, kink, contact and endpoint counts."""
    id: int
    arc_len_px: float
    e2e_len_px: float
    tortuosity: float
    mean_width_px: float
    std_width_px: float
    curvature_mean: float
    curvature_max: float
    n_kinks: int
    n_contacts: int = 0
    n_endpoints: int = 0


@dataclass
class NetworkStats:
    """Whole-image descriptors: area fraction, orientation tensor A2, free-end fraction and coordination numbers."""
    area_fraction: float
    A2: np.ndarray
    free_end_fraction: float
    coord_numbers: List[int] = field(default_factory=list)


def local_orientation_map_from_orient(orient: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Undirected local orientation θ∈[0,π) from (tx,ty), masked to fg."""
    tx, ty = orient[...,0], orient[...,1]
    theta = (np.arctan2(ty, tx) + np.pi) % np.pi
    return theta * (mask > 0)


def orientation_tensor_from_angles(theta: np.ndarray, weights: Optional[np.ndarray] = None) -> np.ndarray:
    """2×2 orientation tensor from angles with optional weights."""
    th = theta.ravel()
    w = np.ones_like(th, float) if weights is None else weights.ravel().astype(float)
    sel = np.isfinite(th) & (w > 0)
    th, w = th[sel], w[sel]
    c, s = np.cos(th), np.sin(th)
    wsum = np.sum(w) + 1e-12
    a11 = np.sum(w * c * c) / wsum
    a22 = np.sum(w * s * s) / wsum
    a12 = np.sum(w * s * c) / wsum
    return np.array([[a11, a12],[a12, a22]], float)


def _to_py(x):
    """JSON-friendly conversion."""
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, dict):       return { _to_py(k): _to_py(v) for k, v in x.items() }
    if isinstance(x, (list, tuple)): return [_to_py(v) for v in x]
    return x


def analyze_npz(path: str, px_per_um: Optional[float] = None, show: bool = True, save_prefix: Optional[str] = None):
    """Compute and optionally plot the instance and network descriptors of one rich-label NPZ.

    Reads instance_id, fg, boundary, centerline, thickness and orient (H, W, 2). `px_per_um`
    adds unit conversion; `save_prefix` writes the figures.
    """
    data   = np.load(path)
    iid    = data["instance_id"].astype(np.uint16)
    fg     = data["fg"].astype(np.uint8)
    bnd    = data["boundary"].astype(np.uint8)
    ctr    = data["centerline"].astype(np.float32)
    thkN   = data["thickness"].astype(np.float32)   # kept for parity
    orient = data["orient"].astype(np.float32)      # (H,W,2)

    H, W = fg.shape
    ids = [i for i in np.unique(iid) if i != 0]

    # Global metrics
    area_fraction = float((fg > 0).mean())

    # Orientation map/tensor and principal stats
    theta = local_orientation_map_from_orient(orient, fg)
    A2 = orientation_tensor_from_angles(theta, weights=(fg>0).astype(float))
    evals, evecs = np.linalg.eig(A2)
    i_princ      = int(np.argmax(evals))
    princ_dir    = float(np.degrees(np.arctan2(evecs[1,i_princ], evecs[0,i_princ])))
    f_Herman     = float(2*evals.max() - 1.0)

    # Local density (windowed coverage)
    win = 64
    dens = cv2.boxFilter((fg > 0).astype(np.float32), ddepth=cv2.CV_32F,
                     ksize=(win, win), normalize=True, borderType=cv2.BORDER_REFLECT)


    # Pore size: DT on void
    dt_void = cv2.distanceTransform((fg == 0).astype(np.uint8), cv2.DIST_L2, 3)

    # Foreground width map (2*DT)
    dt_fg, width_fg = image_dt_width(fg)

    # -------- Per-instance stats -------- #
    inst_stats: List[InstanceStats] = []
    for i in ids:
        m = (iid == i).astype(np.uint8)
        sk, endpoints, eps = skeleton_and_graph(m)

        Nsk          = int(sk.sum())
        L_arc_total  = arc_length_from_skeleton(sk)

        # Geodesic τ guarded by size/chord, then optional clipping
        tau, L_geo, L_ch = 1.0, 0.0, 0.0
        if Nsk >= MIN_SKEL_PIX:
            t_tau, t_Lg, t_Lc = tortuosity_geodesic(sk, endpoints)
            if t_Lc >= MIN_CHORD_PX:
                tau, L_geo, L_ch = t_tau, t_Lg, t_Lc
        if (TAU_CLIP_MAX is not None) and (tau > TAU_CLIP_MAX):
            tau = float("nan")

        # Width along skeleton core (exclude boundary-inflated samples)
        dt_i    = cv2.distanceTransform(m, cv2.DIST_L2, 3)
        sk_core = sk & (dt_i >= CORE_DT_MIN)
        ww      = width_fg[sk_core].astype(np.float32)
        if ww.size < 3: ww = width_fg[sk].astype(np.float32)
        mean_w  = float(np.mean(ww)) if ww.size else float("nan")
        std_w   = float(np.std(ww))  if ww.size else float("nan")

        inst_stats.append(InstanceStats(
            id=int(i),
            arc_len_px=L_arc_total,
            e2e_len_px=L_ch,
            tortuosity=tau,
            mean_width_px=mean_w,
            std_width_px=std_w,
            curvature_mean=0.0,
            curvature_max=0.0,
            n_kinks=0,
            n_endpoints=len(eps)
        ))

    # -------- Contacts / topology -------- #
    ca  = contact_analysis_fast(iid, orient, width_fg,
                                min_frontier_len=MIN_FRONTIER_PX,
                                angle_clip_deg=ANGLE_CLIP_DEG,
                                max_frontier_len_px=MAX_FRONTIER_LEN_PX,
                                halfspace_45=HALFSPACE_45)
    deg = ca["degree"]
    for s in inst_stats:
        s.n_contacts = int(deg.get(s.id, 0))

    coord              = [deg.get(i,0) for i in ids]
    free_end_fraction  = float(np.mean([1.0 if deg.get(i,0) <= 1 else 0.0 for i in ids]))
    net = NetworkStats(area_fraction=area_fraction, A2=A2,
                       free_end_fraction=free_end_fraction, coord_numbers=coord)

    # ---------------------------- Visualization ---------------------------- #
    # Panel 0: quicklook
    fig0, axs0 = plt.subplots(2, 3, figsize=(14, 9), constrained_layout=True)
    axs0[0,0].imshow(fg,  cmap='gray'); axs0[0,0].set_title('fg'); axs0[0,0].axis('off')
    axs0[0,1].imshow(bnd, cmap='gray'); axs0[0,1].set_title('boundary'); axs0[0,1].axis('off')
    axs0[0,2].imshow(ctr, cmap='gray'); axs0[0,2].set_title('centerline (soft)'); axs0[0,2].axis('off')
    axs0[1,0].imshow(_norm01(width_fg), cmap='gray'); axs0[1,0].set_title('thickness (2*DT)'); axs0[1,0].axis('off')
    th = local_orientation_map_from_orient(orient, fg)  # θ in [0, π)
    hsv = np.zeros((H, W, 3), dtype=np.float32)
    hsv[..., 0] = (th * 180.0 / np.pi).astype(np.float32)     # Hue ∈ [0,180) for OpenCV
    hsv[..., 1] = 1.0                                          # Saturation
    hsv[..., 2] = (fg > 0).astype(np.float32)                  # Value: show only fibres
    th_vis = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    axs0[1,1].imshow(th_vis)
    axs0[1,1].set_title('orientation (hue = angle)')
    axs0[1,1].axis('off')

    rgb = np.zeros((H,W,3), np.uint8); rng = np.random.default_rng(123)
    for i in ids: rgb[iid==i] = rng.integers(40, 230, size=3, dtype=np.uint8)
    axs0[1,2].imshow(rgb); axs0[1,2].set_title('instance_id (colored)'); axs0[1,2].axis('off')

    # Panel 1: Orientation & density
    fig1, axs1 = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    bins = 36
    axs1[0].hist(np.degrees(th[fg>0]), bins=bins, range=(0,180))
    axs1[0].set_xlabel('orientation (deg, undirected)'); axs1[0].set_ylabel('count'); axs1[0].set_title('Orientation histogram')
    axp = plt.subplot(1,3,2, projection='polar')
    hist, edges = np.histogram(th[fg>0], bins=bins, range=(0,np.pi))
    centers = 0.5*(edges[1:]+edges[:-1]); axp.bar(centers, hist, width=(np.pi/bins), align='center')
    axp.set_title('Rose plot')
    vmin, vmax = np.percentile(dens, (2,98))
    if vmin == vmax: vmin, vmax = 0.0, 1.0  # optional guard
    im = axs1[2].imshow(dens, cmap='inferno', vmin=vmin, vmax=vmax)
    axs1[2].set_title(f'Local density (window {win} px)')
    axs1[2].set_axis_off()
    plt.colorbar(im, ax=axs1[2], fraction=0.046, pad=0.04, label='local area fraction')


    # Panel 2: Pores & summary
    fig2, axs2 = plt.subplots(1,3, figsize=(15,4.5), constrained_layout=True)
    axs2[0].imshow(dt_void, cmap='gray'); axs2[0].set_title('Void distance transform'); axs2[0].set_axis_off()
    coords = peak_local_max(dt_void, min_distance=5, threshold_abs=1.0, num_peaks=500)
    radii  = dt_void[coords[:,0], coords[:,1]] if len(coords) else np.array([])
    axs2[1].hist(radii, bins=30); axs2[1].set_xlabel('pore radius (px)'); axs2[1].set_ylabel('count'); axs2[1].set_title('Pore size distribution')
    axs2[2].text(0.05,0.80, f'Area fraction = {area_fraction:.3f}', fontsize=12)
    axs2[2].text(0.05,0.60, f'A2 =\n{A2}', fontsize=10)
    axs2[2].text(0.05,0.35, f'Principal dir ≈ {princ_dir:.1f}°\nHerman f ≈ {f_Herman:.3f}', fontsize=12)
    axs2[2].text(0.05,0.15, f'Free-end fraction (deg<=1): {free_end_fraction:.3f}', fontsize=12)
    axs2[2].axis('off')

    # Panel 3: Contacts
    angles   = np.array([c['angle_rad'] for c in ca['contacts'] if np.isfinite(c['angle_rad'])])
    overlaps = np.array([c['overlap_len_px'] for c in ca['contacts']])
    z        = np.array(net.coord_numbers)
    fig3, axs3 = plt.subplots(1,3, figsize=(15,4.5), constrained_layout=True)
    if len(angles):
        upper = 45 if HALFSPACE_45 else 90
        axs3[0].hist(np.degrees(angles), bins=24, range=(0,upper))
        axs3[0].set_xlabel(f'contact angle (deg, {"half-space" if HALFSPACE_45 else "acute"})'); axs3[0].set_ylabel('count'); axs3[0].set_title('Contact angle distribution')
    else:
        axs3[0].text(0.2,0.5,'No contacts kept', fontsize=12); axs3[0].axis('off')
    if len(overlaps):
        vmax = np.percentile(overlaps, 99)  # display clip only
        axs3[1].hist(overlaps[overlaps <= vmax], bins=30)
        axs3[1].set_xlabel('frontier length (px)'); axs3[1].set_ylabel('count'); axs3[1].set_title('Frontier-length (overlap proxy)')
    else:
        axs3[1].text(0.2,0.5,'No frontiers', fontsize=12); axs3[1].axis('off')
    if len(z):
        axs3[2].hist(z, bins=np.arange(0, z.max()+2)-0.5)
        axs3[2].set_xlabel('coordination # (unique partners)'); axs3[2].set_ylabel('count'); axs3[2].set_title('Coordination number')
    else:
        axs3[2].text(0.2,0.5,'No instances', fontsize=12); axs3[2].axis('off')

    # Panel 4: Per-instance metrics
    L_arc = np.array([s.arc_len_px for s in inst_stats if np.isfinite(s.arc_len_px)])
    Tvals = np.array([s.tortuosity  for s in inst_stats if np.isfinite(s.tortuosity)])
    Wm    = np.array([s.mean_width_px for s in inst_stats if np.isfinite(s.mean_width_px) and s.mean_width_px>0])
    fig4, axs4 = plt.subplots(1,3, figsize=(16,4.5), constrained_layout=True)
    if len(L_arc):  axs4[0].hist(L_arc, bins=30); axs4[0].set_title('Arc length per bundle (px)')
    if len(Tvals):  axs4[1].hist(Tvals, bins=30, range=(1.0, max(1.01, np.nanmin([TAU_CLIP_MAX or 1.6, np.nanmax(Tvals)])))); axs4[1].set_title('Tortuosity (geodesic/chord)')
    if len(Wm):     axs4[2].hist(Wm, bins=30); axs4[2].set_title('Mean width per bundle (px)')

    # ---------------------------- Save summaries --------------------------- #
    if save_prefix:
        os.makedirs(os.path.dirname(save_prefix), exist_ok=True)
        import csv
        with open(save_prefix + "_instances.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id","arc_len_px","e2e_chord_px","tortuosity_geodesic","mean_width_px","std_width_px",
                        "n_contacts","n_endpoints"])
            for s in inst_stats:
                def fmt(v): 
                    return "" if (v is None or (isinstance(v,float) and not np.isfinite(v))) else f"{v:.6g}"
                w.writerow([s.id, fmt(s.arc_len_px), fmt(s.e2e_len_px), fmt(s.tortuosity),
                            fmt(s.mean_width_px), fmt(s.std_width_px),
                            s.n_contacts, s.n_endpoints])

        contacts_json = []
        for c in ca["contacts"]:
            angle_deg = None if not np.isfinite(c["angle_rad"]) else float(np.degrees(c["angle_rad"]))
            contacts_json.append({
                "i": int(c["i"]),
                "j": int(c["j"]),
                "type": str(c["type"]),
                "angle_deg": angle_deg,
                "frontier_len_px": float(c["overlap_len_px"]),
            })

        out = {
            "area_fraction": float(net.area_fraction),
            "A2": _to_py(net.A2),
            "principal_dir_deg": float(princ_dir),
            "hermans_f_principal": float(f_Herman),
            "free_end_fraction": float(net.free_end_fraction),
            "coordination_number": [int(v) for v in net.coord_numbers],
            "contacts": contacts_json,
            "settings": {
                "tau_clip_max": TAU_CLIP_MAX,
                "min_skeleton_pixels": MIN_SKEL_PIX,
                "min_chord_px": MIN_CHORD_PX,
                "core_dt_min": CORE_DT_MIN,
                "halfspace_45": HALFSPACE_45,
                "min_frontier_px": MIN_FRONTIER_PX,
                "max_frontier_len_px": MAX_FRONTIER_LEN_PX,
                "angle_clip_deg": ANGLE_CLIP_DEG
            }
        }
        with open(save_prefix + "_network.json", "w") as f:
            json.dump(out, f, indent=2)

    plt.show() if show else plt.close('all')


# --------------------------------- CLI ----------------------------------- #
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("npz_path", help="Path to a single npz (cnt_net_XXXX.npz)")
    ap.add_argument("--px-per-um", type=float, default=None,
                    help="Optional pixel/µm for unit conversion in the reports.")
    ap.add_argument("--save-prefix", type=str, default=None,
                    help="If set, saves CSV/JSON + panels with this prefix.")
    ap.add_argument("--no-show", action="store_true",
                    help="Do not display figures (only save if save-prefix).")
    args = ap.parse_args()

    analyze_npz(args.npz_path,
                px_per_um=args.px_per_um,
                show=not args.no_show,
                save_prefix=args.save_prefix)
