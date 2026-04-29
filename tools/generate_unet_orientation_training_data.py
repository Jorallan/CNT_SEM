#!/usr/bin/env python
"""
generate_unet_orientation_training_data_min.py

Compact generator with:
- Uniform fill (tile inverse-coverage starts + optional DT hole-fill)
- Stack limiting with relaxation
- 6 orientation bins -> per-branch masks + merged masks (full, color, lines)
- Subpixel polyline drawing (OpenCV shift bits)
- Curvature mixture: common mild curvature + rare loopy (near-circles)
- Loopy termination: stop after ~1 turn OR self-proximity (avoid repeated overdraw)
- JSON stats: full + per-branch sidecars

Endpoint rule:
- Each CNT endpoint must be on the reachable "edge band" OR touching existing CNTs.
- Since paths are constrained by `margin`, "edge" is defined as within (margin + END_EDGE_PX).
- When there is no existing CNTs yet, starts are sampled on the edge band.

Usage:
  python tools/generate_unet_orientation_training_data.py
  python tools/generate_unet_orientation_training_data.py --preset current
  python tools/generate_unet_orientation_training_data.py --preset legacy_0
  python tools/generate_unet_orientation_training_data.py --preset legacy_2

Preset guide:
  - legacy_0 is the default because it corresponds to the dataset currently used
    by the downstream UNet/CycleGAN paths. It is full-resolution, non-loopy,
    allows more stacking, and targets denser coverage than current.
  - current is full-resolution with endpoint enforcement, edge seeding, zoomed
    length scaling, narrower CNT widths, lower stacking, and occasional loopy CNTs.
  - legacy_2 is a small 256x256/debug-style preset with shorter CNTs and stronger
    curvature. It is useful for quick checks, not full-size training generation.
"""
import argparse
import os, json
import numpy as np
import cv2

# ============================= CONFIG =======================================
ROOT_DIR=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

N_IMAGES=100; IMG_SIZE=(1094,1536); SEED=99

# geometry / zoom
ZOOM_RANGE=(1.0,4.0); SCALE_WIDTH_WITH_ZOOM=True; SCALE_LENGTH_WITH_ZOOM=True
BASE_LENGTH_RANGE=(1000,2000); BASE_WIDTH_RANGE=(2.0,3.0)
STEP_PX=2.0; MARGIN_OFFSET=6; SHIFT_BITS=4

# curvature
CURV_MAX_DEG_PER_STEP=3
P_LOOPY=0.03
CURV_STD_STRAIGHT_RANGE=(np.deg2rad(0.05), np.deg2rad(0.35)); CORR_STEPS_STRAIGHT_RANGE=(120,500)
CURV_STD_LOOPY_RANGE=(np.deg2rad(0.5), np.deg2rad(1.4));       CORR_STEPS_LOOPY_RANGE=(300,1200)
LOOPY_STOP_AFTER_TURNS=1.05; LOOPY_SELF_DIST_PX=6.0; LOOPY_SELF_CHECK_EVERY=3

# endpoint rule
END_EDGE_PX = 0                 # extra band beyond margin considered "edge"
END_TOUCH_EXTRA_PX = 0          # touch radius padding beyond thickness/2
END_EXTEND_MAX_STEPS = 1000     # extend attempts
END_TRIM_MIN_PTS = 10           # trim floor
ENFORCE_ENDPOINT_RULE = True
SEED_FIRST_FROM_EDGE = True

# orientation bins / outputs
NUM_BRANCHES=6; BIN_WIDTH=np.pi/NUM_BRANCHES; BIN_JITTER_FRAC=0.2
LINES_THICKNESS=1; BRANCH_AS_LINES=True
BRANCH_COLORS=[(0,0,255),(0,255,0),(255,0,0),(0,255,255),(255,0,255),(255,255,0)]

# uniform fill
TARGET_EMPTY_FRACTION=0.70; MAX_ACCEPTED_BUNDLES=4000; MAX_PLACEMENT_TRIES=100
USE_TILE_BASED_START=True; UNIFORMITY_GRID=(32,32); UNIFORMITY_ALPHA=2.0
LIMIT_MAX_STACK=True; MAX_STACK_PER_PIXEL=3
ENABLE_HOLE_FILL_PASS=True; HOLE_FILL_ITERS=400; HOLE_FILL_MIN_RADIUS_PX=10
COVERAGE_FROM_FULL_WIDTH=True

SAVE_PROGRESS=True; VERBOSE_PER_IMAGE=False

# paths
ORIENT_ROOT=os.path.join(ROOT_DIR,"Datasets","raw","masks","unet_orientation_5")
MERGE_FULL_DIR=os.path.join(ORIENT_ROOT,"merge_full")
MERGE_FULL_COLOR_DIR=os.path.join(ORIENT_ROOT,"merge_full_color")
MERGE_LINES_DIR=os.path.join(ORIENT_ROOT,"merge_lines")
BRANCH_DIRS=[os.path.join(ORIENT_ROOT,f"branch_{k}") for k in range(1,NUM_BRANCHES+1)]
STATS_DIR=os.path.join(ORIENT_ROOT,"stats")

def set_orient_root(path):
    global ORIENT_ROOT, MERGE_FULL_DIR, MERGE_FULL_COLOR_DIR, MERGE_LINES_DIR, BRANCH_DIRS, STATS_DIR
    ORIENT_ROOT=str(path)
    MERGE_FULL_DIR=os.path.join(ORIENT_ROOT,"merge_full")
    MERGE_FULL_COLOR_DIR=os.path.join(ORIENT_ROOT,"merge_full_color")
    MERGE_LINES_DIR=os.path.join(ORIENT_ROOT,"merge_lines")
    BRANCH_DIRS=[os.path.join(ORIENT_ROOT,f"branch_{k}") for k in range(1,NUM_BRANCHES+1)]
    STATS_DIR=os.path.join(ORIENT_ROOT,"stats")

# Presets differ in image count/size, output folder, zoom scaling, CNT width/length
# ranges, curvature, endpoint rules, coverage target, and stacking behavior.
# Edit a preset's "orient_subdir" to write a new named dataset under Datasets/raw/masks.
PRESETS={
    "current":{
        "N_IMAGES":100, "IMG_SIZE":(1094,1536), "SEED":99,
        "ZOOM_RANGE":(1.0,4.0), "SCALE_WIDTH_WITH_ZOOM":True, "SCALE_LENGTH_WITH_ZOOM":True,
        "BASE_LENGTH_RANGE":(1000,2000), "BASE_WIDTH_RANGE":(2.0,3.0),
        "STEP_PX":2.0, "MARGIN_OFFSET":6, "CURV_MAX_DEG_PER_STEP":3,
        "P_LOOPY":0.03,
        "CURV_STD_STRAIGHT_RANGE":(np.deg2rad(0.05),np.deg2rad(0.35)),
        "CORR_STEPS_STRAIGHT_RANGE":(120,500),
        "CURV_STD_LOOPY_RANGE":(np.deg2rad(0.5),np.deg2rad(1.4)),
        "CORR_STEPS_LOOPY_RANGE":(300,1200),
        "TARGET_EMPTY_FRACTION":0.70, "MAX_ACCEPTED_BUNDLES":4000, "MAX_PLACEMENT_TRIES":100,
        "UNIFORMITY_GRID":(32,32), "UNIFORMITY_ALPHA":2.0,
        "MAX_STACK_PER_PIXEL":3, "ENABLE_HOLE_FILL_PASS":True, "HOLE_FILL_ITERS":400,
        "HOLE_FILL_MIN_RADIUS_PX":10, "ENFORCE_ENDPOINT_RULE":True, "SEED_FIRST_FROM_EDGE":True,
        "orient_subdir":"unet_orientation_5",
    },
    "legacy_0":{
        "N_IMAGES":50, "IMG_SIZE":(1094,1536), "SEED":123,
        "ZOOM_RANGE":(0.5,3.0), "SCALE_WIDTH_WITH_ZOOM":True, "SCALE_LENGTH_WITH_ZOOM":False,
        "BASE_LENGTH_RANGE":(1000,2000), "BASE_WIDTH_RANGE":(1.0,8.0),
        "STEP_PX":2.0, "MARGIN_OFFSET":6, "CURV_MAX_DEG_PER_STEP":0.8,
        "P_LOOPY":0.0,
        "CURV_STD_STRAIGHT_RANGE":(np.deg2rad(0.02),np.deg2rad(0.25)),
        "CORR_STEPS_STRAIGHT_RANGE":(80,220),
        "TARGET_EMPTY_FRACTION":0.50, "MAX_ACCEPTED_BUNDLES":4000, "MAX_PLACEMENT_TRIES":60,
        "UNIFORMITY_GRID":(32,32), "UNIFORMITY_ALPHA":3.0,
        "MAX_STACK_PER_PIXEL":6, "ENABLE_HOLE_FILL_PASS":True, "HOLE_FILL_ITERS":400,
        "HOLE_FILL_MIN_RADIUS_PX":10, "ENFORCE_ENDPOINT_RULE":False, "SEED_FIRST_FROM_EDGE":False,
        "orient_subdir":"unet_orientation_7",
    },
    "legacy_2":{
        "N_IMAGES":5, "IMG_SIZE":(256,256), "SEED":123,
        "ZOOM_RANGE":(0.5,3.0), "SCALE_WIDTH_WITH_ZOOM":True, "SCALE_LENGTH_WITH_ZOOM":False,
        "BASE_LENGTH_RANGE":(250,500), "BASE_WIDTH_RANGE":(0.5,1.5),
        "STEP_PX":4.0, "MARGIN_OFFSET":6, "CURV_MAX_DEG_PER_STEP":2.0,
        "P_LOOPY":0.0,
        "CURV_STD_STRAIGHT_RANGE":(np.deg2rad(0.3),np.deg2rad(0.9)),
        "CORR_STEPS_STRAIGHT_RANGE":(30,90),
        "TARGET_EMPTY_FRACTION":0.70, "MAX_ACCEPTED_BUNDLES":6000, "MAX_PLACEMENT_TRIES":120,
        "UNIFORMITY_GRID":(16,16), "UNIFORMITY_ALPHA":3.0,
        "MAX_STACK_PER_PIXEL":6, "ENABLE_HOLE_FILL_PASS":True, "HOLE_FILL_ITERS":400,
        "HOLE_FILL_MIN_RADIUS_PX":10, "ENFORCE_ENDPOINT_RULE":False, "SEED_FIRST_FROM_EDGE":False,
        "orient_subdir":"unet_orientation_2",
    },
}

ACTIVE_PRESET="legacy_0"

def apply_preset(name):
    global ACTIVE_PRESET
    cfg=PRESETS[name]
    for key,val in cfg.items():
        if key=="orient_subdir":
            continue
        globals()[key]=val
    set_orient_root(os.path.join(ROOT_DIR,"Datasets","raw","masks",cfg["orient_subdir"]))
    ACTIVE_PRESET=name

apply_preset(ACTIVE_PRESET)

# ============================= UTILS ========================================
def ensure_dirs():
    for d in [ORIENT_ROOT,MERGE_FULL_DIR,MERGE_FULL_COLOR_DIR,MERGE_LINES_DIR,STATS_DIR,*BRANCH_DIRS]:
        os.makedirs(d, exist_ok=True)

def jwrite(path,obj):
    with open(path,"w",encoding="utf-8") as f: json.dump(obj,f,indent=2)

def hist(x,bins=50,r=None):
    x=np.asarray(x,np.float32)
    if x.size==0:
        return {"count":0,"bins":int(bins),"range":None if r is None else [float(r[0]),float(r[1])],
                "bin_edges":[],"hist":[],"summary":{"min":None,"max":None,"mean":None,"std":None}}
    h,e=np.histogram(x,bins=bins,range=r)
    return {"count":int(x.size),"bins":int(bins),"range":None if r is None else [float(r[0]),float(r[1])],
            "bin_edges":e.astype(np.float32).tolist(),"hist":h.astype(np.int32).tolist(),
            "summary":{"min":float(x.min()),"max":float(x.max()),"mean":float(x.mean()),"std":float(x.std())}}

def arc_len(pts):
    pts=np.asarray(pts,np.float32)
    if pts.shape[0]<2: return 0.0
    d=pts[1:]-pts[:-1]; return float(np.sqrt((d*d).sum(1)).sum())

def end_to_end(pts):
    pts=np.asarray(pts,np.float32)
    if pts.shape[0]<2: return 0.0
    v=pts[-1]-pts[0]; return float(np.sqrt((v*v).sum()))

def mean_angle(pts):
    pts=np.asarray(pts,np.float32)
    if pts.shape[0]<2: return 0.0
    dx=float(pts[-1,0]-pts[0,0]); dy=float(pts[-1,1]-pts[0,1])
    a=float(np.arctan2(dy,dx))
    if a> np.pi/2: a-=np.pi
    if a<-np.pi/2: a+=np.pi
    return a

def angle_diff_abs(a,b):
    d=np.abs(a-b); d=np.minimum(d,np.pi-d); return np.minimum(d,np.pi/2.0)

def cc_count(mask_bool):
    m=(mask_bool.astype(np.uint8)*255)
    if m.max()==0: return 0
    n,_=cv2.connectedComponents(m,connectivity=8)
    return int(max(0,n-1))

def tangent_angle_map(mask_u8):
    if mask_u8 is None or mask_u8.size==0: return None,None
    m=(mask_u8>0).astype(np.uint8)*255
    m=cv2.GaussianBlur(m,(5,5),0)
    gx=cv2.Sobel(m,cv2.CV_32F,1,0,ksize=3); gy=cv2.Sobel(m,cv2.CV_32F,0,1,ksize=3)
    mag=cv2.magnitude(gx,gy); valid=mag>1.0
    ang=cv2.phase(gx,gy,angleInDegrees=False)+np.pi/2
    ang=((ang+np.pi/2)%np.pi)-np.pi/2
    return ang.astype(np.float32), valid

def zoom_geom():
    z=np.random.uniform(*ZOOM_RANGE)
    w0,w1=BASE_WIDTH_RANGE;  l0,l1=BASE_LENGTH_RANGE
    wr=(w0*z,w1*z) if SCALE_WIDTH_WITH_ZOOM else (w0,w1)
    lr=(l0*z,l1*z) if SCALE_LENGTH_WITH_ZOOM else (l0,l1)
    return z,lr,wr

def draw_poly(img, axis_f, color, thickness):
    s=1<<int(SHIFT_BITS)
    pts=np.round(np.asarray(axis_f,np.float32)*s).astype(np.int32)
    cv2.polylines(img,[pts],False,color,thickness=int(thickness),lineType=cv2.LINE_AA,shift=int(SHIFT_BITS))

def raster_mask(axis_f,H,W,th):
    tmp=np.zeros((H,W),np.uint8); draw_poly(tmp,axis_f,255,th); return tmp>0

# ======================= START SAMPLING / HOLES =============================
def tile_probs(coverage, gr,gc,alpha):
    cov=cv2.resize(coverage.astype(np.float32),(gc,gr),interpolation=cv2.INTER_AREA)
    inv=1.0/(cov+1e-3); inv/=inv.max()+1e-9
    w=(inv**float(alpha)); s=float(w.sum())
    return None if s<=0 else (w/s).ravel(), gr, gc

def sample_from_tile(H,W,margin,gr,gc,idx):
    r,c=idx//gc, idx%gc
    x0,x1=c*(W/gc),(c+1)*(W/gc); y0,y1=r*(H/gr),(r+1)*(H/gr)
    x0,x1=max(x0,margin),min(x1,W-margin); y0,y1=max(y0,margin),min(y1,H-margin)
    if x1<=x0 or y1<=y0: return float(np.random.uniform(margin,W-margin)), float(np.random.uniform(margin,H-margin))
    return float(np.random.uniform(x0,x1)), float(np.random.uniform(y0,y1))

def choose_start(H,W,margin,coverage):
    if (not USE_TILE_BASED_START) or coverage is None:
        return float(np.random.uniform(margin,W-margin)), float(np.random.uniform(margin,H-margin))
    p,gr,gc=tile_probs(coverage, UNIFORMITY_GRID[0],UNIFORMITY_GRID[1], UNIFORMITY_ALPHA)
    if p is None: return float(np.random.uniform(margin,W-margin)), float(np.random.uniform(margin,H-margin))
    idx=np.random.choice(p.size,p=p)
    return sample_from_tile(H,W,margin,gr,gc,idx)

def choose_start_on_edge_band(H,W,margin):
    # sample on the reachable edge band, not the true border
    band = int(margin)
    side = np.random.randint(0,4)
    if side==0:   # left band
        x=float(np.random.uniform(band, band+1.0))
        y=float(np.random.uniform(band, H-band))
    elif side==1: # right band
        x=float(np.random.uniform(W-band-1.0, W-band))
        y=float(np.random.uniform(band, H-band))
    elif side==2: # top band
        x=float(np.random.uniform(band, W-band))
        y=float(np.random.uniform(band, band+1.0))
    else:         # bottom band
        x=float(np.random.uniform(band, W-band))
        y=float(np.random.uniform(H-band-1.0, H-band))
    return x,y

def biggest_hole(H,W,margin,covered_mask):
    empty=(~covered_mask).astype(np.uint8)*255
    empty=cv2.morphologyEx(empty,cv2.MORPH_OPEN,np.ones((3,3),np.uint8),iterations=1)
    dist=cv2.distanceTransform(empty,cv2.DIST_L2,5)
    if dist.size==0: return float(np.random.uniform(margin,W-margin)), float(np.random.uniform(margin,H-margin)), 0.0
    dist[:margin,:]=0; dist[-margin:,:]=0; dist[:,:margin]=0; dist[:,-margin:]=0
    m=float(dist.max())
    if m<=0: return float(np.random.uniform(margin,W-margin)), float(np.random.uniform(margin,H-margin)), 0.0
    y,x=np.unravel_index(np.argmax(dist),dist.shape)
    return float(x), float(y), m

# ========================= PATH GENERATION ==================================
def generate_path(H,W,theta0,target_len,step,curv_std,curv_max_deg,margin,corr_steps,start_xy,
                  stop_turns=None, stop_self=False, self_dist=6.0, check_every=3):
    n_steps=max(20,int(target_len/step))
    x,y=start_xy
    x=float(np.clip(x,margin,W-margin)); y=float(np.clip(y,margin,H-margin))
    theta=float(theta0); pts=[(x,y)]
    max_rad=np.deg2rad(curv_max_deg)

    corr_steps=max(1.0,float(corr_steps))
    rho=np.exp(-1.0/corr_steps); sigma=curv_std*np.sqrt(1.0-rho*rho)
    kappa=0.0; total_turn=0.0
    turn_lim=None if stop_turns is None else float(stop_turns)*2*np.pi

    cell=max(2.0,float(self_dist))
    visited={}
    def cid(x,y): return (int(x//cell),int(y//cell))
    if stop_self: visited.setdefault(cid(x,y),[]).append((x,y))

    for t in range(n_steps):
        kappa=rho*kappa + sigma*np.random.randn()
        kappa=float(np.clip(kappa,-max_rad,max_rad))
        theta += kappa; total_turn += kappa

        nx=x+step*np.cos(theta); ny=y+step*np.sin(theta)
        if nx<margin or nx>W-margin or ny<margin or ny>H-margin: break
        x,y=float(nx),float(ny)

        if turn_lim is not None and abs(total_turn)>=turn_lim:
            pts.append((x,y)); break

        if stop_self and (t % max(1,int(check_every))==0):
            cx,cy=cid(x,y); thr2=float(self_dist)**2
            close=False
            for dx in (-1,0,1):
                for dy in (-1,0,1):
                    for (px,py) in visited.get((cx+dx,cy+dy),[]):
                        if (x-px)**2+(y-py)**2 < thr2: close=True; break
                    if close: break
                if close: break
            if close and len(pts)>20:
                pts.append((x,y)); break
            visited.setdefault((cx,cy),[]).append((x,y))

        pts.append((x,y))

    if len(pts)<2: pts.append((x,y))
    return np.asarray(pts,np.float32)

# ========================= ENDPOINT RULE ====================================
def edge_band_ok(x,y,H,W,margin):
    band = int(margin) + int(END_EDGE_PX)
    return (x<=band) or (y<=band) or (x>=W-1-band) or (y>=H-1-band)

def touch_mask_from_existing(existing_cov_u8, radius_px):
    if existing_cov_u8.max()==0: return existing_cov_u8.astype(bool)
    r=max(1,int(radius_px))
    k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
    return (cv2.dilate(existing_cov_u8, k, iterations=1) > 0)

def endpoint_ok(pt, touch_mask, H, W, margin):
    x=int(np.clip(round(float(pt[0])),0,W-1)); y=int(np.clip(round(float(pt[1])),0,H-1))
    return edge_band_ok(x,y,H,W,margin) or bool(touch_mask[y,x])

def heading_from_end(pts, end):
    if pts.shape[0] < 2: return 0.0
    if end == "tail":
        p0, p1 = pts[-2], pts[-1]
    else:
        p0, p1 = pts[1], pts[0]
    return float(np.arctan2(float(p1[1]-p0[1]), float(p1[0]-p0[0])))

def extend_from_endpoint(H,W,pts,end,theta_init,step,curv_std,curv_max_deg,margin,corr_steps,
                         stop_turns, stop_self, self_dist, check_every,
                         touch_mask, max_steps):
    if pts.shape[0] < 2: return pts
    max_rad=np.deg2rad(curv_max_deg)
    corr_steps=max(1.0,float(corr_steps))
    rho=np.exp(-1.0/corr_steps); sigma=curv_std*np.sqrt(1.0-rho*rho)
    kappa=0.0; total_turn=0.0
    turn_lim=None if stop_turns is None else float(stop_turns)*2*np.pi

    x=float(pts[-1,0]) if end=="tail" else float(pts[0,0])
    y=float(pts[-1,1]) if end=="tail" else float(pts[0,1])
    theta=float(theta_init)

    cell=max(2.0,float(self_dist)); visited={}
    def cid(x,y): return (int(x//cell),int(y//cell))
    if stop_self:
        for p in pts[::max(1,int(check_every))]:
            visited.setdefault(cid(p[0],p[1]),[]).append((float(p[0]),float(p[1])))

    new_pts=[]
    for t in range(int(max_steps)):
        kappa=rho*kappa + sigma*np.random.randn()
        kappa=float(np.clip(kappa,-max_rad,max_rad))
        theta += kappa; total_turn += kappa

        nx=x+step*np.cos(theta); ny=y+step*np.sin(theta)
        if nx<margin or nx>W-margin or ny<margin or ny>H-margin:
            x,y=float(np.clip(nx,0,W-1)), float(np.clip(ny,0,H-1))
            new_pts.append((x,y))
            break

        x,y=float(nx),float(ny)
        new_pts.append((x,y))

        if turn_lim is not None and abs(total_turn)>=turn_lim: break

        if stop_self and (t % max(1,int(check_every))==0):
            cx,cy=cid(x,y); thr2=float(self_dist)**2
            close=False
            for dx in (-1,0,1):
                for dy in (-1,0,1):
                    for (px,py) in visited.get((cx+dx,cy+dy),[]):
                        if (x-px)**2+(y-py)**2 < thr2: close=True; break
                    if close: break
                if close: break
            if close: break
            visited.setdefault((cx,cy),[]).append((x,y))

        if endpoint_ok((x,y), touch_mask, H, W, margin): break

    if not new_pts: return pts
    new_pts=np.asarray(new_pts,np.float32)
    return np.vstack([pts, new_pts]) if end=="tail" else np.vstack([new_pts[::-1], pts])

def trim_until_ok(pts, end, touch_mask, H, W, margin):
    if pts.shape[0] < 2: return pts
    while pts.shape[0] > END_TRIM_MIN_PTS:
        pt = pts[-1] if end=="tail" else pts[0]
        if endpoint_ok(pt, touch_mask, H, W, margin): return pts
        pts = pts[:-1] if end=="tail" else pts[1:]
    return None

def enforce_endpoint_rule(axis, H, W, margin, existing_cov_bool, thickness,
                          step_px, curv_std, curv_max_deg, corr_steps,
                          stop_turns, stop_self, self_dist, check_every):
    r_touch = int(max(1, int(thickness/2) + int(END_TOUCH_EXTRA_PX)))
    existing_u8 = (existing_cov_bool.astype(np.uint8) * 255)
    touch_mask = touch_mask_from_existing(existing_u8, r_touch)

    if axis is None or axis.shape[0] < 2: return None

    if not endpoint_ok(axis[-1], touch_mask, H, W, margin):
        th = heading_from_end(axis, "tail")
        axis = extend_from_endpoint(H,W,axis,"tail",th,step_px,curv_std,curv_max_deg,margin,corr_steps,
                                    stop_turns, stop_self, self_dist, check_every, touch_mask, END_EXTEND_MAX_STEPS)
        if not endpoint_ok(axis[-1], touch_mask, H, W, margin):
            axis = trim_until_ok(axis, "tail", touch_mask, H, W, margin)
            if axis is None: return None

    if not endpoint_ok(axis[0], touch_mask, H, W, margin):
        th = heading_from_end(axis, "head")
        axis = extend_from_endpoint(H,W,axis,"head",th,step_px,curv_std,curv_max_deg,margin,corr_steps,
                                    stop_turns, stop_self, self_dist, check_every, touch_mask, END_EXTEND_MAX_STEPS)
        if not endpoint_ok(axis[0], touch_mask, H, W, margin):
            axis = trim_until_ok(axis, "head", touch_mask, H, W, margin)
            if axis is None: return None

    return None if axis.shape[0] < 2 else axis

# ============================ MAIN IMAGE ====================================
def draw_one(idx,H,W):
    bm=[np.zeros((H,W),np.uint8) for _ in range(NUM_BRANCHES)]
    full=np.zeros((H,W),np.uint8); fullc=np.zeros((H,W,3),np.uint8); lines=np.zeros((H,W),np.uint8)
    cov=np.zeros((H,W),np.uint16)

    margin=int(MARGIN_OFFSET)
    zoom, lr, wr = zoom_geom()
    target_cov=1.0-float(TARGET_EMPTY_FRACTION)
    max_stack=int(MAX_STACK_PER_PIXEL)
    recs=[]; accepted=0

    def covered_frac():
        m=(cov>0) if COVERAGE_FROM_FULL_WIDTH else (lines>0)
        return float(m.mean())

    def try_place(start_xy=None, prefer_new=False):
        nonlocal accepted, max_stack
        for _ in range(MAX_PLACEMENT_TRIES):
            b=np.random.randint(0,NUM_BRANCHES)
            theta = b*BIN_WIDTH + BIN_WIDTH/2 + np.random.uniform(-BIN_JITTER_FRAC,BIN_JITTER_FRAC)*BIN_WIDTH

            existing_cov = (cov>0) if COVERAGE_FROM_FULL_WIDTH else (lines>0)
            if start_xy is None:
                if SEED_FIRST_FROM_EDGE and existing_cov.sum() == 0:
                    sx,sy = choose_start_on_edge_band(H,W,margin)  # seed from edge band
                else:
                    sx,sy = choose_start(H,W,margin,cov)
            else:
                sx,sy = float(start_xy[0]), float(start_xy[1])

            target_len=float(np.random.uniform(*lr))
            thick=max(1,int(np.round(np.random.uniform(*wr))))
            lth=max(1,int(LINES_THICKNESS))

            loopy=(np.random.rand()<P_LOOPY)
            if loopy:
                curv_std=float(np.random.uniform(*CURV_STD_LOOPY_RANGE))
                cs=float(np.random.uniform(*CORR_STEPS_LOOPY_RANGE))
                stop_turns=LOOPY_STOP_AFTER_TURNS; stop_self=True
                self_dist=max(float(LOOPY_SELF_DIST_PX), float(thick)*1.25)
                check=LOOPY_SELF_CHECK_EVERY
            else:
                curv_std=float(np.random.uniform(*CURV_STD_STRAIGHT_RANGE))
                cs=float(np.random.uniform(*CORR_STEPS_STRAIGHT_RANGE))
                stop_turns=None; stop_self=False
                self_dist=float(LOOPY_SELF_DIST_PX); check=LOOPY_SELF_CHECK_EVERY

            axis=generate_path(H,W,theta,target_len,STEP_PX,curv_std,CURV_MAX_DEG_PER_STEP,margin,cs,(sx,sy),
                               stop_turns, stop_self, self_dist, check)
            if axis.shape[0]<2: continue

            if ENFORCE_ENDPOINT_RULE:
                axis = enforce_endpoint_rule(axis,H,W,margin,existing_cov,thick,
                                             STEP_PX,curv_std,CURV_MAX_DEG_PER_STEP,cs,
                                             stop_turns, stop_self, self_dist, check)
                if axis is None or axis.shape[0]<2: continue

            m=raster_mask(axis,H,W,thick); area=int(m.sum())
            if area==0: continue
            if LIMIT_MAX_STACK and np.any(cov[m] >= max_stack): continue
            if prefer_new:
                new=int((m & (cov==0)).sum())
                if new < 0.15*area: continue

            accepted += 1
            cov[m] += 1

            draw_poly(full,  axis, 255, thick)
            draw_poly(fullc, axis, BRANCH_COLORS[b], thick)
            draw_poly(lines, axis, 255, lth)
            draw_poly(bm[b], axis, 255, (lth if BRANCH_AS_LINES else thick))

            recs.append({"branch":int(b), "axis":axis.copy(), "width":int(thick)})
            return True
        return False

    if VERBOSE_PER_IMAGE: print(f"[img {idx:04d}] zoom={zoom:.3f} target_cov={target_cov:.3f}")

    while covered_frac()<target_cov and accepted<MAX_ACCEPTED_BUNDLES:
        if try_place(): continue
        if LIMIT_MAX_STACK and max_stack<12: max_stack=min(12,max_stack+1)
        else: break

    if ENABLE_HOLE_FILL_PASS and covered_frac()<target_cov and accepted<MAX_ACCEPTED_BUNDLES:
        for _ in range(HOLE_FILL_ITERS):
            if covered_frac()>=target_cov or accepted>=MAX_ACCEPTED_BUNDLES: break
            covered=(cov>0) if COVERAGE_FROM_FULL_WIDTH else (lines>0)
            sx,sy,r=biggest_hole(H,W,margin,covered)
            if r<HOLE_FILL_MIN_RADIUS_PX: break
            if not try_place((sx,sy), prefer_new=True): break

    base=f"cnt_orient_{idx:04d}"
    for k in range(NUM_BRANCHES):
        cv2.imwrite(os.path.join(BRANCH_DIRS[k], f"{base}_branch_{k+1}.png"), bm[k])
    cv2.imwrite(os.path.join(MERGE_FULL_DIR, f"{base}_merge.png"), full)
    cv2.imwrite(os.path.join(MERGE_FULL_COLOR_DIR, f"{base}_merge.png"), fullc)
    cv2.imwrite(os.path.join(MERGE_LINES_DIR, f"{base}_merge.png"), lines)

    # ===================== STATS ============================================
    covered=(cov>0) if COVERAGE_FROM_FULL_WIDTH else (lines>0)
    overlap=(cov>1)

    tan=[None]*NUM_BRANCHES; val=[None]*NUM_BRANCHES
    for k in range(NUM_BRANCHES):
        tan[k],val[k]=tangent_angle_map(bm[k])

    contact_all=[]; contact_by=[[] for _ in range(NUM_BRANCHES)]
    for i in range(NUM_BRANCHES):
        for j in range(i+1,NUM_BRANCHES):
            ov=(bm[i]>0)&(bm[j]>0)
            if not np.any(ov) or tan[i] is None or tan[j] is None: continue
            valid=ov & val[i] & val[j]
            if not np.any(valid): continue
            d=angle_diff_abs(tan[i][valid], tan[j][valid])
            if d.size>200000: d=d[np.random.choice(d.size,200000,replace=False)]
            d=d.astype(np.float32).tolist()
            contact_all.extend(d); contact_by[i].extend(d); contact_by[j].extend(d)

    arc_all=[]; ang_all=[]; wid_all=[]; tor_all=[]
    arc_b=[[] for _ in range(NUM_BRANCHES)]
    ang_b=[[] for _ in range(NUM_BRANCHES)]
    wid_b=[[] for _ in range(NUM_BRANCHES)]
    tor_b=[[] for _ in range(NUM_BRANCHES)]
    for r in recs:
        b=int(r["branch"]); axis=r["axis"]; wid=float(r["width"])
        a=arc_len(axis); e=end_to_end(axis); t=float(a/(e+1e-9)); ang=mean_angle(axis)
        arc_all.append(a); ang_all.append(ang); wid_all.append(wid); tor_all.append(t)
        arc_b[b].append(a); ang_b[b].append(ang); wid_b[b].append(wid); tor_b[b].append(t)

    branch_pix=[int((bm[k]>0).sum()) for k in range(NUM_BRANCHES)]
    overlap_pix=int(overlap.sum()); covered_pix=int(covered.sum())
    overlap_proxy={"overlap_pixels":overlap_pix,"covered_pixels":covered_pix,
                   "overlap_fraction_of_covered":float(overlap_pix/(covered_pix+1e-9)),
                   "sum_excess_coverage":int(np.maximum(cov.astype(np.int32)-1,0).sum()),
                   "max_coverage":int(cov.max()) if cov.size else 0}

    full_stats={
        "id":base,"image_size_hw":[int(H),int(W)],
        "total_filaments":int(len(recs)),"total_pixels":int((full>0).sum()),
        "arc_length_distribution":hist(arc_all,60),
        "angle_distribution":hist(ang_all,36,[-np.pi/2,np.pi/2]),
        "mean_width_distribution":hist(wid_all,30),
        "tortuosity_distribution":hist(tor_all,50),
        "contact_angle_distribution":hist(contact_all,36,[0.0,np.pi/2]),
        "overlap_proxy":overlap_proxy,
        "unique_contacts":cc_count(overlap),
        "coverage":{"covered_fraction":float(covered.mean()),"empty_fraction":float(1.0-covered.mean())},
        "preset":ACTIVE_PRESET,
        "rendering":{"subpixel_shift_bits":int(SHIFT_BITS),"step_px":float(STEP_PX),"line_type":"LINE_AA"},
        "curvature_mixture":{"p_loopy":float(P_LOOPY),"stop_after_turns":float(LOOPY_STOP_AFTER_TURNS),
                            "self_dist_px":float(LOOPY_SELF_DIST_PX)},
        "endpoint_rule":{"enabled":bool(ENFORCE_ENDPOINT_RULE),
                         "edge_band_px":int(margin+END_EDGE_PX),"touch_extra_px":int(END_TOUCH_EXTRA_PX)}
    }

    branches=[]
    for k in range(NUM_BRANCHES):
        ovk=int(((bm[k]>0)&overlap).sum())
        branches.append({
            "id":base,"branch_index":int(k+1),
            "total_filaments":int(len(arc_b[k])),
            "total_pixels":int(branch_pix[k]),
            "arc_length_distribution":hist(arc_b[k],60),
            "angle_distribution":hist(ang_b[k],36,[-np.pi/2,np.pi/2]),
            "mean_width_distribution":hist(wid_b[k],30),
            "tortuosity_distribution":hist(tor_b[k],50),
            "contact_angle_distribution":hist(contact_by[k],36,[0.0,np.pi/2]),
            "overlap_proxy":{"overlap_pixels_branch_participates":int(ovk),
                             "branch_pixels":int(branch_pix[k]),
                             "overlap_fraction_of_branch":float(ovk/(branch_pix[k]+1e-9))},
            "unique_contacts":cc_count((bm[k]>0)&overlap),
        })

    jwrite(os.path.join(STATS_DIR, f"{base}_stats.json"), {"full":full_stats,"branches":branches})
    for k in range(NUM_BRANCHES):
        jwrite(os.path.join(BRANCH_DIRS[k], f"{base}_branch_{k+1}.json"), branches[k])
    jwrite(os.path.join(MERGE_FULL_DIR, f"{base}_merge.json"), full_stats)

# ================================ RUN =======================================
def parse_args():
    ap=argparse.ArgumentParser(
        description="Generate synthetic CNT orientation masks.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--preset", choices=sorted(PRESETS), default=ACTIVE_PRESET,
                    help="Generation preset. legacy_0 and legacy_2 preserve the removed suffixed scripts.")
    # Optional overrides; None = keep preset value
    ap.add_argument("--output", default=None,
                    help="Output subfolder name under Datasets/raw/masks/ (or absolute path). "
                         "Overrides the preset's orient_subdir.")
    ap.add_argument("--n", type=int, default=None,
                    help="Number of images. Overrides preset N_IMAGES.")
    ap.add_argument("--seed", type=int, default=None,
                    help="Random seed. Overrides preset SEED.")
    ap.add_argument("--width-min", type=float, default=None,
                    help="Min BASE bundle width in px (gets multiplied by zoom).")
    ap.add_argument("--width-max", type=float, default=None,
                    help="Max BASE bundle width in px (gets multiplied by zoom).")
    ap.add_argument("--length-min", type=float, default=None,
                    help="Min BASE bundle length in px.")
    ap.add_argument("--length-max", type=float, default=None,
                    help="Max BASE bundle length in px.")
    ap.add_argument("--zoom-min", type=float, default=None, help="Min zoom factor.")
    ap.add_argument("--zoom-max", type=float, default=None, help="Max zoom factor.")
    ap.add_argument("--target-empty", type=float, default=None,
                    help="Target empty fraction (lower = denser masks). e.g. 0.50 = ~50%% covered.")
    return ap.parse_args()

def _write_generation_params(H, W):
    """Write a small self-documenting params file inside the output folder."""
    from datetime import datetime
    params = {
        "generated":         datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "script":            "tools/generate_unet_orientation_training_data.py",
        "preset":            ACTIVE_PRESET,
        "n_images":          int(N_IMAGES),
        "img_size_hw":       [int(H), int(W)],
        "seed":              int(SEED),
        "base_width_range_px":    list(BASE_WIDTH_RANGE),
        "base_length_range_px":   list(BASE_LENGTH_RANGE),
        "zoom_range":             list(ZOOM_RANGE),
        "scale_width_with_zoom":  bool(SCALE_WIDTH_WITH_ZOOM),
        "scale_length_with_zoom": bool(SCALE_LENGTH_WITH_ZOOM),
        "step_px":           float(STEP_PX),
        "margin_offset_px":  int(MARGIN_OFFSET),
        "target_empty_fraction":  float(TARGET_EMPTY_FRACTION),
        "max_stack_per_pixel":    int(MAX_STACK_PER_PIXEL),
        "p_loopy":           float(P_LOOPY),
        "num_branches":      int(NUM_BRANCHES),
        "enforce_endpoint_rule":  bool(ENFORCE_ENDPOINT_RULE),
        "hole_fill_pass":    bool(ENABLE_HOLE_FILL_PASS),
        "orient_root":       ORIENT_ROOT,
    }
    out_yaml = os.path.join(ORIENT_ROOT, "generation_params.yaml")
    try:
        import yaml
        with open(out_yaml, "w") as f:
            yaml.dump(params, f, default_flow_style=False, sort_keys=False)
        return out_yaml
    except ImportError:
        out_json = os.path.join(ORIENT_ROOT, "generation_params.json")
        with open(out_json, "w") as f:
            json.dump(params, f, indent=2)
        return out_json

def main():
    args=parse_args()
    apply_preset(args.preset)

    # Apply CLI overrides on top of preset values
    global N_IMAGES, SEED, BASE_WIDTH_RANGE, BASE_LENGTH_RANGE, ZOOM_RANGE, TARGET_EMPTY_FRACTION
    if args.n is not None:    N_IMAGES = int(args.n)
    if args.seed is not None: SEED     = int(args.seed)
    if (args.width_min is not None) or (args.width_max is not None):
        wmin = args.width_min if args.width_min is not None else BASE_WIDTH_RANGE[0]
        wmax = args.width_max if args.width_max is not None else BASE_WIDTH_RANGE[1]
        BASE_WIDTH_RANGE = (float(wmin), float(wmax))
    if (args.length_min is not None) or (args.length_max is not None):
        lmin = args.length_min if args.length_min is not None else BASE_LENGTH_RANGE[0]
        lmax = args.length_max if args.length_max is not None else BASE_LENGTH_RANGE[1]
        BASE_LENGTH_RANGE = (float(lmin), float(lmax))
    if (args.zoom_min is not None) or (args.zoom_max is not None):
        zmin = args.zoom_min if args.zoom_min is not None else ZOOM_RANGE[0]
        zmax = args.zoom_max if args.zoom_max is not None else ZOOM_RANGE[1]
        ZOOM_RANGE = (float(zmin), float(zmax))
    if args.target_empty is not None:
        TARGET_EMPTY_FRACTION = float(args.target_empty)
    if args.output is not None:
        out = args.output
        if not os.path.isabs(out):
            out = os.path.join(ROOT_DIR, "Datasets", "raw", "masks", out)
        set_orient_root(out)

    np.random.seed(SEED)
    ensure_dirs()
    H,W=(int(IMG_SIZE),int(IMG_SIZE)) if isinstance(IMG_SIZE,int) else (int(IMG_SIZE[0]),int(IMG_SIZE[1]))

    print(f"Generating {N_IMAGES} orientation images ({H}x{W}) with preset '{ACTIVE_PRESET}'")
    print(f"Output root:           {ORIENT_ROOT}")
    print(f"Base width range (px): {BASE_WIDTH_RANGE}")
    print(f"Base length range (px):{BASE_LENGTH_RANGE}")
    print(f"Zoom range:            {ZOOM_RANGE}")
    print(f"Target empty fraction: {TARGET_EMPTY_FRACTION} (target covered: {1.0-TARGET_EMPTY_FRACTION:.3f})")
    print(f"Seed:                  {SEED}")
    print(f"Tile start: {USE_TILE_BASED_START} grid={UNIFORMITY_GRID} alpha={UNIFORMITY_ALPHA}")
    if LIMIT_MAX_STACK: print(f"Max stack per pixel: {MAX_STACK_PER_PIXEL} (relaxes to 12)")
    if ENABLE_HOLE_FILL_PASS: print(f"Hole-fill: iters={HOLE_FILL_ITERS}, min_radius={HOLE_FILL_MIN_RADIUS_PX}px")
    print(f"Subpixel shift: {SHIFT_BITS}  P_LOOPY={P_LOOPY}  stop_turns={LOOPY_STOP_AFTER_TURNS}")
    print(f"Endpoint rule: {'on' if ENFORCE_ENDPOINT_RULE else 'off'}")

    params_path = _write_generation_params(H, W)
    print(f"Params written to: {params_path}\n")

    for i in range(N_IMAGES):
        draw_one(i,H,W)
        if SAVE_PROGRESS and ((i+1)%20==0 or i==N_IMAGES-1):
            print(f"  -> {i+1}/{N_IMAGES} done")
    print("Done.")

if __name__=="__main__":
    main()
