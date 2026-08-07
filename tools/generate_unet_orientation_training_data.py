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
  python tools/generate_unet_orientation_training_data.py --preset fov_1p66
  python tools/generate_unet_orientation_training_data.py --preset current
  python tools/generate_unet_orientation_training_data.py --preset legacy_0
  python tools/generate_unet_orientation_training_data.py --preset legacy_2

Preset guide:
  - fov_1p66 is the calibrated 1.66 um preset. Its width distribution, curvature
    magnitude, width->curvature coupling, coverage, stacking and free-end rate
    were all fit to the manual FiberAnnotator annotation of that field of view.
    Verify any change with:
      python tools/cnt_geom_stats.py --syn Datasets/raw/masks/<out>
  - legacy_0 is the historical default: it corresponds to the dataset previously
    used by the downstream UNet/CycleGAN paths. Full-resolution, non-loopy,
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

# width sampling
#   "uniform"   : legacy behaviour, uniform over the zoom-scaled BASE_WIDTH_RANGE
#   "lognormal" : calibrated against the manual annotation, which is fit by a
#                 lognormal with loc=0 (KS=0.029, p=0.97 on the 1.66 um GT)
WIDTH_MODE="uniform"
WIDTH_MEDIAN_PX=12.84           # lognormal scale = median width
WIDTH_LOGNORM_SIGMA=0.229       # lognormal shape
WIDTH_CLIP_PX=(4.0,26.0)

# Rendering calibration.
#   cv2.polylines(..., thickness=t, lineType=LINE_AA) does NOT produce a t px
#   stroke: measured over t = 5..25 the binarised width is exactly t + 4 px at
#   threshold >0 and t + 2 px at >127, with no slope error. Downstream consumers
#   binarise at >127 (CycleGAN run_CycleGAN.build_trainB), so the requested
#   thickness is reduced by the bias and all internal coverage/stack accounting
#   is done on the >127 raster -- otherwise the generator hits its coverage
#   target on a mask that is 4 px wider per bundle than the one it ships.
MASK_BINARIZE_THR=127
RENDER_WIDTH_BIAS_PX=2.0

# curvature
CURV_MAX_DEG_PER_STEP=3
P_LOOPY=0.03
CURV_STD_STRAIGHT_RANGE=(np.deg2rad(0.05), np.deg2rad(0.35)); CORR_STEPS_STRAIGHT_RANGE=(120,500)
CURV_STD_LOOPY_RANGE=(np.deg2rad(0.5), np.deg2rad(1.4));       CORR_STEPS_LOOPY_RANGE=(300,1200)
LOOPY_STOP_AFTER_TURNS=1.05; LOOPY_SELF_DIST_PX=6.0; LOOPY_SELF_CHECK_EVERY=3

# curvature-vs-width coupling
#   Thicker bundles resist bending, so curvature std is scaled by
#   (width / CURV_WIDTH_REF_PX) ** CURV_WIDTH_EXP. The manual annotation gives
#   a log-log slope of k_rms vs width of about -0.95 (Spearman -0.19,
#   p ~ 1e-18 over 2239 fixed-length windows), so the exponent is measured,
#   not assumed from beam theory.
CURV_MODE="range"               # "range" (legacy) or "width_coupled"
CURV_STD_MEDIAN_RAD=np.deg2rad(0.20)   # per-step curvature std at the reference width
CURV_WIDTH_REF_PX=12.84
CURV_WIDTH_EXP=-0.95
CURV_STD_LOGSIG=0.55            # per-bundle lognormal spread of curvature std
CURV_STD_MAX_RAD=None           # hard ceiling on the sampled per-step curvature std

# Net-turn limit. An OU curvature process is persistent, so without a bound a
# long bundle can keep turning the same way and spiral into overlapping loops.
# Real bundles do not: in the manual annotation the largest |net turn| over a
# whole filament is 156 deg (p99 = 131 deg) and nothing exceeds half a turn.
# Expressed in full turns, so 0.5 == 180 deg. None disables the limit.
MAX_NET_TURN_TURNS=None

# Reject axes containing a degenerate step or a fold-back (a heading reversal
# larger than the per-step curvature clip can physically produce).
VALIDATE_AXIS=True
AXIS_MIN_STEP_FRAC=0.25         # min segment length as a fraction of STEP_PX
AXIS_MAX_TURN_SLACK_DEG=1.0     # tolerance above CURV_MAX_DEG_PER_STEP

# Annotation-fragment emission. The exported instances are what an annotator
# would trace, not the whole deposited bundles: a trace is broken only where a
# bundle disappears under another for at least FRAG_MIN_OCCLUSION_PX, and
# fragments shorter than FRAG_MIN_LENGTH_PX are dropped. This sets the stack
# ratio with one knob (10/24/35 px -> 1.09/1.18/1.27) and leaves placement free.
EMIT_ANNOTATION_FRAGMENTS=False
FRAG_MIN_OCCLUSION_PX=24.0
FRAG_MIN_LENGTH_PX=25.0

# endpoint rule
END_EDGE_PX = 0                 # extra band beyond margin considered "edge"
END_TOUCH_EXTRA_PX = 0          # touch radius padding beyond thickness/2
END_EXTEND_MAX_STEPS = 1000     # extend attempts
END_TRIM_MIN_PTS = 10           # trim floor
ENFORCE_ENDPOINT_RULE = True
SEED_FIRST_FROM_EDGE = True
# Real samples do have some genuinely frayed free tips: the manual annotation
# has ~5.5% of traced endpoints ending in open background. Enforcing the rule
# 100% of the time is therefore stricter than reality.
P_FREE_END = 0.0

# orientation bins / outputs
#   HEADING_MODE "bins"       : seed heading = bin centre +/- BIN_JITTER_FRAC*BIN_WIDTH,
#                               i.e. only 6 discrete headings (legacy behaviour)
#   HEADING_MODE "continuous" : seed heading uniform on [0, 2pi)
# The 6 bins are an OUTPUT labelling of local tangent (see iter_branch_runs);
# they should not constrain the headings that get drawn.
HEADING_MODE="bins"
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
INSTANCES_DIR=os.path.join(ORIENT_ROOT,"instances")

def set_orient_root(path):
    global ORIENT_ROOT, MERGE_FULL_DIR, MERGE_FULL_COLOR_DIR, MERGE_LINES_DIR, BRANCH_DIRS, STATS_DIR, INSTANCES_DIR
    ORIENT_ROOT=str(path)
    MERGE_FULL_DIR=os.path.join(ORIENT_ROOT,"merge_full")
    MERGE_FULL_COLOR_DIR=os.path.join(ORIENT_ROOT,"merge_full_color")
    MERGE_LINES_DIR=os.path.join(ORIENT_ROOT,"merge_lines")
    BRANCH_DIRS=[os.path.join(ORIENT_ROOT,f"branch_{k}") for k in range(1,NUM_BRANCHES+1)]
    STATS_DIR=os.path.join(ORIENT_ROOT,"stats")
    INSTANCES_DIR=os.path.join(ORIENT_ROOT,"instances")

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
        "WIDTH_MODE":"uniform", "CURV_MODE":"range", "P_FREE_END":0.0,
        "CURV_STD_MAX_RAD":None, "MAX_NET_TURN_TURNS":None,
        "HEADING_MODE":"bins", "LIMIT_MAX_STACK":True, "EMIT_ANNOTATION_FRAGMENTS":False,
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
        "WIDTH_MODE":"uniform", "CURV_MODE":"range", "P_FREE_END":0.0,
        "CURV_STD_MAX_RAD":None, "MAX_NET_TURN_TURNS":None,
        "HEADING_MODE":"bins", "LIMIT_MAX_STACK":True, "EMIT_ANNOTATION_FRAGMENTS":False,
        "orient_subdir":"unet_orientation_7",
    },
    # Calibrated against the single manually annotated 1.66 um image
    # (Datasets/processed/B58-B3-S2_100_..._1.66_um__manual). Every value below
    # that differs from legacy_0 was measured, not guessed -- see
    # tools/cnt_geom_stats.py for the measurement code.
    "fov_1p66":{
        "N_IMAGES":50, "IMG_SIZE":(1024,1536), "SEED":123,
        # no magnification jitter: the whole point of an FOV-locked dataset
        "ZOOM_RANGE":(1.0,1.0), "SCALE_WIDTH_WITH_ZOOM":False, "SCALE_LENGTH_WITH_ZOOM":False,
        # Shorter physical bundles: with 1000-2000 px bundles a 256 px window
        # is dominated by a few long coherent runs and the local nematic order
        # sits at 0.327 against the GT's 0.289. At (300,900) it is 0.282.
        "BASE_LENGTH_RANGE":(300,900),
        "WIDTH_MODE":"lognormal", "WIDTH_MEDIAN_PX":12.84,
        "WIDTH_LOGNORM_SIGMA":0.229, "WIDTH_CLIP_PX":(5.0,25.0),
        "BASE_WIDTH_RANGE":(5.0,25.0),          # only used for reporting
        "STEP_PX":2.0, "MARGIN_OFFSET":6, "CURV_MAX_DEG_PER_STEP":3.0,
        "P_LOOPY":0.0,
        "CURV_MODE":"width_coupled",
        "CURV_STD_MEDIAN_RAD":np.deg2rad(0.28),   # swept to hit GT k_rms; lower than
                                                  # before because the OU now starts stationary
        "CURV_WIDTH_REF_PX":12.84, "CURV_WIDTH_EXP":-0.95, "CURV_STD_LOGSIG":0.55,
        "CURV_STD_MAX_RAD":np.deg2rad(1.2),       # ceiling on the thin-bundle tail
        "MAX_NET_TURN_TURNS":0.5,                 # 180 deg; GT max is 156 deg
        "CORR_STEPS_STRAIGHT_RANGE":(80,220),
        "TARGET_EMPTY_FRACTION":0.561,          # GT coverage 0.4395
        "MAX_ACCEPTED_BUNDLES":4000, "MAX_PLACEMENT_TRIES":60,
        "UNIFORMITY_GRID":(32,32), "UNIFORMITY_ALPHA":3.0,
        "HEADING_MODE":"continuous",
        "EMIT_ANNOTATION_FRAGMENTS":True,
        "FRAG_MIN_OCCLUSION_PX":24.0, "FRAG_MIN_LENGTH_PX":25.0,
        # The hard per-pixel stack cap is OFF. A veto on "this bundle would
        # cross an already-stacked pixel" preferentially accepts bundles that
        # run PARALLEL to their neighbours (they fit in the gaps) and rejects
        # ones that cross them, which produces strong local nematic ordering.
        # Measured excess over a per-instance rotation null: +0.104 with the
        # cap at K=2, -0.015 with it off (GT -0.009). Real bundles drape over
        # each other; they do not avoid each other.
        "LIMIT_MAX_STACK":False,
        "MAX_STACK_PER_PIXEL":6,                # unused while LIMIT_MAX_STACK is False
        "ENABLE_HOLE_FILL_PASS":True, "HOLE_FILL_ITERS":400,
        "HOLE_FILL_MIN_RADIUS_PX":10,
        "ENFORCE_ENDPOINT_RULE":True, "P_FREE_END":0.10, "SEED_FIRST_FROM_EDGE":True,
        "orient_subdir":"1p66micron_cal",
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
        "WIDTH_MODE":"uniform", "CURV_MODE":"range", "P_FREE_END":0.0,
        "CURV_STD_MAX_RAD":None, "MAX_NET_TURN_TURNS":None,
        "HEADING_MODE":"bins", "LIMIT_MAX_STACK":True, "EMIT_ANNOTATION_FRAGMENTS":False,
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
    for d in [ORIENT_ROOT,MERGE_FULL_DIR,MERGE_FULL_COLOR_DIR,MERGE_LINES_DIR,STATS_DIR,INSTANCES_DIR,*BRANCH_DIRS]:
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

def sample_width(width_range):
    """Bundle width in px. Lognormal mode is calibrated to the manual annotation."""
    if WIDTH_MODE=="lognormal":
        w=float(np.random.lognormal(mean=np.log(WIDTH_MEDIAN_PX), sigma=WIDTH_LOGNORM_SIGMA))
        return float(np.clip(w, WIDTH_CLIP_PX[0], WIDTH_CLIP_PX[1]))
    return float(np.random.uniform(*width_range))

def sample_curv_std(width_px):
    """Per-step curvature std (rad). Wider bundles bend less (measured exponent)."""
    if CURV_MODE!="width_coupled":
        return float(np.random.uniform(*CURV_STD_STRAIGHT_RANGE))
    scale=(max(1e-3,float(width_px))/float(CURV_WIDTH_REF_PX))**float(CURV_WIDTH_EXP)
    jitter=float(np.exp(np.random.randn()*float(CURV_STD_LOGSIG)))
    val=float(CURV_STD_MEDIAN_RAD)*scale*jitter
    return val if CURV_STD_MAX_RAD is None else min(val, float(CURV_STD_MAX_RAD))

def axis_is_valid(axis):
    """Reject degenerate steps, fold-backs, and over-wound axes.

    The net-turn test is applied to the FULL assembled axis, after the endpoint
    rule has extended it. generate_path and extend_from_endpoint each carry
    their own turn budget, so without this check their sum can exceed the limit.
    """
    if axis is None or len(axis)<2: return False
    d=np.diff(np.asarray(axis,np.float64),axis=0)
    seg=np.hypot(d[:,0],d[:,1])
    if np.any(seg < AXIS_MIN_STEP_FRAC*float(STEP_PX)): return False
    if len(seg)<2: return True
    th=np.arctan2(d[:,1],d[:,0])
    dth=(np.diff(th)+np.pi)%(2*np.pi)-np.pi
    if np.max(np.abs(np.degrees(dth))) > float(CURV_MAX_DEG_PER_STEP)+float(AXIS_MAX_TURN_SLACK_DEG):
        return False
    if MAX_NET_TURN_TURNS is not None:
        if abs(np.degrees(dth.sum())) > 360.0*float(MAX_NET_TURN_TURNS): return False
    return True

def emit_annotation_fragments(recs, H, W):
    """Decompose deposited bundles the way a human annotator would trace them.

    The mask is the physical union of whole bundles, but a person tracing that
    image follows a bundle through a short occlusion and breaks the trace at a
    long one. That convention -- not any physical exclusion -- is what makes the
    manual annotation's stack ratio (1.182) sit BELOW the value for independent
    random placement (~1.32). Modelling it explicitly reproduces the instance
    statistics (count, stack ratio, coordination, segment length) without
    imposing a placement veto, which is what caused the nematic ordering.

    Bundles are processed newest-first so `later` is the union of everything
    deposited on top of the current bundle.
    """
    n=len(recs)
    if n==0: return []
    later=np.zeros((H,W),bool)
    out=[]
    min_occ=float(FRAG_MIN_OCCLUSION_PX)
    min_len=float(FRAG_MIN_LENGTH_PX)
    for i in range(n-1,-1,-1):
        r=recs[i]; axis=np.asarray(r["axis"],np.float32)
        if axis.shape[0]>=2:
            xi=np.clip(np.round(axis[:,0]).astype(int),0,W-1)
            yi=np.clip(np.round(axis[:,1]).astype(int),0,H-1)
            occ=later[yi,xi]
            # mark vertices inside an occluded run long enough to break a trace
            brk=np.zeros(len(occ),bool)
            s=None
            for t in range(len(occ)+1):
                if t<len(occ) and occ[t]:
                    if s is None: s=t
                else:
                    if s is not None and (t-s)*float(STEP_PX)>=min_occ:
                        brk[s:t]=True
                    s=None
            start=None
            for t in range(len(brk)+1):
                if t<len(brk) and not brk[t]:
                    if start is None: start=t
                else:
                    if start is not None and t-start>=2:
                        seg=axis[start:t]
                        d=np.diff(seg,axis=0)
                        if float(np.hypot(d[:,0],d[:,1]).sum())>=min_len:
                            out.append({"axis":seg.copy(),"width":float(r["width"]),
                                        "branch":int(r["branch"]),"parent":int(i)})
                    start=None
        tmp=np.zeros((H,W),np.uint8); draw_poly(tmp,r["axis"],255,int(r["stroke"]))
        later |= (tmp>MASK_BINARIZE_THR)
    out.reverse()
    return out

def instance_color(idx):
    """A distinct, deterministic BGR colour per instance (golden-angle hue)."""
    h=int((idx*0.61803398875*180.0)%180.0)
    hsv=np.uint8([[[h, 235, 255]]])
    b,g,r=cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR)[0,0]
    return (int(b),int(g),int(r))

def branch_of_tangent(dx,dy):
    """Orientation bin of a local tangent, folded to [0, pi)."""
    a=float(np.arctan2(dy,dx))%np.pi
    return int(min(NUM_BRANCHES-1, int(a/BIN_WIDTH)))

def iter_branch_runs(axis_f):
    """Yield (bin_index, sub_polyline) for maximal runs of constant tangent bin.

    Assigning a whole bundle to the bin it was seeded in is wrong as soon as the
    bundle curves: its far end can be a full bin or more away from its start.
    """
    axis_f=np.asarray(axis_f,np.float32)
    if len(axis_f)<2: return
    d=np.diff(axis_f,axis=0)
    bins=[branch_of_tangent(dx,dy) for dx,dy in d]
    start=0
    for i in range(1,len(bins)+1):
        if i==len(bins) or bins[i]!=bins[start]:
            seg=axis_f[start:i+1]
            if len(seg)>=2:
                yield bins[start], seg
            start=i

def draw_branch_segments(branch_masks, axis_f, thickness):
    for k,seg in iter_branch_runs(axis_f):
        draw_poly(branch_masks[k], seg, 255, thickness)

def draw_poly(img, axis_f, color, thickness):
    s=1<<int(SHIFT_BITS)
    pts=np.round(np.asarray(axis_f,np.float32)*s).astype(np.int32)
    cv2.polylines(img,[pts],False,color,thickness=int(thickness),lineType=cv2.LINE_AA,shift=int(SHIFT_BITS))

def raster_mask(axis_f,H,W,th):
    tmp=np.zeros((H,W),np.uint8); draw_poly(tmp,axis_f,255,th)
    return tmp>MASK_BINARIZE_THR

def stroke_thickness(width_px):
    """cv2 thickness that renders a `width_px`-wide stroke after binarising."""
    return max(1,int(round(float(width_px)-float(RENDER_WIDTH_BIAS_PX))))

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
    # Start the OU curvature from its STATIONARY distribution, not 0.
    # With corr_steps of 80-220 and GT-length filaments (~65 steps) a walk
    # started at 0 never leaves the transient, which halves both the RMS
    # curvature and the net turn relative to the process it is meant to be.
    kappa=float(np.random.randn()*curv_std); total_turn=0.0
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

    # A bare append here would duplicate pts[0] and leave a zero-length segment,
    # which makes the endpoint heading undefined and can fold the path back on
    # itself. Step along the current heading instead.
    if len(pts)<2:
        pts.append((x+step*np.cos(theta), y+step*np.sin(theta)))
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
    # Start the OU curvature from its STATIONARY distribution, not 0.
    # With corr_steps of 80-220 and GT-length filaments (~65 steps) a walk
    # started at 0 never leaves the transient, which halves both the RMS
    # curvature and the net turn relative to the process it is meant to be.
    kappa=float(np.random.randn()*curv_std); total_turn=0.0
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
                          stop_turns, stop_self, self_dist, check_every,
                          p_free=0.0):
    r_touch = int(max(1, int(thickness/2) + int(END_TOUCH_EXTRA_PX)))
    existing_u8 = (existing_cov_bool.astype(np.uint8) * 255)
    touch_mask = touch_mask_from_existing(existing_u8, r_touch)

    if axis is None or axis.shape[0] < 2: return None

    # Real bundles do fray: leave a fraction of ends unenforced so the mask
    # keeps the free-tip rate seen in the manual annotation.
    free_tail = float(p_free) > 0.0 and np.random.rand() < float(p_free)
    free_head = float(p_free) > 0.0 and np.random.rand() < float(p_free)

    if not free_tail and not endpoint_ok(axis[-1], touch_mask, H, W, margin):
        th = heading_from_end(axis, "tail")
        axis = extend_from_endpoint(H,W,axis,"tail",th,step_px,curv_std,curv_max_deg,margin,corr_steps,
                                    stop_turns, stop_self, self_dist, check_every, touch_mask, END_EXTEND_MAX_STEPS)
        if not endpoint_ok(axis[-1], touch_mask, H, W, margin):
            axis = trim_until_ok(axis, "tail", touch_mask, H, W, margin)
            if axis is None: return None

    if not free_head and not endpoint_ok(axis[0], touch_mask, H, W, margin):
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
            if HEADING_MODE=="continuous":
                theta = float(np.random.uniform(0.0, 2.0*np.pi))
            else:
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
            width_f=sample_width(wr)          # intended, physical bundle width
            thick=stroke_thickness(width_f)   # cv2 thickness that renders it
            lth=max(1,int(LINES_THICKNESS))

            loopy=(np.random.rand()<P_LOOPY)
            if loopy:
                curv_std=float(np.random.uniform(*CURV_STD_LOOPY_RANGE))
                cs=float(np.random.uniform(*CORR_STEPS_LOOPY_RANGE))
                stop_turns=LOOPY_STOP_AFTER_TURNS; stop_self=True
                self_dist=max(float(LOOPY_SELF_DIST_PX), float(thick)*1.25)
                check=LOOPY_SELF_CHECK_EVERY
            else:
                curv_std=sample_curv_std(width_f)
                cs=float(np.random.uniform(*CORR_STEPS_STRAIGHT_RANGE))
                # Loose runaway guard only. Stopping exactly at the cap would
                # pile paths up at the limit, so the real shaping is done by
                # rejecting over-wound axes in axis_is_valid().
                stop_turns=(None if MAX_NET_TURN_TURNS is None else 1.5*float(MAX_NET_TURN_TURNS))
                stop_self=False
                self_dist=float(LOOPY_SELF_DIST_PX); check=LOOPY_SELF_CHECK_EVERY

            axis=generate_path(H,W,theta,target_len,STEP_PX,curv_std,CURV_MAX_DEG_PER_STEP,margin,cs,(sx,sy),
                               stop_turns, stop_self, self_dist, check)
            if axis.shape[0]<2: continue

            if ENFORCE_ENDPOINT_RULE:
                axis = enforce_endpoint_rule(axis,H,W,margin,existing_cov,thick,
                                             STEP_PX,curv_std,CURV_MAX_DEG_PER_STEP,cs,
                                             stop_turns, stop_self, self_dist, check,
                                             p_free=P_FREE_END)
                if axis is None or axis.shape[0]<2: continue

            if VALIDATE_AXIS and not axis_is_valid(axis): continue

            m=raster_mask(axis,H,W,thick); area=int(m.sum())
            if area==0: continue
            if LIMIT_MAX_STACK and np.any(cov[m] >= max_stack): continue
            if prefer_new:
                new=int((m & (cov==0)).sum())
                if new < 0.15*area: continue

            accepted += 1
            cov[m] += 1

            draw_poly(full,  axis, 255, thick)
            draw_poly(lines, axis, 255, lth)

            # Orientation bins follow the LOCAL tangent, not the seed heading:
            # a curved bundle spans several bins along its length.
            branch_th = lth if BRANCH_AS_LINES else thick
            draw_branch_segments(bm, axis, branch_th)

            # merge_full_color shows the instances AS GENERATED: one whole
            # bundle gets one distinct colour, so the image reads as an instance
            # map. It is NOT an orientation map -- only branch_* is binned, and
            # that is cut up by local tangent.
            d0 = axis[-1] - axis[0]
            b_dom = branch_of_tangent(float(d0[0]), float(d0[1]))
            draw_poly(fullc, axis, instance_color(len(recs)), thick)

            # `width` is the intended (rendered) width, not the cv2 thickness,
            # so that measurement compares like with like against the GT.
            recs.append({"branch":int(b_dom), "seed_branch":int(b),
                         "axis":axis.copy(), "width":float(width_f),
                         "stroke":int(thick)})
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

    # Per-instance centrelines in the same schema as the FiberAnnotator manual
    # annotation (Datasets/processed/<sample>__manual/*_centerlines.json), so
    # tools/cnt_geom_stats.py measures synthetic and real with one code path.
    export = emit_annotation_fragments(recs,H,W) if EMIT_ANNOTATION_FRAGMENTS else recs
    jwrite(os.path.join(INSTANCES_DIR, f"{base}_instances.json"), {
        "image_shape_rc":[int(H),int(W)],
        "default_width_px":float(np.median([r["width"] for r in export])) if export else 0.0,
        "source":"generate_unet_orientation_training_data.py",
        "preset":ACTIVE_PRESET, "zoom":float(zoom),
        "instance_kind":("annotation_fragments" if EMIT_ANNOTATION_FRAGMENTS else "whole_bundles"),
        "n_deposited_bundles":int(len(recs)),
        "filaments":[{"id":int(n+1), "branch":int(r["branch"]),
                      "width_px":float(r["width"]),
                      "centerline_xy":np.round(r["axis"],3).tolist()}
                     for n,r in enumerate(export)],
    })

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
        "p_free_end":        float(P_FREE_END),
        "hole_fill_pass":    bool(ENABLE_HOLE_FILL_PASS),
        "width_mode":        str(WIDTH_MODE),
        "width_median_px":   float(WIDTH_MEDIAN_PX),
        "width_lognorm_sigma": float(WIDTH_LOGNORM_SIGMA),
        "width_clip_px":     list(WIDTH_CLIP_PX),
        "curv_mode":         str(CURV_MODE),
        "curv_std_median_deg_per_step": float(np.degrees(CURV_STD_MEDIAN_RAD)),
        "curv_width_ref_px": float(CURV_WIDTH_REF_PX),
        "curv_width_exp":    float(CURV_WIDTH_EXP),
        "curv_std_logsig":   float(CURV_STD_LOGSIG),
        "heading_mode":      str(HEADING_MODE),
        "limit_max_stack":   bool(LIMIT_MAX_STACK),
        "mask_binarize_thr": int(MASK_BINARIZE_THR),
        "render_width_bias_px": float(RENDER_WIDTH_BIAS_PX),
        "curv_std_max_deg_per_step": (None if CURV_STD_MAX_RAD is None else float(np.degrees(CURV_STD_MAX_RAD))),
        "max_net_turn_turns": (None if MAX_NET_TURN_TURNS is None else float(MAX_NET_TURN_TURNS)),
        "validate_axis":     bool(VALIDATE_AXIS),
        "corr_steps_straight_range": list(CORR_STEPS_STRAIGHT_RANGE),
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
