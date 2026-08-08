# Calibrating the 1.66 µm mask generator against the manual annotation

Reference: `Datasets/processed/annotations/B58-B3-S2_100_Electron_TLD_Custom_1.66_um__manual`
(FiberAnnotator output — 280 filament instances + 16 blobs, 1024×1536).

Measurement code: `tools/calibration/cnt_geom_stats.py`.
Reports: `Datasets/processed/calibration/report/{before,after,before_split,after_split}/`.

---

## How the comparison is made apples-to-apples

Three measurement decisions carry the whole analysis.

**1. One code path for both sides.** The generator now writes per-instance
centrelines (`instances/*_instances.json`) in the same schema as the
annotator's `_centerlines.json`. Both sources load into the same `Sample`
object, so every descriptor is computed by identical code. GT instance masks
come from the overlap-preserving `_multilabel.npz`, never from our renderer.

**2. Curvature must be measured at a fixed arc length.** Whole-path RMS
curvature is strongly length-biased (Spearman ρ(L, k_rms) = −0.58 in the GT),
and GT traces are ~5× shorter than generated bundles, so a naive comparison is
meaningless. `curvature_windowed` evaluates RMS curvature over sliding 100 px
(or 40 px) windows instead. The conclusion flips sign depending on which you
use, so this is not a detail.

**3. Coordinate precision matters.** Rounding centrelines to 0.1 px doubles the
measured curvature of a known R = 500 px arc (0.0040 vs the true 0.0020 rad/px).
The generator writes 3 decimals; the GT is full precision. Verified with a
synthetic-arc noise-floor test.

**4. Tracing convention.** A human annotator stops tracing where a filament
disappears under another and restarts on the far side, so GT "filaments" are
inter-crossing *segments*, not whole bundles: median GT arc length is 132 px,
and 83% of GT endpoints land on another filament. The generator draws whole
bundles. `split_at_crossings` cuts **both** sides at crossings; after that the
GT decomposes 280 → 818 segments of median 40 px and the comparison becomes
convention-free. This is why the generator was **not** shortened to 132 px —
doing so would have manufactured free ends that do not exist in the sample.

---

## What the ground truth actually says

| Property | Value | How measured |
|---|---|---|
| Coverage (union of filaments) | **0.4395** | `_multilabel.npz` union |
| Stack ratio (Σ instance px / union) | **1.182** | same |
| Width | **lognormal**, median **12.85 px**, σ = 0.229 | `_centerlines.json` `width_px`; lognormal(loc=0) fit KS = 0.029, **p = 0.97** (beats gamma 0.037, normal 0.070) |
| RMS curvature (100 px window) | **0.00162 rad/px** (0.093°/px) | `curvature_windowed` |
| Tortuosity | median 1.006, p90 1.06 | arc / chord |
| Endpoints: edge / touching / **free** | 0.116 / 0.829 / **0.055** | 8 px edge band, 6 px touch radius |
| Segment length between crossings | median 40 px | after `split_at_crossings` |

### Width → curvature coupling: confirmed, and quantified

The hypothesis was that thicker bundles resist bending. It holds, but only
under a length-controlled measurement:

* Spearman ρ(width, k_window) = **−0.184 to −0.190**, p from 1.8e−18 to 6.1e−7,
  **stable across 40/60/100 px windows**.
* Median curvature drops ~2× from the thinnest to the thickest width quartile
  (ratio q4/q1 ≈ 0.50).
* Log-log slope **d ln k / d ln w = −0.95**, again stable across all three
  window sizes.

Two honest caveats. First, on the *raw* whole-path k_rms the relationship is
not significant (ρ = −0.088, p = 0.24) and partialling on length flips it
positive — the effect is only visible once the length bias is removed. Second,
−0.95 is far shallower than solid-beam bending theory (κ ∝ w⁻⁴). The generator
uses the **measured** exponent, not the theoretical one.

Before calibration, synthetic width and curvature were drawn independently
(synthetic log-log slope −0.007, ρ = −0.027, p = 0.41).

### Net turning: matching the median is not enough

Matching median curvature left the *tail* unconstrained, and an
Ornstein–Uhlenbeck curvature process is persistent — with a correlation length
of 80–220 steps nothing stopped a bundle from turning the same way for its
whole length and spiralling into overlapping loops. The medians agreed while
the tail was badly wrong:

| | manual GT | first calibrated attempt |
|---|---|---|
| median \|net turn\| | 16.9° | 16.7° ✓ |
| p99 \|net turn\| | 131° | 419° ✗ |
| max \|net turn\| | **156°** | **853°** (2.4 full loops) ✗ |
| fraction > 180° | 0.000 | 0.046 ✗ |
| fraction > 360° | 0.000 | 0.013 ✗ |
| max windowed curvature | 0.027 rad/px (r = 38 px) | 0.248 rad/px (r = **4 px**) ✗ |

A 4 px radius of curvature is smaller than the bundle's own width — physically
impossible. Two separate defects were behind this:

1. **No bound on net turning.** Fixed with `MAX_NET_TURN_TURNS = 0.5` (180°;
   GT max is 156°). The in-path stop is deliberately loose (1.5× the cap) and
   acts only as a runaway guard — the distribution is shaped by *rejecting*
   over-wound axes in `axis_is_valid`, because stopping exactly at the cap
   piles paths up at 180° instead of reproducing the GT's smooth tail.
   The cap is applied to the **assembled** axis: `generate_path` and
   `extend_from_endpoint` each carried their own turn budget, so their sum
   could reach 360° even with each one individually limited.
2. **A fold-back artefact.** `generate_path`'s `if len(pts)<2: pts.append((x,y))`
   fallback duplicated the first point, leaving a zero-length segment. The
   endpoint heading at a zero-length segment is undefined, so the endpoint-rule
   extension could march straight back along the path — producing a genuine
   180° reversal within 4 px. Fixed by stepping along the current heading
   instead, plus an `axis_is_valid` guard that rejects any degenerate step or a
   heading change larger than the per-step curvature clip can produce.

After the fix, over 561 bundles: median 15.7°, p90 88°, p99 152°, max 173°,
zero loops, max windowed curvature 0.019 rad/px (r = 53 px).

### The renderer does not draw the width you ask for

`cv2.polylines(..., thickness=t, lineType=LINE_AA)` produces a stroke wider
than `t`. Measured over t = 5…25, with no slope error:

| binarisation | rendered width |
|---|---|
| `> 0` | t + **4.0** px |
| `> 127` | t + **2.0** px |

FiberAnnotator's own rasteriser is faithful (rendered / nominal = 0.98), so
calibrating the generator's *nominal* width parameter against the annotator's
*nominal* `width_px` silently left the delivered masks ~25% too thick. Worse,
the generator's internal coverage and stack accounting binarised at `> 0` while
every downstream consumer binarises at `> 127`, so it hit its coverage target
on a mask 4 px per bundle wider than the one it shipped.

One fix — subtract the bias at draw time and do all accounting at `> 127` —
corrected three symptoms at once:

| | before | after | GT |
|---|---|---|---|
| rendered / nominal width | 1.25 | **1.01** | 0.98 |
| width, area/length estimator | — | **13.66** | 13.46 (KS 0.111) |
| delivered coverage (`>127`) | 0.4141 | **0.4413** | 0.4395 |
| segments after crossing split | 565 / image | **846 / image** | 818 |

The crossing-density shortfall was a *consequence* of the width bias: bundles
25% too fat reach the coverage target with too few of them.

A matching inconsistency was fixed downstream — `train_nnunet_lines.py` used
`MASK_THRESHOLD = 1` (i.e. `> 0`) while the CycleGAN binarises at `> 127`, so
nnU-Net's labels were 4 px per bundle wider than the masks the CycleGAN was
trained against. It now uses 128.

Note on estimators: median `2*DT` along the skeleton is quantised and biased
low; it suggested a 10% residual width gap that the unbiased area/length
estimator shows is only 1.5%. Prefer area/length.

### The placement rule was creating fake nematic ordering

Real CNT networks at this FOV are locally isotropic; the generator's were not.
Measured as the pixel-level nematic order parameter S over 256 px windows,
against a **per-instance rotation null** (each instance rigidly rotated about
its own centroid, which destroys placement correlations while preserving
counts, lengths and widths — the null is essential because S has a floor that
depends on instance count and length):

| | S | rotation null | excess |
|---|---|---|---|
| manual GT | 0.289 | 0.299 | **−0.010** |
| generator, stack cap K=2 | 0.442 | 0.338 | **+0.104** |
| generator, stack cap OFF | 0.302 | 0.317 | **−0.015** |
| generator, stack cap K=6 | 0.302 | 0.317 | −0.015 (identical) |

**The hard per-pixel stack cap caused all of it.** A veto of the form "reject
this bundle if any pixel it covers is already stacked K deep" preferentially
accepts bundles that run *parallel* to their neighbours — they fit in the gaps
— and rejects the ones that cross them. That is alignment feedback, and it is
self-reinforcing. Removing the veto removes the artefact entirely.

Note K=6 is bit-identical to no cap: at coverage 0.44 it never binds. So the
older `legacy_0` dataset had no *feedback* artefact, but it was still visibly
ordered — that part was raw geometry, from bundles far longer than the GT's.

Two further changes follow from the same reasoning:

* **Continuous headings.** Seeds were quantised to 6 discrete angles
  (`theta = b*30° + 15° ± 6°`). The 6 bins are an *output* labelling of local
  tangent; they should never have constrained what gets drawn.
* **Shorter physical bundles**, `BASE_LENGTH_RANGE` 1000–2000 → **300–900 px**.
  With very long bundles a 256 px window is dominated by a few coherent runs
  and S sits at 0.327 regardless of placement; at 300–900 it is 0.282 against
  the GT's 0.289.

### Stack ratio is a tracing convention, not physics

The GT's stack ratio of 1.182 sits *below* the value for independent random
placement (−ln(1−0.44)/0.44 ≈ 1.32). That is not evidence of exclusion — it is
how a person traces. An annotator follows a bundle through a short occlusion
but breaks the trace at a long one, so the traced instances overlap less than
the material does.

Modelling that explicitly (`EMIT_ANNOTATION_FRAGMENTS`) sets the stack ratio
with one knob and removes the entire motivation for the placement veto. The
delivered `merge_full` mask is still the physical union of whole bundles; only
the exported `instances/*.json` are decomposed, by depth-ordered occlusion:
process bundles newest-first, break a trace only where it disappears under
later bundles for ≥ `FRAG_MIN_OCCLUSION_PX` (24 px), drop fragments shorter
than 25 px. **The fragment threshold therefore affects only the instance
statistics, never the masks the pipeline consumes.**

This moved coordination number from 12 → 5 (GT 4), stack ratio 1.243 → 1.140,
and free-end fraction 0.051 → 0.031.

### A curvature process that never reached its own stationary state

`generate_path` initialised the Ornstein–Uhlenbeck curvature at `kappa = 0`.
With a correlation length of 80–220 steps and GT-length filaments (~65 steps),
the walk never leaves the transient, so both RMS curvature and net turn came
out systematically low. Now initialised from the stationary distribution,
`kappa ~ N(0, curv_std)`. The curvature scale had to drop from 0.33 to
0.28 °/step to compensate.

### Termination: the hard rule is stricter than reality

5.5% of GT endpoints end in open background — genuine frayed tips. The
generator's endpoint rule was previously either off (`legacy_0`) or a hard 100%
rule (`current`); it is now enforced with a `P_FREE_END = 0.10` per-end
escape hatch, which lands at 7.3% free ends against the GT's 5.5%.

---

## What changed in the generator

New preset **`fov_1p66`** in `tools/generate_unet_orientation_training_data.py`.
Every value below was measured, not guessed.

| Knob | Before (`legacy_0` @ 1.66 µm) | After (`fov_1p66`) |
|---|---|---|
| Canvas | 1094×1536 | **1024×1536** (annotated geometry; exact 2×3 512 px tiling) |
| Zoom | 1.5–2.5 per image | **1.0** (no magnification jitter in an FOV-locked set) |
| Width | uniform over 1–8 px × zoom | **lognormal**(median 12.84, σ 0.229), clipped 5–25 |
| Curvature | uniform 0.02–0.25°/step, independent of width | **width-coupled**: 0.33°/step × (w/12.84)^−0.95 × lognormal(0, 0.55) |
| Max stack/pixel | 6 | **2** |
| Target coverage | 0.50 | **0.439** |
| Endpoint rule | off | **on, with 10% free-end allowance** |
| Net turn | unbounded (loops up to 853°) | **≤ 180°**, enforced by rejection |
| Axis validity | none | degenerate-step and fold-back rejection |
| Orientation bins | whole bundle → its seed bin | **per-segment, by local tangent** |

New machinery: `sample_width`, `sample_curv_std`, `axis_is_valid`,
`iter_branch_runs` / `draw_branch_segments`, `P_FREE_END`, per-instance
centreline export, and the new knobs recorded in `generation_params.yaml`.
The `current` / `legacy_0` / `legacy_2` presets are behaviourally untouched and
now declare the new keys explicitly so preset switching cannot leak state.

### Orientation bins

`branch_1..6` previously received a whole bundle drawn into the single bin the
bundle was *seeded* in. That is wrong as soon as a bundle curves — with turns
of up to 156° a bundle spans several 30° bins along its length, so the
per-branch masks did not actually represent local orientation.
`iter_branch_runs` now splits each polyline into maximal runs of constant
tangent bin and draws each run into its own branch mask.

`merge_full_color` is deliberately **not** split this way: it shows the
instances as generated, one whole bundle in one colour (that of its overall
chord orientation). Only `branch_*` is cut up by local tangent.

These outputs are not consumed by the CycleGAN → nnU-Net pipeline as it stands;
the fix is for correctness of the orientation products themselves.

---

## Results

Two-sample KS and Wasserstein against the manual annotation. "BEFORE" is the
`legacy_0` parameterisation that produced `Datasets/raw/masks/1p66micron`;
"AFTER" is `fov_1p66` (`Datasets/raw/masks/1p66micron_cal`, 60 images).

### Final state

| Metric | GT | BEFORE | AFTER | KS before | KS after |
|---|---|---|---|---|---|
| width (px) | 12.85 | 9.00 | **13.06** | 0.494 | **0.057** (p = 0.36, indistinguishable) |
| coordination number | 4 | 19 | **5** | 0.586 | **0.111** |
| RMS curvature, 100 px window | 0.0014 | 0.0007 | **0.0018** | 0.318 | **0.120** |
| arc length (px) | 132 | 646 | **180** | 0.590 | **0.161** |
| tortuosity | 1.0061 | 1.0030 | 1.0021 | 0.220 | 0.248 |

| Network scalar | GT | BEFORE | AFTER |
|---|---|---|---|
| coverage fraction | 0.4395 | 0.5023 | **0.4330** |
| stack ratio | 1.182 | 1.370 | **1.140** |
| local nematic order S | 0.289 | 0.362 | **0.282** |
| S excess over rotation null | −0.010 | +0.020 | **+0.030** |
| free-end fraction | 0.016 | 0.263 | **0.031** |
| instances per image | 280 | 130 | **234** |

### Split at crossings (tracing-convention invariant)

| Metric | GT | BEFORE | AFTER | KS before | KS after |
|---|---|---|---|---|---|
| segment length (px) | 40.0 | 28.1 | **44.1** | 0.190 | **0.130** |
| width (px) | 13.35 | 9.00 | **13.00** | 0.516 | **0.149** |
| tortuosity | 1.0002 | 1.0000 | 1.0002 | 0.420 | **0.052** (p = 0.15, indistinguishable) |
| RMS curvature | 0.0020 | 0.0007 | **0.0016** | 0.446 | **0.258** |
| endpoints edge / touch / free | .036/.945/.019 | .027/.944/.029 | .060/.929/.011 | | |

Width–curvature coupling is now reproduced: synthetic log-log slope **−1.036**
(GT −0.95), ρ = −0.316 (GT −0.184).

Figures: `Datasets/processed/calibration/report/after/distributions.png`
(six overlaid histograms) and `.../visual_before_after.png` (real SEM | GT mask
| synthetic before | synthetic after, matched 512 px crops).

### What is still off

* **Arc length of whole instances (KS 0.46).** Expected and intentional: the
  generator models physical bundles, the annotator traced segments. Under the
  convention-invariant split the KS is 0.13.
* **Crossing density is ~30% low** (565 synthetic segments/image vs 818 in the
  GT) even though coverage and stack ratio match to within 0.5%. The synthetic
  bundles are slightly longer and straighter, so they cross a little less
  often. Would need shorter or more numerous bundles at fixed coverage.
* **n = 1 annotated image.** Every GT number here has an unquantified
  image-to-image error bar. A second annotated image would let the KS
  thresholds be interpreted against a real GT-vs-GT baseline.

---

## Reproducing

```bash
# regenerate the calibrated masks
python tools/generate_unet_orientation_training_data.py \
    --preset fov_1p66 --output 1p66micron_cal --n 60 --seed 2026

# verify against the manual annotation
python tools/calibration/cnt_geom_stats.py --syn Datasets/raw/masks/1p66micron_cal \
    --out Datasets/processed/calibration/report/after
python tools/calibration/cnt_geom_stats.py --syn Datasets/raw/masks/1p66micron_cal \
    --split-at-crossings

# run the legacy descriptor/plot code on the GT
python tools/calibration/cnt_geom_stats.py --emit-npz Datasets/processed/calibration/gt_rasters/gt_descriptors.npz
python tools/calibration/cnt_descriptors.py Datasets/processed/calibration/gt_rasters/gt_descriptors.npz --no-show \
    --save-prefix Datasets/processed/calibration/gt_rasters/desc
```
