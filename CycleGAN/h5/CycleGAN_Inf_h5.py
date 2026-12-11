# CycleGAN_Inf_h5.py
import os
import sys
import glob
import numpy as np

os.environ.setdefault("KERAS_BACKEND", "torch")

import keras  # noqa: E402

if os.environ.get("KERAS_BACKEND", "").lower() == "torch":
    import torch  # noqa: E402
elif os.environ.get("KERAS_BACKEND", "").lower() == "tensorflow":
    import tensorflow as tf  # noqa: F401, E402


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _find_code_dir(start_dir: str) -> str:
    candidates = [
        start_dir,
        os.path.dirname(start_dir),
        os.path.join(os.path.dirname(start_dir), "h5"),
        os.path.join(start_dir, "h5"),
    ]
    for d in candidates:
        if not d or not os.path.isdir(d):
            continue
        if os.path.isfile(os.path.join(d, "CycleGAN.py")) and os.path.isfile(os.path.join(d, "HelperFunctions.py")):
            return d
    raise RuntimeError(
        "Could not locate CycleGAN.py and HelperFunctions.py.\n"
        f"Checked: {candidates}"
    )


CODE_DIR = _find_code_dir(SCRIPT_DIR)

# CODE_DIR is always the scripts folder (h5/); CYCLEGAN_ROOT is one level up.
CYCLEGAN_ROOT = os.path.dirname(CODE_DIR)   # .../CycleGAN
TWO_CYCLEGAN_DIR = CODE_DIR                  # .../CycleGAN/h5 (kept for compat)

if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)


try:
    from CycleGAN import CycleGanModel  # type: ignore
    from CycleGAN import CycleGAN as CycleGANClass  # type: ignore
    import HelperFunctions  # type: ignore
except Exception:
    print("ERROR importing CycleGanModel / CycleGAN / HelperFunctions. Check:")
    print(f"  - CODE_DIR         = {CODE_DIR}")
    print(f"  - CYCLEGAN_ROOT     = {CYCLEGAN_ROOT}")
    print(f"  - TWO_CYCLEGAN_DIR  = {TWO_CYCLEGAN_DIR}")
    raise


def _yaml_safe_load_any_encoding(path: str) -> dict:
    import yaml
    for enc in ("utf-8", "utf-8-sig", "cp1252", "utf-16"):
        try:
            with open(path, "r", encoding=enc) as f:
                return yaml.safe_load(f) or {}
        except UnicodeError:
            continue
    raise RuntimeError(f"Could not decode YAML file: {path}")


def _find_latest_run_checkpoint_h5(model_root: str) -> str:
    if not os.path.isdir(model_root):
        raise RuntimeError(f"No model directory found at {model_root}")

    run_dirs = [d for d in os.listdir(model_root) if os.path.isdir(os.path.join(model_root, d))]
    if not run_dirs:
        raise RuntimeError(f"No run subdirectories in {model_root}")

    latest = sorted(run_dirs)[-1]
    run_path = os.path.join(model_root, latest)

    for fname in ("latest.weights.h5", "model.weights.h5", "final.weights.h5"):
        p = os.path.join(run_path, fname)
        if os.path.isfile(p):
            return p

    hits = sorted(glob.glob(os.path.join(run_path, "*.weights.h5")))
    if hits:
        return hits[0]

    hits = sorted(glob.glob(os.path.join(run_path, "*.h5")))
    if hits:
        return hits[0]

    raise RuntimeError(f"No .weights.h5/.h5 checkpoint found in {run_path}")


def _get_tile_size_from_cfg(cfg: dict) -> tuple[int, int]:
    # Reads config.yaml: tiling: tile_size: [H, W]
    tiling = cfg.get("tiling", {})
    if isinstance(tiling, dict):
        ts = tiling.get("tile_size", None)
        if isinstance(ts, (list, tuple)) and len(ts) == 2:
            return int(ts[0]), int(ts[1])
    return 512, 512


def load_cyclegan_model_h5(model_path: str | None = None) -> keras.Model:
    """
    Weights-only load: rebuild model from config.yaml, then load_weights().

    Expects:
      - model_path endswith .weights.h5 or .h5
      - config.yaml exists either next to the checkpoint or at .../h5/config.yaml

    Notes:
      - We derive root_dir from the checkpoint location to avoid brittle __file__/cwd assumptions.
      - CycleGAN.py uses: base_data = root_dir / cyclegan_subdir / "data"
        with cyclegan_subdir="CycleGAN" and root_dir=CNT_SEM → CNT_SEM/CycleGAN/data.
        Model path: CNT_SEM/CycleGAN/Models/<run>/file.h5 → parents[3] = CNT_SEM. ✓
    """
    from pathlib import Path

    if model_path is None:
        model_root = os.path.join(CYCLEGAN_ROOT, "Models")
        model_path = _find_latest_run_checkpoint_h5(model_root)

    model_path = os.path.abspath(model_path)
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Checkpoint not found: {model_path}")

    lp = model_path.lower()
    if not (lp.endswith(".weights.h5") or lp.endswith(".h5")):
        raise ValueError(f"CycleGAN_Inf_h5.py expects .weights.h5 or .h5, got: {model_path}")

    run_dir = os.path.dirname(model_path)

    cfg_path = os.path.join(run_dir, "config.yaml")
    if not os.path.isfile(cfg_path):
        cfg_path = os.path.join(CODE_DIR, "config.yaml")
    if not os.path.isfile(cfg_path):
        raise RuntimeError(
            "Weights-only checkpoint provided but config.yaml not found.\n"
            f"Tried: {os.path.join(run_dir, 'config.yaml')} and {os.path.join(TWO_CYCLEGAN_DIR, 'config.yaml')}"
        )

    cfg = _yaml_safe_load_any_encoding(cfg_path)

    cyc_cfg = dict(cfg.get("cyclegan", cfg))
    cyc_cfg.pop("dataset_root", None)   # keep inference independent of stale train paths

    tile_h, tile_w = _get_tile_size_from_cfg(cfg)

    root_dir = str(Path(model_path).resolve().parents[3])

    print(f"[CycleGAN_Inf_h5] Building model from config: {cfg_path}")
    print(f"[CycleGAN_Inf_h5] Loading weights: {model_path}")
    print(f"[CycleGAN_Inf_h5] root_dir={root_dir} image_shape={(tile_h, tile_w, 1)}")

    cg = CycleGANClass(
        root_dir=root_dir,
        image_shape=(int(tile_h), int(tile_w), 1),
        allow_memory_growth=True,
        use_gpus_no=(0,),
        config=cyc_cfg,
        inference_only=True,
    )

    model = cg.create_model()
    model.load_weights(model_path)
    return model


def _make_blend_mask(th: int, tw: int, eps: float = 1e-3) -> np.ndarray:
    wy = np.hanning(th).astype(np.float32)
    wx = np.hanning(tw).astype(np.float32)
    mask = np.outer(wy, wx).astype(np.float32)
    mask = np.maximum(mask, eps)
    mask /= (mask.max() + 1e-8)
    return mask[..., None]


def _sliding_window_generate(
    input_img: np.ndarray,
    generator_model,
    tile_h: int,
    tile_w: int,
    overlap: float = 0.5,
) -> np.ndarray:
    H, W, C = input_img.shape
    th, tw = int(tile_h), int(tile_w)

    overlap = float(overlap)
    overlap = max(0.0, min(0.9, overlap))

    sh = max(1, int(th * (1.0 - overlap)))
    sw = max(1, int(tw * (1.0 - overlap)))

    ys = list(range(0, max(H - th, 0) + 1, sh))
    xs = list(range(0, max(W - tw, 0) + 1, sw))
    if ys:
        ys[-1] = max(0, H - th)
    else:
        ys = [0]
    if xs:
        xs[-1] = max(0, W - tw)
    else:
        xs = [0]

    ys = sorted(set(ys))
    xs = sorted(set(xs))

    acc = np.zeros((H, W, C), dtype=np.float32)
    wgt = np.zeros((H, W, C), dtype=np.float32)
    wmask_full = _make_blend_mask(th, tw)

    for y0 in ys:
        for x0 in xs:
            y1 = y0 + th
            x1 = x0 + tw
            tile = input_img[y0:y1, x0:x1, :]

            if tile.shape[0] != th or tile.shape[1] != tw:
                pad_h = th - tile.shape[0]
                pad_w = tw - tile.shape[1]
                pb_h = pad_h // 2
                pa_h = pad_h - pb_h
                pb_w = pad_w // 2
                pa_w = pad_w - pb_w
                tile = np.pad(tile, ((pb_h, pa_h), (pb_w, pa_w), (0, 0)), mode="reflect")

            pred = CycleGanModel.to_numpy_array(generator_model(tile[None, ...], training=False))[0]

            pred_h = min(th, H - y0)
            pred_w = min(tw, W - x0)
            pred = pred[:pred_h, :pred_w, :]
            wmask = wmask_full[:pred_h, :pred_w, :]

            acc[y0:y0 + pred_h, x0:x0 + pred_w, :] += pred * wmask
            wgt[y0:y0 + pred_h, x0:x0 + pred_w, :] += wmask

    return acc / np.maximum(wgt, 1e-8)


def cyclegan_infer_folder(
    files,
    output_directory: str,
    source_domain: str,
    model_path: str | None = None,
    tile_images: bool | None = None,
    min_overlap: float | int = 0.5,
    use_gpu: bool = True,
    invert_images: bool = False,
):
    """Translate every image in a folder (or list of files) with a weights-only CycleGAN checkpoint.

    `source_domain` "A"/"sem" runs gen_a (SEM -> mask), "B"/"mask" runs gen_b
    (mask -> SEM). Inputs are scaled to [-1, 1]; images that differ from the
    generator's fixed patch size are processed with a blended sliding window
    (`min_overlap` as a fraction, or in pixels if >= 1). Outputs are mapped from
    [-1, 1] to 0-255 (no per-image rescaling) and saved under the input file
    names in `output_directory`.
    """
    os.makedirs(output_directory, exist_ok=True)

    model = load_cyclegan_model_h5(model_path=model_path)

    sd = source_domain.strip().lower()
    if sd in ("a", "a2b", "sem"):
        generator_model = model.gen_a
    elif sd in ("b", "b2a", "mask"):
        generator_model = model.gen_b
    else:
        raise ValueError(f"Invalid source_domain: {source_domain}")

    if os.environ.get("KERAS_BACKEND", "").lower() == "torch":
        if use_gpu and torch.cuda.is_available():
            try:
                generator_model.to(torch.device("cuda"))
            except Exception:
                pass
        else:
            try:
                generator_model.to(torch.device("cpu"))
            except Exception:
                pass

    if isinstance(files, (list, tuple)):
        file_names = list(files)
    else:
        file_names = HelperFunctions.get_image_file_paths_from_directory(files)

    in_shape = generator_model.inputs[0].shape
    if in_shape[1] is None or in_shape[2] is None:
        raise RuntimeError("Generator input shape is dynamic (None). This inference expects fixed patch size.")

    tile_h = int(in_shape[1])
    tile_w = int(in_shape[2])
    channels = int(in_shape[3])

    def _needs_tiling(img_shape):
        return (img_shape[0] != tile_h) or (img_shape[1] != tile_w)

    if isinstance(min_overlap, (int, float)) and min_overlap >= 1:
        overlap_frac = float(min_overlap) / float(tile_h)
    else:
        overlap_frac = float(min_overlap)

    if os.environ.get("KERAS_BACKEND", "").lower() == "tensorflow":
        dev_ctx = keras.device("gpu:0" if use_gpu else "cpu:0")
    else:
        class _DummyCtx:
            def __enter__(self_):
                return None

            def __exit__(self_, exc_type, exc_val, exc_tb):
                return False

        dev_ctx = _DummyCtx()

    with dev_ctx:
        for idx, fname in enumerate(file_names):
            inp = HelperFunctions.load_and_preprocess_images(fname, normalization_range=(-1, 1))[0]

            if "a" in source_domain.lower() and invert_images:
                inp = -inp

            H, W, C_in = inp.shape
            if C_in != channels:
                raise ValueError(f"Input channels {C_in} != model channels {channels}")

            if tile_images is None:
                do_tile = _needs_tiling(inp.shape)
            else:
                do_tile = bool(tile_images)

            if do_tile:
                out = _sliding_window_generate(inp, generator_model, tile_h, tile_w, overlap=overlap_frac)
            else:
                if _needs_tiling(inp.shape):
                    raise ValueError(
                        f"Input size {inp.shape[:2]} != patch size {(tile_h, tile_w)} and tile_images=False"
                    )
                out = CycleGanModel.to_numpy_array(generator_model(inp[None, ...], training=False))[0]

            if "b" in source_domain.lower() and invert_images:
                out = -out

            img = out[:, :, 0]

            # map from [-1,1] to [0,255] without per-image rescaling
            img = (img + 1.0) * 0.5
            img = np.clip(img, 0.0, 1.0)
            img = (img * 255.0).astype(np.uint8)

            out_path = os.path.join(output_directory, os.path.basename(file_names[idx]))
            keras.utils.save_img(out_path, img[:, :, None], scale=False)
            print(f"[CycleGAN_Inf_h5] Wrote: {out_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CycleGAN inference for weights-only .weights.h5/.h5 checkpoints.")
    parser.add_argument("input", help="Input folder or glob pattern")
    parser.add_argument("output", help="Output folder")
    parser.add_argument("--domain", default="B", choices=["A", "B", "a", "b"], help="Source domain (A or B).")
    parser.add_argument(
        "--model",
        default=None,
        help="Path to .weights.h5/.h5 checkpoint. If omitted, uses latest in Models/.",
    )
    parser.add_argument("--tile", action="store_true", help="Force tiling even if size matches patch.")
    parser.add_argument("--overlap", type=float, default=0.5, help="Overlap fraction (0–1) or pixels (>=1).")
    parser.add_argument("--no-gpu", action="store_true", help="Disable GPU even if available.")
    parser.add_argument("--invert", action="store_true", help="Invert intensities if needed.")
    args = parser.parse_args()

    if os.path.isdir(args.input):
        files_arg = args.input
    else:
        files_arg = sorted(glob.glob(args.input))
        if not files_arg:
            raise RuntimeError(f"No files matched input pattern: {args.input}")

    cyclegan_infer_folder(
        files=files_arg,
        output_directory=args.output,
        source_domain=args.domain,
        model_path=args.model,
        tile_images=args.tile,
        min_overlap=args.overlap,
        use_gpu=not args.no_gpu,
        invert_images=args.invert,
    )