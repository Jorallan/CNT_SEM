# CycleGAN_Inference.py
import os
import sys
import glob
import numpy as np
from pathlib import Path

# -------------------------------------------------------------------------
# Backend: default to torch unless already set by caller
# -------------------------------------------------------------------------
os.environ.setdefault("KERAS_BACKEND", "torch")

import keras

# Torch / TF are optional depending on backend
if os.environ["KERAS_BACKEND"] == "torch":
    import torch
elif os.environ["KERAS_BACKEND"] == "tensorflow":
    import tensorflow as tf

# -------------------------------------------------------------------------
# PATH SETUP: script expected at CNT_SEM/CycleGAN/keras/CycleGAN_Inference.py
# -------------------------------------------------------------------------
CNT_SEM_ROOT = Path.cwd().resolve()
CYCLEGAN_ROOT = CNT_SEM_ROOT / "CycleGAN"
V0_DIR = CYCLEGAN_ROOT / "keras"

for p in (str(V0_DIR), str(CYCLEGAN_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

# -------------------------------------------------------------------------
# IMPORT PROJECT HELPERS
# -------------------------------------------------------------------------
try:
    from CycleGAN import CycleGanModel
    import HelperFunctions
except Exception as e:
    print("ERROR importing CycleGanModel / HelperFunctions. Check:")
    print(f"  - CYCLEGAN_ROOT = {CYCLEGAN_ROOT}")
    print("  - CycleGAN.py and HelperFunctions.py exist there")
    raise


# -------------------------------------------------------------------------
# MODEL LOADING
# -------------------------------------------------------------------------
def _find_latest_run_model(model_root: str) -> str:
    """
    Find latest run directory in CycleGAN/Models and return its model.keras path.
    """
    if not os.path.isdir(model_root):
        raise RuntimeError(f"No model directory found at {model_root}")

    run_dirs = [
        d for d in os.listdir(model_root)
        if os.path.isdir(os.path.join(model_root, d))
    ]
    if not run_dirs:
        raise RuntimeError(f"No run subdirectories in {model_root}")

    run_dirs = sorted(run_dirs)
    latest = run_dirs[-1]
    best_path = os.path.join(model_root, latest, "model.keras")
    if not os.path.isfile(best_path):
        raise RuntimeError(f"Expected best model at {best_path} not found.")
    return best_path


def load_cyclegan_model(model_path: str | None = None) -> keras.Model:
    """
    Load a serialized CycleGanModel.

    If model_path is None: use latest run's model.keras from
        CYCLEGAN_ROOT/Models/<latest>/model.keras
    """
    if model_path is None:
        model_root = os.path.join(CYCLEGAN_ROOT, "Models")
        model_path = _find_latest_run_model(model_root)

    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"CycleGAN model not found at: {model_path}")

    print(f"[CycleGAN_Inference] Loading model from: {model_path}")
    model = keras.models.load_model(model_path)
    return model


# -------------------------------------------------------------------------
# SLIDING-WINDOW TILING + BLENDING
# -------------------------------------------------------------------------
def _make_blend_mask(th: int, tw: int) -> np.ndarray:
    """
    2D cosine/Hann mask, 1 in center, 0 at borders, shape (th, tw, 1).
    """
    wy = np.hanning(th)
    wx = np.hanning(tw)
    mask = np.outer(wy, wx)
    mask = mask / (mask.max() + 1e-8)
    return mask.astype(np.float32)[..., None]


def _sliding_window_generate(
    input_img: np.ndarray,
    generator_model,
    tile_h: int,
    tile_w: int,
    overlap: float = 0.5,
) -> np.ndarray:
    """
    Sliding-window inference with overlap + weighted blending.

    input_img: (H, W, C) float32, typically in [-1, 1]
    generator_model: keras model with signature generator_model(x, training=False)
    tile_h, tile_w: patch size used during training
    overlap: fractional overlap between 0 and <1 (e.g., 0.5 → 50% overlap)
    """
    H, W, C = input_img.shape
    th, tw = int(tile_h), int(tile_w)

    overlap = float(overlap)
    overlap = max(0.0, min(0.9, overlap))  # clamp

    # step in pixels
    sh = max(1, int(th * (1.0 - overlap)))
    sw = max(1, int(tw * (1.0 - overlap)))

    # positions so that we always reach bottom/right border
    ys = list(range(0, max(H - th, 0) + 1, sh))
    xs = list(range(0, max(W - tw, 0) + 1, sw))
    ys[-1] = max(0, H - th)
    xs[-1] = max(0, W - tw)
    ys = sorted(set(ys))
    xs = sorted(set(xs))

    acc = np.zeros((H, W, C), dtype=np.float32)
    wgt = np.zeros((H, W, C), dtype=np.float32)
    wmask_full = _make_blend_mask(th, tw)  # (th, tw, 1)

    for y0 in ys:
        for x0 in xs:
            y1 = y0 + th
            x1 = x0 + tw

            tile = input_img[y0:y1, x0:x1, :]

            # pad reflectively if near boundaries
            if tile.shape[0] != th or tile.shape[1] != tw:
                pad_h = th - tile.shape[0]
                pad_w = tw - tile.shape[1]
                pad_before_h = pad_h // 2
                pad_after_h = pad_h - pad_before_h
                pad_before_w = pad_w // 2
                pad_after_w = pad_w - pad_before_w
                tile = np.pad(
                    tile,
                    ((pad_before_h, pad_after_h),
                     (pad_before_w, pad_after_w),
                     (0, 0)),
                    mode="reflect",
                )

            pred = CycleGanModel.to_numpy_array(
                generator_model(tile[None, ...], training=False)
            )[0]  # (th, tw, C)

            # crop back if we padded
            pred_h = min(th, H - y0)
            pred_w = min(tw, W - x0)
            pred = pred[0:pred_h, 0:pred_w, :]
            wmask = wmask_full[0:pred_h, 0:pred_w, :]

            acc[y0:y0+pred_h, x0:x0+pred_w, :] += pred * wmask
            wgt[y0:y0+pred_h, x0:x0+pred_w, :] += wmask

    out = acc / np.maximum(wgt, 1e-8)
    return out


# -------------------------------------------------------------------------
# TOP-LEVEL API: FOLDER INFERENCE
# -------------------------------------------------------------------------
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
    """
    Run CycleGAN inference on a folder (or filelist) and write images.

    Parameters
    ----------
    files : str | list
        Either directory path or list of paths, same semantics as
        HelperFunctions.load_and_preprocess_images / get_image_file_paths_from_directory.
    output_directory : str
        Where to write the converted images (same filenames).
    source_domain : {"A", "B", "a", "b"}
        - "A": use generator_A (A→B)
        - "B": use generator_B (B→A)
        This is the *input* domain.
    model_path : str | None
        Explicit checkpoint (.keras). If None, latest model.keras is used.
    tile_images : bool | None
        If None: auto → tile when input size != training patch size.
        If True: always tile.
        If False: require same size as patch (raises otherwise).
    min_overlap : float | int
        Overlap for tiling.
        - If <1: interpreted as fraction (0.5 = 50%).
        - If ≥1: interpreted as pixels, converted to fraction using tile size.
    use_gpu : bool
        For torch backend, whether to put generator on CUDA.
    invert_images : bool
        Match CycleGAN training if you trained with inverted intensities.
        Behaviour mimics original CycleGAN.run_inference:
          - if source='A' and invert_images: input *= -1
          - if source='B' and invert_images: output *= -1
    """

    os.makedirs(output_directory, exist_ok=True)

    # 1) Load model
    model = load_cyclegan_model(model_path=model_path)

    # 2) Pick generator according to source domain
    if "a" in source_domain.lower():
        generator_model = model.gen_a
    else:
        generator_model = model.gen_b

    # backend device move for torch
    if os.environ["KERAS_BACKEND"] == "torch":
        if use_gpu and torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
        generator_model.to(device)
    else:
        device = None  # TF backend uses keras.device below

    # 3) Load images, normalized to [-1, 1] as in original code
    input_images = HelperFunctions.load_and_preprocess_images(
        files,
        normalization_range=(-1, 1),
    )
    if isinstance(files, (list, tuple)):
        file_names = list(files)
    else:
        file_names = HelperFunctions.get_image_file_paths_from_directory(files)
    if input_images.shape[0] != len(file_names):
        raise RuntimeError("Mismatch between loaded images and file names.")

    # 4) Determine training patch size from generator input shape
    in_shape = generator_model.inputs[0].shape  # (None, H, W, C)
    tile_h = int(in_shape[1])
    tile_w = int(in_shape[2])
    channels = int(in_shape[3])

    # 5) Decide tiling mode
    def _needs_tiling(img_shape):
        return (img_shape[0] != tile_h) or (img_shape[1] != tile_w)

    # interpret min_overlap
    if isinstance(min_overlap, (int, float)) and min_overlap >= 1:
        # pixels → fraction (based on tile height)
        overlap_frac_default = float(min_overlap) / float(tile_h)
    else:
        overlap_frac_default = float(min_overlap)

    # 6) Inference loop
    if os.environ["KERAS_BACKEND"] == "tensorflow":
        dev_ctx = keras.device("gpu:0" if use_gpu else "cpu:0")
    else:
        # torch backend handled via generator_model.to(device)
        class _DummyCtx:
            def __enter__(self_):  # noqa: N807
                return None
            def __exit__(self_, exc_type, exc_val, exc_tb):  # noqa: N807
                return False
        dev_ctx = _DummyCtx()

    with dev_ctx:
        for idx in range(input_images.shape[0]):
            inp = input_images[idx]  # (H, W, C)
            if "a" in source_domain.lower() and invert_images:
                inp = -inp

            H, W, C_in = inp.shape
            if C_in != channels:
                raise ValueError(
                    f"Input image channels {C_in} != model channels {channels}"
                )

            if tile_images is None:
                do_tile = _needs_tiling(inp.shape)
            else:
                do_tile = bool(tile_images)

            if do_tile:
                img = _sliding_window_generate(
                    inp,
                    generator_model,
                    tile_h=tile_h,
                    tile_w=tile_w,
                    overlap=overlap_frac_default,
                )
            else:
                if _needs_tiling(inp.shape):
                    raise ValueError(
                        f"Non-tiling inference requested, but input size "
                        f"{inp.shape[:2]} != patch size {(tile_h, tile_w)}"
                    )
                pred = generator_model(inp[None, ...], training=False)
                img = CycleGanModel.to_numpy_array(pred)[0]

            if "b" in source_domain.lower() and invert_images:
                img = -img

            # rescale each image independently to [0, 255] uint8
            img = img[:, :, 0]  # assume 1-channel output
            img -= np.min(img)
            img /= (np.max(img) + 1e-8)
            img *= 255.0
            img = img.astype(np.uint8)

            out_path = os.path.join(output_directory, os.path.basename(file_names[idx]))
            # Ensure rank-3 image: (H, W) → (H, W, 1)
            if img.ndim == 2:
                img = img[:, :, None]

            keras.utils.save_img(out_path, img, scale=False)

            print(f"[CycleGAN_Inference] Wrote: {out_path}")


# -------------------------------------------------------------------------
# OPTIONAL CLI USAGE
# -------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="CycleGAN folder inference with sliding-window tiling."
    )
    parser.add_argument("input", help="Input folder (or file pattern)")
    parser.add_argument("output", help="Output folder")
    parser.add_argument(
        "--domain",
        default="B",
        choices=["A", "B", "a", "b"],
        help="Source domain (A or B).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Path to .keras checkpoint (optional). "
             "If omitted, uses latest model.keras.",
    )
    parser.add_argument(
        "--tile",
        action="store_true",
        help="Force tiling even if image size matches patch size.",
    )
    parser.add_argument(
        "--overlap",
        type=float,
        default=0.5,
        help="Overlap fraction (0–1) or pixels (>=1) for tiling.",
    )
    parser.add_argument(
        "--no-gpu",
        action="store_true",
        help="Disable GPU even if available.",
    )
    parser.add_argument(
        "--invert",
        action="store_true",
        help="Invert intensities (match training if you trained with inverted images).",
    )

    args = parser.parse_args()

    # Allow glob patterns on CLI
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
