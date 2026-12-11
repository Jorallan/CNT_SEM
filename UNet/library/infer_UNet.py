import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parents[1]
VENDOR_DIR = THIS_DIR / ".vendor"
if VENDOR_DIR.is_dir():
    sys.path.append(str(VENDOR_DIR))

DEFAULT_CONFIG_PATH = THIS_DIR / "config.json"
DEFAULT_RUN_ROOT = ROOT_DIR / "UNet" / "library" / "runs"
DEFAULT_INPUT_DIR = "Datasets/raw/sem/corrected_2"
DEFAULT_OUTPUT_DIR = "Datasets/processed/unet/sem_libunet_pred"
CHECKPOINT_PRIORITY = ("best.pt", "last.pt")

import package_helpers as helpers

try:
    import segmentation_models_pytorch as smp
except ImportError as exc:
    raise SystemExit(
        "Missing package dependencies. Install UNet/library/requirements.txt first."
    ) from exc


def parse_args():
    """Parse the command line (--checkpoint, --run, --config, --input-dir, --output-dir, --device)."""
    parser = argparse.ArgumentParser(description="Run tiled inference for a package-based UNet lines model.")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to best.pt or last.pt checkpoint.",
    )
    parser.add_argument(
        "--run",
        default=None,
        help="Run folder path or run folder name under UNet/library/runs. Defaults to the newest valid run.",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Repo config used for default inference input/output paths.",
    )
    parser.add_argument(
        "--input-dir",
        default=None,
        help="Override input directory.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override output directory.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Inference device. Use auto for cuda-if-available, otherwise CPU.",
    )
    return parser.parse_args()


def resolve_repo_path(path_str):
    """Resolve a path against the repository root unless it is absolute."""
    path = Path(path_str)
    return path if path.is_absolute() else (ROOT_DIR / path).resolve()


def resolve_run_path(run):
    """Resolve a run folder given as an absolute path, a repo-relative path or a name under UNet/library/runs."""
    path = Path(run)
    if path.is_absolute():
        return path
    repo_relative = ROOT_DIR / path
    if repo_relative.exists():
        return repo_relative.resolve()
    return (DEFAULT_RUN_ROOT / path).resolve()


def find_checkpoint_in_run(run_dir):
    """Return best.pt (else last.pt) in a run folder, or None."""
    for filename in CHECKPOINT_PRIORITY:
        candidate = Path(run_dir) / filename
        if candidate.is_file():
            return candidate
    return None


def resolve_checkpoint(args):
    """Pick the checkpoint from --checkpoint, --run, or the newest run that has one."""
    if args.checkpoint:
        checkpoint = resolve_repo_path(args.checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        return checkpoint

    if args.run:
        run_dir = resolve_run_path(args.run)
        checkpoint = find_checkpoint_in_run(run_dir)
        if checkpoint is None:
            raise FileNotFoundError(f"No best.pt or last.pt found in run folder: {run_dir}")
        return checkpoint

    if not DEFAULT_RUN_ROOT.is_dir():
        raise FileNotFoundError(f"Library run root not found: {DEFAULT_RUN_ROOT}")

    run_dirs = [path for path in DEFAULT_RUN_ROOT.iterdir() if path.is_dir()]
    for run_dir in sorted(run_dirs, key=lambda path: path.stat().st_mtime, reverse=True):
        checkpoint = find_checkpoint_in_run(run_dir)
        if checkpoint is not None:
            return checkpoint
    raise FileNotFoundError(f"No library checkpoint found under {DEFAULT_RUN_ROOT}")


def resolve_root_dir(root_dir):
    """Resolve a config `root_dir` ('.' or empty means the repository root)."""
    if root_dir in {None, "", "."}:
        return ROOT_DIR
    path = Path(root_dir)
    return path if path.is_absolute() else (ROOT_DIR / path).resolve()


def load_repo_config(config_path):
    """Load the JSON config used for default input/output folders, or {} if it does not exist."""
    path = resolve_repo_path(config_path)
    return helpers.load_json(path) if path.is_file() else {}


def build_model(config):
    """Build the segmentation_models_pytorch model from the config stored in the checkpoint (no pretrained weights are downloaded)."""
    model_cfg = config["model"]
    architecture = model_cfg["architecture"].lower()
    common_kwargs = dict(
        encoder_name=model_cfg["encoder_name"],
        encoder_weights=None,
        in_channels=model_cfg["in_channels"],
        classes=model_cfg["classes"],
        activation=None,
    )
    if architecture == "unet":
        return smp.Unet(**common_kwargs)
    if architecture in {"unetplusplus", "unet++"}:
        return smp.UnetPlusPlus(**common_kwargs)
    raise ValueError(f"Unsupported architecture: {model_cfg['architecture']}")


def predict_single_image(model, image, tile_hw, overlap, device):
    """Tiled probability prediction for one image in [0, 1]; `tile_hw` is (H, W), `overlap` in pixels; returns a float32 map of sigmoid outputs."""
    def _predict_tile(tile):
        tensor = torch.from_numpy(tile[None, None, :, :].astype(np.float32)).to(device)
        with torch.no_grad():
            logits = model(tensor)
            probs = torch.sigmoid(logits)[0, 0].detach().cpu().numpy().astype(np.float32)
        return probs

    return helpers.sliding_window_predict(image, tile_hw, overlap, _predict_tile)


def main():
    """Run tiled inference on a folder of SEM images.

    For each image writes <stem>_raw.tif (probabilities), <stem>.png (binary
    0/255 at the checkpoint's threshold) and overlays in overlay_raw/ and
    overlay_binary/, plus inference_config.json.
    """
    args = parse_args()
    checkpoint_path = resolve_checkpoint(args)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = checkpoint["config"]
    repo_config = load_repo_config(args.config)

    root_dir = resolve_root_dir(config["paths"].get("root_dir", "."))
    repo_root_dir = resolve_root_dir(repo_config.get("paths", {}).get("root_dir", "."))
    repo_inference_cfg = repo_config.get("inference", {})
    input_dir = helpers.resolve_path(
        repo_root_dir if args.input_dir is None else root_dir,
        args.input_dir
        if args.input_dir is not None
        else repo_inference_cfg.get("input_dir", DEFAULT_INPUT_DIR),
    )
    output_dir = helpers.resolve_path(
        repo_root_dir if args.output_dir is None else root_dir,
        args.output_dir
        if args.output_dir is not None
        else repo_inference_cfg.get("output_dir", DEFAULT_OUTPUT_DIR),
    )
    helpers.ensure_dir(output_dir)
    helpers.ensure_dir(Path(output_dir) / "overlay_raw")
    helpers.ensure_dir(Path(output_dir) / "overlay_binary")

    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[library] checkpoint : {checkpoint_path}")
    print(f"[library] input dir  : {input_dir}")
    print(f"[library] output dir : {output_dir}")
    print(f"[library] device     : {device}")

    image_files = helpers.list_image_files(input_dir)
    if not image_files:
        raise FileNotFoundError(f"No input images found in: {input_dir}")

    helpers.save_json(
        Path(output_dir) / "inference_config.json",
        {
            "checkpoint": str(checkpoint_path),
            "input_dir": str(input_dir),
            "output_dir": str(output_dir),
            "device": str(device),
            "architecture": config["model"]["architecture"],
            "encoder_name": config["model"]["encoder_name"],
            "tile_size": config["inference"]["tile_size"],
            "tile_overlap": config["inference"]["tile_overlap"],
            "threshold": config["inference"]["threshold"],
            "n_images": len(image_files),
        },
    )

    model = build_model(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    tile_hw = tuple(config["inference"]["tile_size"])
    overlap = int(config["inference"]["tile_overlap"])
    threshold = float(config["inference"]["threshold"])
    contrast_percentiles = config["data"]["contrast_percentiles"]

    for input_path in tqdm(image_files, desc="infer"):
        image = helpers.load_grayscale_image(input_path, contrast_percentiles)
        prob = predict_single_image(model, image, tile_hw, overlap, device)

        stem = Path(input_path).stem
        raw_path = Path(output_dir) / f"{stem}_raw.tif"
        bin_path = Path(output_dir) / f"{stem}.png"

        Image.fromarray(prob.astype(np.float32)).save(raw_path)
        binary = (prob >= threshold).astype(np.uint8) * 255
        Image.fromarray(binary).save(bin_path)

        helpers.create_raw_overlay(
            input_path,
            raw_path,
            Path(output_dir) / "overlay_raw" / f"{stem}_overlay_raw.png",
        )
        helpers.create_binary_overlay(
            input_path,
            bin_path,
            Path(output_dir) / "overlay_binary" / f"{stem}_overlay_binary.png",
            threshold=threshold,
        )


if __name__ == "__main__":
    main()
