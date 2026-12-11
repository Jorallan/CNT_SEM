import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

THIS_DIR = Path(__file__).resolve().parent
VENDOR_DIR = THIS_DIR / ".vendor"
if VENDOR_DIR.is_dir():
    sys.path.append(str(VENDOR_DIR))

DEFAULT_CONFIG_PATH = str(Path(__file__).with_name("config.json"))

import package_helpers as helpers

try:
    import albumentations as A
    import segmentation_models_pytorch as smp
except ImportError as exc:
    raise SystemExit(
        "Missing package dependencies. Install UNet/library/requirements.txt first."
    ) from exc


def parse_args():
    """Parse the command line (--config: path of the JSON config)."""
    parser = argparse.ArgumentParser(description="Train a package-based UNet/UNet++ SEM lines model.")
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG_PATH,
        help="Path to the JSON config file.",
    )
    return parser.parse_args()


def build_train_transform(config):
    """Albumentations pipeline for training: pad/random crop to `data.crop_size`, flips, rotate-90, small affine, brightness/contrast and Gaussian noise, with probabilities from `augmentation`."""
    crop_h, crop_w = config["data"]["crop_size"]
    aug = config["augmentation"]
    return A.Compose(
        [
            A.PadIfNeeded(min_height=crop_h, min_width=crop_w, border_mode=0, fill=0, fill_mask=0),
            A.RandomCrop(crop_h, crop_w),
            A.HorizontalFlip(p=aug["horizontal_flip_p"]),
            A.VerticalFlip(p=aug["vertical_flip_p"]),
            A.RandomRotate90(p=aug["rotate90_p"]),
            A.ShiftScaleRotate(
                scale_limit=0.05,
                shift_limit=0.03,
                rotate_limit=10,
                interpolation=1,
                border_mode=0,
                fill=0,
                fill_mask=0,
                p=aug["affine_p"],
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.15,
                contrast_limit=0.15,
                p=aug["brightness_contrast_p"],
            ),
            A.GaussNoise(p=aug["gaussian_noise_p"]),
        ]
    )


def build_val_transform(config):
    """Albumentations pipeline for validation: pad and centre-crop to `data.crop_size`."""
    crop_h, crop_w = config["data"]["crop_size"]
    return A.Compose(
        [
            A.PadIfNeeded(min_height=crop_h, min_width=crop_w, border_mode=0, fill=0, fill_mask=0),
            A.CenterCrop(crop_h, crop_w),
        ]
    )


class SemLineDataset(Dataset):
    """Torch dataset of (SEM image, line mask) pairs.

    Items are dicts with `image` and `mask` float tensors of shape (1, H, W)
    (image in [0, 1], mask in {0, 1}) and the two source paths.
    """
    def __init__(self, pairs, contrast_percentiles, transform=None):
        self.pairs = list(pairs)
        self.contrast_percentiles = contrast_percentiles
        self.transform = transform

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        pair = self.pairs[index]
        image = helpers.load_grayscale_image(pair["image_path"], self.contrast_percentiles)
        mask = helpers.load_binary_mask(pair["mask_path"], target_hw=image.shape)

        if self.transform is not None:
            transformed = self.transform(image=image, mask=mask)
            image = transformed["image"]
            mask = transformed["mask"]

        image = np.asarray(image, dtype=np.float32)
        mask = np.asarray(mask, dtype=np.float32)

        if image.ndim == 2:
            image = image[None, :, :]
        else:
            image = np.moveaxis(image, -1, 0)
        if mask.ndim == 2:
            mask = mask[None, :, :]
        else:
            mask = np.moveaxis(mask, -1, 0)

        return {
            "image": torch.from_numpy(image.copy()),
            "mask": torch.from_numpy(mask.copy()),
            "image_path": pair["image_path"],
            "mask_path": pair["mask_path"],
        }


def soft_dice_loss(logits, targets, eps=1e-7):
    """1 - mean soft Dice between sigmoid(logits) and binary targets, over (N, 1, H, W) tensors."""
    probs = torch.sigmoid(logits)
    dims = (1, 2, 3)
    intersection = (probs * targets).sum(dim=dims)
    denominator = probs.sum(dim=dims) + targets.sum(dim=dims)
    score = (2.0 * intersection + eps) / (denominator + eps)
    return 1.0 - score.mean()


def binary_dice_score(logits, targets, eps=1e-7):
    """Mean Dice score between targets and the logits thresholded at probability 0.5 (a float)."""
    probs = torch.sigmoid(logits)
    preds = (probs >= 0.5).float()
    dims = (1, 2, 3)
    intersection = (preds * targets).sum(dim=dims)
    denominator = preds.sum(dim=dims) + targets.sum(dim=dims)
    score = (2.0 * intersection + eps) / (denominator + eps)
    return score.mean().item()


def build_model(config):
    """Build the segmentation_models_pytorch Unet or UnetPlusPlus named in `config['model']` (1 input channel, 1 output logit, no final activation)."""
    model_cfg = config["model"]
    architecture = model_cfg["architecture"].lower()
    common_kwargs = dict(
        encoder_name=model_cfg["encoder_name"],
        encoder_weights=model_cfg["encoder_weights"],
        in_channels=model_cfg["in_channels"],
        classes=model_cfg["classes"],
        activation=None,
    )
    if architecture == "unet":
        return smp.Unet(**common_kwargs)
    if architecture in {"unetplusplus", "unet++"}:
        return smp.UnetPlusPlus(**common_kwargs)
    raise ValueError(f"Unsupported architecture: {model_cfg['architecture']}")


def make_run_dir(config):
    """Create run_root/<timestamp>_<architecture>_<encoder>/ with a previews/ subfolder and return its path."""
    root_dir = config["paths"].get("root_dir", ".")
    run_root = helpers.resolve_path(root_dir, config["paths"]["run_root"])
    run_name = f"{helpers.timestamp()}_{config['model']['architecture']}_{config['model']['encoder_name']}"
    run_dir = Path(run_root) / run_name
    helpers.ensure_dir(run_dir)
    helpers.ensure_dir(run_dir / "previews")
    return run_dir


def save_preview(model, batch, device, out_path):
    """Save a strip of input, ground-truth mask, predicted probability and overlay for the first image of `batch`."""
    model.eval()
    with torch.no_grad():
        image = batch["image"][:1].to(device)
        mask = batch["mask"][:1]
        probs = torch.sigmoid(model(image)).cpu()[0, 0].numpy()

    image_np = batch["image"][0, 0].numpy()
    mask_np = batch["mask"][0, 0].numpy()
    pred_np = (probs * 255.0).clip(0, 255).astype(np.uint8)

    image_vis = (image_np * 255.0).clip(0, 255).astype(np.uint8)
    mask_vis = (mask_np * 255.0).clip(0, 255).astype(np.uint8)

    image_pil = Image.fromarray(image_vis).convert("RGB")
    mask_pil = Image.fromarray(mask_vis).convert("RGB")
    pred_pil = Image.fromarray(pred_np).convert("RGB")

    red_layer = Image.new("RGBA", image_pil.size, (255, 0, 0, 0))
    red_layer.putalpha(Image.fromarray(pred_np))
    overlay = Image.alpha_composite(image_pil.convert("RGBA"), red_layer).convert("RGB")

    strip = Image.new("RGB", (image_pil.width * 4, image_pil.height))
    strip.paste(image_pil, (0, 0))
    strip.paste(mask_pil, (image_pil.width, 0))
    strip.paste(pred_pil, (image_pil.width * 2, 0))
    strip.paste(overlay, (image_pil.width * 3, 0))
    strip.save(out_path)


def train():
    """Train the model described by the JSON config and write a run folder.

    Per epoch: logs train/val loss and val Dice to training_log.csv, saves
    last.pt (every epoch) and best.pt (best val Dice) with the config embedded,
    and writes preview images every `training.preview_every` epochs.
    """
    args = parse_args()
    config = helpers.load_json(args.config)

    root_dir = config["paths"].get("root_dir", ".")
    image_dir = helpers.resolve_path(root_dir, config["paths"]["image_dir"])
    mask_dir = helpers.resolve_path(root_dir, config["paths"]["mask_dir"])
    run_dir = make_run_dir(config)
    helpers.save_json(run_dir / "config.json", config)

    pairs, missing = helpers.pair_images_and_masks(image_dir, mask_dir)
    train_pairs, val_pairs = helpers.split_pairs(
        pairs,
        train_fraction=config["data"]["train_val_split"],
        seed=config["data"]["seed"],
    )

    if not train_pairs or not val_pairs:
        raise RuntimeError("Need both training and validation pairs to train.")

    train_ds = SemLineDataset(
        train_pairs,
        config["data"]["contrast_percentiles"],
        transform=build_train_transform(config),
    )
    val_ds = SemLineDataset(
        val_pairs,
        config["data"]["contrast_percentiles"],
        transform=build_val_transform(config),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        num_workers=config["training"]["num_workers"],
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=config["training"]["num_workers"],
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, config["training"]["epochs"]),
    )
    scaler = torch.cuda.amp.GradScaler(enabled=bool(config["training"]["amp"]) and device.type == "cuda")

    log_path = run_dir / "training_log.csv"
    with open(log_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "epoch",
                "train_loss",
                "val_loss",
                "val_dice",
                "learning_rate",
            ]
        )

    best_dice = -1.0
    print(f"Run dir: {run_dir}")
    print(f"Matched pairs: {len(pairs)}")
    print(f"Missing masks skipped: {len(missing)}")
    print(f"Train pairs: {len(train_pairs)} | Val pairs: {len(val_pairs)}")

    for epoch in range(1, config["training"]["epochs"] + 1):
        model.train()
        train_losses = []

        for batch in tqdm(train_loader, desc=f"train {epoch:03d}", leave=False):
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                logits = model(images)
                bce = F.binary_cross_entropy_with_logits(logits, masks)
                dice = soft_dice_loss(logits, masks)
                loss = (
                    config["training"]["bce_weight"] * bce
                    + config["training"]["dice_weight"] * dice
                )

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(float(loss.detach().cpu()))

        model.eval()
        val_losses = []
        val_dices = []
        preview_batch = None

        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"val   {epoch:03d}", leave=False):
                images = batch["image"].to(device, non_blocking=True)
                masks = batch["mask"].to(device, non_blocking=True)
                logits = model(images)
                bce = F.binary_cross_entropy_with_logits(logits, masks)
                dice = soft_dice_loss(logits, masks)
                loss = (
                    config["training"]["bce_weight"] * bce
                    + config["training"]["dice_weight"] * dice
                )
                val_losses.append(float(loss.detach().cpu()))
                val_dices.append(binary_dice_score(logits, masks))
                if preview_batch is None:
                    preview_batch = batch

        scheduler.step()
        train_loss = float(np.mean(train_losses)) if train_losses else float("nan")
        val_loss = float(np.mean(val_losses)) if val_losses else float("nan")
        val_dice = float(np.mean(val_dices)) if val_dices else float("nan")
        current_lr = float(optimizer.param_groups[0]["lr"])

        print(
            f"epoch={epoch:03d} train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} val_dice={val_dice:.4f} lr={current_lr:.6f}"
        )

        with open(log_path, "a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow([epoch, train_loss, val_loss, val_dice, current_lr])

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "best_dice": best_dice,
                "config": config,
            },
            run_dir / "last.pt",
        )

        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "best_dice": best_dice,
                    "config": config,
                },
                run_dir / "best.pt",
            )

        preview_every = int(config["training"]["preview_every"])
        if preview_batch is not None and preview_every > 0 and epoch % preview_every == 0:
            save_preview(model, preview_batch, device, run_dir / "previews" / f"epoch_{epoch:03d}.png")


if __name__ == "__main__":
    train()
