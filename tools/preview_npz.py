# preview_npz.py
import numpy as np, cv2
import matplotlib.pyplot as plt
import os
import argparse

# =========================
# PATH CONFIG (EDIT THIS ONLY)
# =========================
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
NPZ_REL_PATH = r"Datasets\raw\masks\npz_full\cnt_net_0001.npz"
DEFAULT_NPZ_PATH = os.path.join(ROOT_DIR, NPZ_REL_PATH)
# =========================


def imshow(ax, img, title, cmap="gray"):
    ax.imshow(img, cmap=cmap, interpolation="bicubic")  # or "antialiased"
    ax.set_title(title)
    ax.axis("off")

def colorize_instances(iid: np.ndarray) -> np.ndarray:
    iid = iid.astype(np.int32)
    if iid.size == 0:
        return np.zeros((*iid.shape, 3), np.uint8)
    n = int(iid.max()) + 1
    rng = np.random.RandomState(0)
    lut = rng.randint(0, 255, (n, 3), dtype=np.uint8)
    lut[0] = 0
    return lut[iid]


def load_fields(z):
    keys = set(z.files)
    out = {}

    if "fg" in keys: out["fg"] = z["fg"]
    elif "fg_prob" in keys: out["fg"] = z["fg_prob"]

    if "boundary" in keys: out["boundary"] = z["boundary"]
    elif "boundary_prob" in keys: out["boundary"] = z["boundary_prob"]

    if "centerline" in keys:
        out["centerline"] = z["centerline"]
        out["center"] = z["centerline"]
    elif "center" in keys:
        out["center"] = z["center"]

    if "thickness" in keys: out["thickness"] = z["thickness"]
    if "orient" in keys: out["orient"] = z["orient"]

    if "instance_id" in keys:
        out["instance_id"] = z["instance_id"]
    elif "instance_id_pred" in keys:
        out["instance_id"] = z["instance_id_pred"]

    return out


def main(p):
    z = np.load(p)

    # ========== PRINT SUMMARY ==========
    print("\n=== NPZ FILE:", p, "===")
    print("All keys in file:", list(z.files))  # <<< ADDED

    fields = load_fields(z)

    print("Recognized fields:", list(fields.keys()))  # <<< ADDED
    print("====================================\n")
    # ===================================

    panels = []
    if "fg" in fields:         panels.append(("fg", fields["fg"], "gray"))
    if "boundary" in fields:   panels.append(("boundary", fields["boundary"], "gray"))
    if "center" in fields:     panels.append(("center", fields["center"], "gray"))
    if "centerline" in fields and "center" not in fields:
        panels.append(("centerline", fields["centerline"], "gray"))
    if "thickness" in fields:  panels.append(("thickness", fields["thickness"], "gray"))

    if "orient" in fields and fields["orient"].ndim == 3 and fields["orient"].shape[-1] == 2:
        vxvy = fields["orient"].astype(np.float32)
        ang = np.degrees(np.arctan2(vxvy[..., 1], vxvy[..., 0]))
        panels.append(("orientation (deg)", ang, "hsv"))

    if "instance_id" in fields:
        rgb = colorize_instances(fields["instance_id"])
        panels.append(("instance_id (colored)", rgb, None))

    if not panels:
        print("No recognizable fields in the npz. Keys found:", list(z.files))
        return

    n = len(panels)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes = np.atleast_2d(axes)

    for i, (title, img, cmap) in enumerate(panels):
        r, c = divmod(i, cols)
        ax = axes[r, c]
        if img.ndim == 2:
            imshow(ax, img, title, cmap=cmap or "gray")
        else:
            ax.imshow(img)
            ax.set_title(title)
            ax.axis("off")

    for j in range(n, rows * cols):
        r, c = divmod(j, cols)
        axes[r, c].axis("off")

    fig.suptitle(p, fontsize=9)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "npz_path",
        nargs="?",
        default=DEFAULT_NPZ_PATH,
        help="Path to .npz file (defaults to NPZ_REL_PATH from script dir)",
    )
    args = ap.parse_args()
    main(args.npz_path)
