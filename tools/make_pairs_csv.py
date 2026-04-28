# tools/make_pairs_smart.py
import os, re, glob, csv

from common_io import repo_path

SEM_DIR   = repo_path("CycleGAN", "generate_images", "A_from_InputMasks")
LABEL_DIR = repo_path("Input_Masks")
OUT_CSV   = repo_path("3a_UNet_Instance", "pairs.csv")

IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")

def last_num(path):
    m = re.findall(r"\d+", os.path.basename(path))
    return int(m[-1]) if m else None

def list_imgs(sem_dir):
    paths = [p for p in glob.glob(os.path.join(sem_dir, "*")) if p.lower().endswith(IMG_EXTS)]
    paths = sorted(paths, key=lambda p: (os.path.basename(p), last_num(p) if last_num(p) is not None else -1))
    return [(p, last_num(p)) for p in paths if last_num(p) is not None]

def list_npz(label_dir):
    paths = sorted(glob.glob(os.path.join(label_dir, "*.npz")),
                   key=lambda p: (os.path.basename(p), last_num(p) if last_num(p) is not None else -1))
    return [(p, last_num(p)) for p in paths if last_num(p) is not None]

def greedy_nearest_monotone(imgs, lbls):
    """
    imgs: list[(img_path, img_num)] sorted by img_num (non-decreasing)
    lbls: list[(lbl_path, lbl_num)] sorted by lbl_num (non-decreasing)

    For each image, choose the closest label **without reusing labels** and
    keeping assignments monotone (label index never goes backwards).
    """
    pairs = []
    j = 0
    L = len(lbls)
    for i, (ip, inum) in enumerate(imgs):
        if L == 0:
            break
        # advance j to first lbl_num >= inum (or stay if already >=)
        while j < L and lbls[j][1] is not None and lbls[j][1] < inum:
            j += 1
        if j >= L:
            # no label >= inum left → use the last remaining label
            j = L - 1

        # candidate j and possibly j-1 (if closer and unused)
        cand_j = j
        cand_jm1 = j - 1 if j - 1 >= 0 else None

        # pick closer of j and j-1 (if jm1 exists and not already used)
        def dist(idx): 
            return abs((lbls[idx][1] if lbls[idx][1] is not None else inum) - inum)

        pick = cand_j
        if cand_jm1 is not None:
            if dist(cand_jm1) <= dist(cand_j):
                pick = cand_jm1

        pairs.append((ip, lbls[pick][0], inum, lbls[pick][1]))
        # consume the picked label
        lbls.pop(pick)
        L -= 1
        # if we popped before j, shift j left to keep monotonicity
        if pick < j:
            j -= 1
        # j stays as current (not reset), so next img won't reuse previous labels
    return pairs

def main():
    imgs = list_imgs(SEM_DIR)
    lbls = list_npz(LABEL_DIR)

    if not imgs:
        raise SystemExit(f"No SEM images found in {SEM_DIR}")
    if not lbls:
        raise SystemExit(f"No .npz labels found in {LABEL_DIR}")

    pairs = greedy_nearest_monotone(imgs, lbls.copy())
    n = len(pairs)
    if n == 0:
        raise SystemExit("No pairs produced.")

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        for ip, lp, _, _ in pairs:
            w.writerow([ip, lp])

    # quick diagnostics
    def row_str(k, rec):
        ip, lp, inum, lnum = rec
        return f"{k:02d}: {os.path.basename(ip)} <-> {os.path.basename(lp)}   (nums: {inum} <-> {lnum}, Δ={None if (inum is None or lnum is None) else abs(inum-lnum)})"

    print(f"Wrote {n} pairs → {OUT_CSV}\n")
    print("Preview (first 8):")
    for k in range(min(8, n)):
        print(row_str(k, pairs[k]))
    print("\nPreview (last 8):")
    for k in range(max(0, n-8), n):
        print(row_str(k, pairs[k]))

if __name__ == "__main__":
    main()
