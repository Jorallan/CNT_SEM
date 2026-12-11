import os
import math

import PIL.ImageFilter
import numpy as np
import random
from shutil import copy
from skimage.filters import threshold_otsu, threshold_li
import cv2
from PIL import Image
from tqdm import tqdm

import Measurements
from Measurements import Measure


def tile_image(img, tile_size_w, tile_size_h, min_overlap=2, normalization_range=None, normalize_tiles_individually=True):
    """Cut a (H, W, 1) image into overlapping tiles of tile_size_h x tile_size_w.

    Tiles are spread evenly over the image with at least `min_overlap` pixels of
    overlap. Returns float32 (n_tiles, tile_size_h, tile_size_w, 1), scaled to
    `normalization_range` (per tile by default) or left unscaled if it is None.
    """
    image_size_w = img.shape[1]
    image_size_h = img.shape[0]

    no_of_x_tiles = math.ceil(image_size_w / tile_size_w)
    no_of_y_tiles = math.ceil(image_size_h / tile_size_h)

    # If more than 1 tile has to be used introduce at least 'minOverlap' pixel overlap between tiles to avoid edge seams
    if (no_of_x_tiles > 1) and ((tile_size_w - (image_size_w % tile_size_w)) % tile_size_w <= min_overlap):
        no_of_x_tiles += 1
    if (no_of_y_tiles > 1) and ((tile_size_h - (image_size_h % tile_size_h)) % tile_size_h <= min_overlap):
        no_of_y_tiles += 1
    no_of_tiles = no_of_x_tiles * no_of_y_tiles

    img_tiles = np.zeros((no_of_tiles, tile_size_h, tile_size_w, 1), dtype='float32')

    # Tile image if it is bigger than the input tensor (use overlapping tiles), convert to float, normalize to [0, 1]
    k = 0
    for i in range(0, no_of_x_tiles):
        if no_of_x_tiles > 1:
            offset_x = math.ceil(i * (tile_size_w - ((tile_size_w * no_of_x_tiles - image_size_w) / (no_of_x_tiles - 1))))
        else:
            offset_x = 0

        for j in range(0, no_of_y_tiles):
            if no_of_y_tiles > 1:
                offset_y = math.ceil(j * (tile_size_h - ((tile_size_h * no_of_y_tiles - image_size_h) / (no_of_y_tiles - 1))))
            else:
                offset_y = 0

            img_tiles[k, :, :, :] = img[offset_y:min(offset_y + tile_size_h, image_size_h), offset_x:min(offset_x + tile_size_w, image_size_w), :]

            k += 1

    if normalization_range is not None:
        if normalize_tiles_individually:
            for i in range(0, img_tiles.shape[0]):
                img_tiles[i] -= np.min(img_tiles[i])
                img_tiles[i] /= np.max(img_tiles[i])
                img_tiles[i] = normalization_range[0] + (normalization_range[1] - normalization_range[0]) * img_tiles[i]
        else:
            img_tiles -= np.min(img)
            img_tiles /= np.max(img)
            img_tiles = normalization_range[0] + (normalization_range[1] - normalization_range[0]) * img_tiles

    return img_tiles


def stitch_image(img, image_size_w, image_size_h, min_overlap=2, manage_overlap_mode=2, return_8_bit_image=False):
    """Reassemble tiles from `tile_image` into one (image_size_h, image_size_w, C) image.

    `manage_overlap_mode`: 0 maximum, 1 average, 2 crop half of each overlap
    (default). With `return_8_bit_image`, the result (assumed in [0, 1]) is
    returned as uint8 in 0-255; otherwise float32.
    """
    input_size_w = img.shape[2]
    input_size_h = img.shape[1]

    no_of_x_tiles = math.ceil(image_size_w / input_size_w)
    no_of_y_tiles = math.ceil(image_size_h / input_size_h)

    # If more than 1 tile has to be used introduce at least 'minOverlap' pixel overlap between tiles to avoid edge seams
    if (no_of_x_tiles > 1) and ((input_size_w - (image_size_w % input_size_w)) % input_size_w <= min_overlap):
        no_of_x_tiles += 1
    if (no_of_y_tiles > 1) and ((input_size_h - (image_size_h % input_size_h)) % input_size_h <= min_overlap):
        no_of_y_tiles += 1

    img_stitched = np.zeros((image_size_h, image_size_w, img.shape[-1]), dtype='float32')
    overlaps = np.zeros_like(img_stitched, dtype='uint8')

    k = 0
    overlap_size_x = 0
    overlap_size_y = 0
    if no_of_x_tiles > 1:
        overlap_size_x = (input_size_w * no_of_x_tiles - image_size_w) // (2 * (no_of_x_tiles - 1))
    if no_of_y_tiles > 1:
        overlap_size_y = (input_size_h * no_of_y_tiles - image_size_h) // (2 * (no_of_y_tiles - 1))

    for i in range(0, no_of_x_tiles):
        if no_of_x_tiles > 1:
            offset_x = math.ceil(i * (input_size_w - ((input_size_w * no_of_x_tiles - image_size_w) / (no_of_x_tiles - 1))))
        else:
            offset_x = 0

        for j in range(0, no_of_y_tiles):
            if no_of_y_tiles > 1:
                offset_y = math.ceil(
                    j * (input_size_h - ((input_size_h * no_of_y_tiles - image_size_h) / (no_of_y_tiles - 1))))
            else:
                offset_y = 0

            if manage_overlap_mode == 0:
                # Take maximum in overlapping regions
                img_stitched[offset_y:min(offset_y + input_size_h, image_size_h), offset_x:min(offset_x + input_size_w, image_size_w), :] = np.maximum(img[k, :, :, :], img_stitched[offset_y:min(offset_y + input_size_h, image_size_h), offset_x:min(offset_x + input_size_w, image_size_w), :])
            elif manage_overlap_mode == 1:
                # Average in overlapping regions
                img_stitched[offset_y:min(offset_y + input_size_h, image_size_h), offset_x:min(offset_x + input_size_w, image_size_w), :] += img[k, :, :, :]
                overlaps[offset_y:min(offset_y + input_size_h, image_size_h), offset_x:min(offset_x + input_size_w, image_size_w), :] += np.ones((input_size_h, input_size_w, img.shape[-1]), dtype='uint8')
            elif manage_overlap_mode == 2:
                # Crop overlapping regions
                if i == 0:
                    cxl = 0 * overlap_size_x  # left
                    cxr = 1 * overlap_size_x  # right
                elif i == no_of_x_tiles - 1:
                    cxl = 1 * overlap_size_x
                    cxr = 0 * overlap_size_x
                else:
                    cxl = 1 * overlap_size_x
                    cxr = 1 * overlap_size_x
                if j == 0:
                    cyt = 0 * overlap_size_y  # top
                    cyb = 1 * overlap_size_y  # bottom
                elif j == no_of_y_tiles - 1:
                    cyt = 1 * overlap_size_y
                    cyb = 0 * overlap_size_y
                else:
                    cyt = 1 * overlap_size_y
                    cyb = 1 * overlap_size_y
                img_stitched[offset_y + cyt:min(offset_y + input_size_h - cyb, image_size_h), offset_x + cxl:min(offset_x + input_size_w - cxr, image_size_w), :] = img[k, cyt:input_size_h - cyb, cxl:input_size_w - cxr, :]

            k += 1

    if manage_overlap_mode == 1:  # Average
        img_stitched = np.asarray(img_stitched / overlaps, dtype='float32')
    else:
        img_stitched = np.asarray(img_stitched, dtype='float32')

    if return_8_bit_image:
        img_stitched = np.asarray(img_stitched * 255, dtype='uint8')

    return img_stitched


def eight_to_four_connected(img):
    """Break diagonal-only (8-connected) contacts in a label image so objects are 4-connected.

    Modifies and returns `img`.
    """
    if np.count_nonzero(img) > 2 or np.count_nonzero(img) < img.size - 2:  # If there are less than two 0 or 1 entries in the entire image just use the image as is
        for x in range(0, img.shape[0]-1):
            for y in range(0, img.shape[1]-1):
                if img[x, y] == 0 and img[x + 1, y + 1] == 0 and img[x + 1, y] != 0 and img[x, y + 1] != 0:
                    img[x + 1, y] = 0
                elif img[x + 1, y] == 0 and img[x, y + 1] == 0 and img[x, y] != 0 and img[x + 1, y + 1] != 0:
                    img[x, y] = 0
    return img


def segment(image, threshold, watershed_lines, min_distance=9, use_four_connectivity=True):
    """Label objects in a mask via Measure.segment (threshold, optional watershed lines), then make them 4-connected."""
    labels = Measurements.Measure.segment(image, threshold, watershed_lines, min_distance, darkBackground=True)
    if use_four_connectivity:
        labels = eight_to_four_connected(labels)

    return labels


def filter_gan_masks(img_path, msk_path, out_path, threshold_method=threshold_li, do_watershed_and_four_connectivity=True, gaussian_blur_amount=0.0, dark_background=True):
    """Keep only the mask objects that are brighter (or darker) than a threshold of the matching SEM image.

    For each file in `img_path`, reads the same-named mask from `msk_path`,
    optionally splits touching objects, drops objects whose mean SEM intensity is
    below `threshold_method(img)` (above it when `dark_background` is False) and
    writes the filled contours to `out_path`. A positive `gaussian_blur_amount`
    also blurs and overwrites the SEM image in `img_path`.
    """
    for f in tqdm(os.listdir(img_path)):
        img = np.array(Image.open(os.path.join(img_path, f)), dtype='uint8')
        msk_file = os.path.join(msk_path, f)
        if not os.path.exists(msk_file):
            print(f"[filter_gan_masks] WARNING: missing mask for {f}, skipping.")
            continue
        mask = np.array(Image.open(msk_file), dtype='uint8')

        if do_watershed_and_four_connectivity:
            mask = segment(image=mask, threshold=-1, watershed_lines=True, use_four_connectivity=True)
        m = Measure(mask, darkBackground=dark_background, applyWatershed=False, excludeEdges=False, grayscaleImage=img)
        m.calculateMeanIntensities()
        
        if dark_background:
            m.filterResults('meanIntensity', minValue=threshold_method(img))
        else:
            m.filterResults('meanIntensity', maxValue=threshold_method(img))

        contours = np.zeros(img.shape, dtype='uint8')
        cv2.drawContours(image=contours, contours=m.contours, contourIdx=-1, color=(255, 255, 255), thickness=-1)

        Image.fromarray(contours).save(os.path.join(out_path, f))

        if gaussian_blur_amount > 0:
            img = Image.fromarray(img)
            img = img.filter(PIL.ImageFilter.GaussianBlur(gaussian_blur_amount))
            img.save(os.path.join(img_path, f))


def initialize_directories(root_dir, output_dir_cyclegan, output_dir_unet):
    """Create the folders the CycleGAN pipeline expects below `root_dir`, plus the two output folders."""
    # WGAN
    wgan_dir = os.path.join(root_dir, 'WGAN')
    os.makedirs(os.path.join(wgan_dir, 'Output_Images'), exist_ok=True)
    os.makedirs(os.path.join(wgan_dir, 'Models'), exist_ok=True)

    # CycleGAN
    cycle_gan_dir = os.path.join(root_dir, 'CycleGAN')
    # core folders we still use
    os.makedirs(os.path.join(cycle_gan_dir, 'data'), exist_ok=True)
    os.makedirs(os.path.join(cycle_gan_dir, 'images'), exist_ok=True)
    os.makedirs(os.path.join(cycle_gan_dir, 'Models'), exist_ok=True)

    # data/{trainA,trainB,testA,testB}
    for sub in ('testA', 'testB', 'trainA', 'trainB'):
        os.makedirs(os.path.join(cycle_gan_dir, 'data', sub), exist_ok=True)

    # CycleGAN output dir (e.g. processed/cyclegan/...)
    os.makedirs(output_dir_cyclegan, exist_ok=True)

    # UNet
    os.makedirs(output_dir_unet, exist_ok=True)



def prepare_images_cycle_gan(
    root_dir,
    input_dir_images,
    tile_size_w=384,
    tile_size_h=384,
    num_simulated_masks=1000,
    dark_background=True,
):
    """Tile raw SEM images into CycleGAN/data/trainA and testA under `root_dir`.

    Tiles brighter than the image mean (dark background) are kept, up to 5 are
    copied to testA, and random flipped crops are added until `num_simulated_masks`
    tiles exist. Tiles are 8-bit and tile_size_w x tile_size_h pixels.
    """
    # ---- 1) Load raw SEMs and keep their filenames ----
    input_imgs = load_and_preprocess_images(
        input_dir_or_filelist=input_dir_images,
        normalization_range=None,
        output_channels=1,
    )
    raw_filenames = get_image_file_paths_from_directory(input_dir_images)

    if len(raw_filenames) != input_imgs.shape[0]:
        print("[prepare_images_cycle_gan] WARNING: len(raw_filenames) != len(input_imgs)")

    trainA_dir = os.path.join(root_dir, "CycleGAN", "data", "trainA")
    testA_dir  = os.path.join(root_dir, "CycleGAN", "data", "testA")
    os.makedirs(trainA_dir, exist_ok=True)
    os.makedirs(testA_dir, exist_ok=True)

    # ---- 2) Tile each SEM into trainA ----
    for i, input_img in enumerate(input_imgs):
        f_raw = os.path.split(raw_filenames[i])[-1]
        ext = os.path.splitext(f_raw)[-1]

        img_tiles = np.asarray(
            tile_image(
                input_img,
                tile_size_w,
                tile_size_h,
                normalization_range=(0, 255),
                min_overlap=0,
            ),
            dtype="uint8",
        )

        for j, img_tile in enumerate(img_tiles):
            # Filter out tiles that are mostly background
            if (
                dark_background
                and np.mean(img_tile) >= 1.1 * np.mean(input_img)
            ) or (
                not dark_background
                and np.mean(img_tile) <= 0.9 * np.mean(input_img)
            ):
                out_name = f_raw.replace(ext, f"-{j}{ext}")
                Image.fromarray(img_tile[:, :, 0]).save(
                    os.path.join(trainA_dir, out_name)
                )

    # ---- 3) Pick up to 5 tiles for testA ----
    trainA_files = get_image_file_paths_from_directory(trainA_dir)
    if len(trainA_files) == 0:
        print("[prepare_images_cycle_gan] WARNING: trainA is empty after tiling.")
        return

    n_test = min(5, len(trainA_files))
    test_samples = random.sample(trainA_files, n_test)
    for f in test_samples:
        copy(f, testA_dir)

    # ---- 4) Data augmentation to reach num_simulated_masks ----
    num_images_a = len(trainA_files)
    if num_images_a >= num_simulated_masks:
        return

    print("Performing data augmentation...")
    needed = num_simulated_masks - num_images_a
    i_aug = 0

    with tqdm(total=needed) as pbar:
        # simple cap to avoid infinite loop if all crops are rejected
        max_trials = needed * 20
        trials = 0

        while i_aug < needed and trials < max_trials:
            trials += 1

            # sample a raw image
            r = random.randint(0, input_imgs.shape[0] - 1)
            input_img = input_imgs[r, :, :, :]
            f_raw = os.path.split(raw_filenames[r])[-1]
            ext = os.path.splitext(f_raw)[-1]

            H, W = input_img.shape[:2]

            if H < tile_size_h or W < tile_size_w:
                # raw image too small for this tile size
                continue

            a = random.randint(0, H - tile_size_h)
            b = random.randint(0, W - tile_size_w)
            img_tile = input_img[a : a + tile_size_h, b : b + tile_size_w]

            if random.random() > 0.5:
                img_tile = np.fliplr(img_tile)
            if random.random() > 0.5:
                img_tile = np.flipud(img_tile)

            # Filter out tiles that are mostly background
            if (
                dark_background
                and np.mean(img_tile) >= 1.0 * np.mean(input_img)
            ) or (
                not dark_background
                and np.mean(img_tile) <= 0.9 * np.mean(input_img)
            ):
                out_name = f_raw.replace(ext, f"-aug_{i_aug}{ext}")
                Image.fromarray(img_tile[:, :, 0].astype("uint8")).save(
                    os.path.join(trainA_dir, out_name)
                )
                i_aug += 1
                pbar.update(1)

    if i_aug < needed:
        print(
            f"[prepare_images_cycle_gan] WARNING: requested {needed} augmented tiles, "
            f"created only {i_aug}. Consider relaxing the background filter."
        )

def get_image_file_paths_from_directory(directory):
    """Return the sorted image file paths (tif, png, bmp, jpg, gif) in a folder, or [] if it does not exist."""
    if not os.path.isdir(directory):
        return []
    return [
        os.path.join(directory, file)
        for file in sorted(os.listdir(directory))
        if file.lower().endswith(('.tif', '.tiff', '.png', '.bmp', '.jpg', '.jpeg', '.gif'))
    ]


def load_and_preprocess_images(
    input_dir_or_filelist,
    threshold_value=None,
    normalization_range=(-1, 1),
    output_channels=1,
    contrast_optimization_range=None,
):
    """Load images into a float32 array (N, H, W, C) with C = `output_channels` (1 or 3).

    `input_dir_or_filelist` is a folder, a single file or a list of files. Optional
    percentile clipping (`contrast_optimization_range`), min-max scaling to
    `normalization_range` (default [-1, 1]) and thresholding (`threshold_value`,
    applied after scaling to [0, 1]). Pass normalization_range=None to keep raw
    intensities.
    """
    images = []
    if isinstance(input_dir_or_filelist, str) or isinstance(input_dir_or_filelist, os.PathLike):
        if os.path.isdir(input_dir_or_filelist):
            file_list = get_image_file_paths_from_directory(input_dir_or_filelist)
        else:
            file_list = [input_dir_or_filelist]
    else:
        file_list = input_dir_or_filelist

    for file in file_list:
        image = np.array(Image.open(file), dtype="float32")

        assert (
            2 <= len(image.shape) <= 3 and output_channels in (1, 3)
        ), "Invalid Image format"

        # channel handling
        if len(image.shape) == 3 and output_channels == 1:  # convert to grayscale
            image = np.average(image, -1)
        elif len(image.shape) == 2:
            image = image[:, :, np.newaxis]

        # optional contrast clipping
        if (
            contrast_optimization_range is not None
            and contrast_optimization_range[0] > 0
            and contrast_optimization_range[1] < 100
        ):
            lb = np.percentile(image, contrast_optimization_range[0])
            ub = np.percentile(image, contrast_optimization_range[1])
            image = np.where(image <= lb, lb, image)
            image = np.where(image >= ub, ub, image)

        if normalization_range is not None:
            # --- safe normalization (avoid divide-by-zero) ---
            img_min = np.min(image)
            image = image - img_min
            max_val = np.max(image)

            if max_val > 0:
                image = image / max_val
            else:
                # all pixels identical (typically all-zero); leave as zeros
                image = image * 0.0

            if threshold_value is not None:
                image = image > threshold_value

            image = normalization_range[0] + (
                normalization_range[1] - normalization_range[0]
            ) * image

        # clean up any NaNs/Infs just in case
        image = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)

        images.append(image)

    return np.array(images, dtype="float32")