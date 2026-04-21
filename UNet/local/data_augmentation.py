import random

import cv2
import numpy as np


# ============================================================
# GLOBAL AUGMENTATION CONFIG  (DENSE CNT - SAFE SETTINGS)
# ============================================================

P_FLIP_H = 0.3
P_FLIP_V = 0.0
P_ROTATE = 0.4
P_AFFINE_SHEAR = 0.4
P_BRIGHTNESS = 0.4
P_GAUSSIAN_NOISE = 0.1
P_GAUSSIAN_BLUR = 0.1
P_ELASTIC = 0.0
P_CONTRAST = 0.4

MAX_ROTATION_DEG = 180.0
MAX_SHEAR_DEG = 8.0
SCALE_RANGE = (1.0, 1.0)

BRIGHTNESS_RANGE = (0.5, 2.0)
CONTRAST_RANGE = (0.6, 1.5)
CONTRAST_PIVOT = 0.5
GAUSSIAN_NOISE_STD = 0.05
GAUSSIAN_BLUR_KERNEL = (3, 3)
GAUSSIAN_BLUR_SIGMA = 0.2

ELASTIC_ALPHA = 1.0
ELASTIC_SIGMA = 2.0


def _to_hw(img):
    if img.ndim == 3 and img.shape[-1] == 1:
        return img[:, :, 0]
    return img


def _restore_channel(img):
    if img.ndim == 2:
        return img[:, :, None]
    return img


def _rand_uniform(a, b):
    return a + (b - a) * random.random()


def _random_flips(image, mask):
    if random.random() < P_FLIP_H:
        image = np.flip(image, axis=1)
        mask = np.flip(mask, axis=1)
    if random.random() < P_FLIP_V:
        image = np.flip(image, axis=0)
        mask = np.flip(mask, axis=0)
    return image, mask


def _random_affine(image, mask):
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)

    angle = _rand_uniform(-MAX_ROTATION_DEG, MAX_ROTATION_DEG) if random.random() < P_ROTATE else 0.0
    scale = _rand_uniform(SCALE_RANGE[0], SCALE_RANGE[1])
    matrix = cv2.getRotationMatrix2D(center, angle, scale)

    if random.random() < P_AFFINE_SHEAR:
        shear_deg = _rand_uniform(-MAX_SHEAR_DEG, MAX_SHEAR_DEG)
        matrix[0, 1] += np.tan(np.deg2rad(shear_deg))

    img_hw = _to_hw(image)
    msk_hw = _to_hw(mask)

    img_aff = cv2.warpAffine(
        img_hw,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    msk_aff = cv2.warpAffine(
        msk_hw,
        matrix,
        (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    return _restore_channel(img_aff), _restore_channel(msk_aff)


def _random_brightness(image):
    if random.random() >= P_BRIGHTNESS:
        return image
    return image * _rand_uniform(BRIGHTNESS_RANGE[0], BRIGHTNESS_RANGE[1])


def _random_contrast(image):
    if random.random() >= P_CONTRAST:
        return image
    scale = _rand_uniform(CONTRAST_RANGE[0], CONTRAST_RANGE[1])
    return (image - CONTRAST_PIVOT) * scale + CONTRAST_PIVOT


def _random_gaussian_noise(image):
    if random.random() >= P_GAUSSIAN_NOISE:
        return image
    noise = np.random.normal(
        loc=0.0,
        scale=GAUSSIAN_NOISE_STD,
        size=image.shape,
    ).astype("float32")
    return image + noise


def _random_blur(image):
    if random.random() >= P_GAUSSIAN_BLUR:
        return image
    return _restore_channel(
        cv2.GaussianBlur(_to_hw(image), GAUSSIAN_BLUR_KERNEL, GAUSSIAN_BLUR_SIGMA)
    )


def _elastic_deformation(image, mask):
    if P_ELASTIC <= 0.0 or random.random() >= P_ELASTIC:
        return image, mask

    h, w = image.shape[:2]
    img_hw = _to_hw(image)
    msk_hw = _to_hw(mask)

    dx = np.random.uniform(-1, 1, size=(h, w)).astype("float32")
    dy = np.random.uniform(-1, 1, size=(h, w)).astype("float32")
    dx = cv2.GaussianBlur(dx, (0, 0), ELASTIC_SIGMA) * ELASTIC_ALPHA
    dy = cv2.GaussianBlur(dy, (0, 0), ELASTIC_SIGMA) * ELASTIC_ALPHA

    xx, yy = np.meshgrid(np.arange(w), np.arange(h))
    map_x = (xx + dx).astype("float32")
    map_y = (yy + dy).astype("float32")

    img_def = cv2.remap(
        img_hw,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    msk_def = cv2.remap(
        msk_hw,
        map_x,
        map_y,
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return _restore_channel(img_def), _restore_channel(msk_def)


def augment_pair(image, mask, is_training=True):
    """Apply geometry to image and mask, then photometric augmentation to image."""
    if not is_training:
        return image.astype("float32"), mask.astype("float32")

    x = np.array(image, dtype="float32", copy=True)
    y = np.array(mask, dtype="float32", copy=True)

    x, y = _random_flips(x, y)
    x, y = _random_affine(x, y)
    x, y = _elastic_deformation(x, y)

    x = _random_brightness(x)
    x = _random_contrast(x)
    x = _random_gaussian_noise(x)
    x = _random_blur(x)
    x = np.clip(x, 0.0, 1.0)

    if y.ndim == 3 and y.shape[-1] == 1:
        y = (y[:, :, 0] >= 0.5).astype("float32")[:, :, None]
    else:
        y = (y >= 0.5).astype("float32")

    return x.astype("float32"), y.astype("float32")


def augment_batch(images, masks, is_training=True):
    """Apply ``augment_pair`` item-by-item and preserve the batch shape."""
    if not is_training:
        return images.astype("float32"), masks.astype("float32")

    xs = []
    ys = []
    for i in range(images.shape[0]):
        x_aug, y_aug = augment_pair(images[i], masks[i], is_training=True)
        xs.append(x_aug)
        ys.append(y_aug)

    return np.asarray(xs, dtype="float32"), np.asarray(ys, dtype="float32")
