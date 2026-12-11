import math
import os
import random
import time
from datetime import datetime

import keras
import numpy as np
from PIL import Image
from tqdm import tqdm

import data_augmentation
import unet_helpers as helpers


if os.environ.get("KERAS_BACKEND") == "torch":
    import torch
elif os.environ.get("KERAS_BACKEND") == "tensorflow":
    import tensorflow as tf
else:
    raise NotImplementedError(
        'Unsupported backend. Set KERAS_BACKEND to "tensorflow" or "torch".'
    )


ARCH_MULTIRESUNET = "multiresunet"
ARCH_UNETPP = "unetpp"
BEST_METRIC_NAME = "val_dice_metric"


@keras.saving.register_keras_serializable()
def iou_metric(y_true, y_pred):
    """Keras metric: intersection over union of the ground truth and the prediction thresholded at 0.5, averaged over the batch."""
    eps = 1e-7
    y_true = keras.ops.cast(y_true, "float32")
    y_pred = keras.ops.cast(y_pred, "float32")
    y_pred_bin = keras.ops.cast(y_pred >= 0.5, "float32")
    axes = tuple(range(1, keras.ops.ndim(y_true)))
    intersection = keras.ops.sum(y_true * y_pred_bin, axis=axes)
    union = keras.ops.sum(y_true + y_pred_bin - y_true * y_pred_bin, axis=axes)
    return keras.ops.mean((intersection + eps) / (union + eps))


@keras.saving.register_keras_serializable()
def dice_metric(y_true, y_pred):
    """Keras metric: Dice score of the ground truth and the prediction thresholded at 0.5, averaged over the batch."""
    eps = 1e-7
    y_true = keras.ops.cast(y_true, "float32")
    y_pred = keras.ops.cast(y_pred, "float32")
    y_pred_bin = keras.ops.cast(y_pred >= 0.5, "float32")
    axes = tuple(range(1, keras.ops.ndim(y_true)))
    intersection = keras.ops.sum(y_true * y_pred_bin, axis=axes)
    sum_true = keras.ops.sum(y_true, axis=axes)
    sum_pred = keras.ops.sum(y_pred_bin, axis=axes)
    return keras.ops.mean((2.0 * intersection + eps) / (sum_true + sum_pred + eps))


class ImageDataset:
    """Load original SEM images and masks. Augmentation is applied in the loader."""

    def __init__(self, image_dir, mask_dir, contrast_optimization_range=(0.5, 99.5)):
        self.image_ids = []
        self.image_info = {}
        self.type = ""
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.contrast_optimization_range = contrast_optimization_range

    def add_image(self, image_id, path, mask):
        """Register one image/mask pair under `image_id` and record its size."""
        with Image.open(path) as image_handle:
            image_width, image_height = image_handle.size
        self.image_info[image_id] = {
            "id": image_id,
            "image_path": path,
            "mask_path": mask,
            "image_shape_hw": (image_height, image_width),
        }
        self.image_ids.append(image_id)

    def initialize_images(self, subset, train_val_split=0.8, seed=1234):
        """Shuffle the image files with `seed`, take the first `train_val_split` fraction ("train") or the rest ("val") and pair each with its mask.

        Images without a matching mask are skipped (a message is printed)."""
        all_images = helpers.get_image_file_paths_from_directory(self.image_dir)
        random.Random(seed).shuffle(all_images)
        mask_index = helpers.build_related_file_index(self.mask_dir)

        if subset not in {"train", "val"}:
            raise ValueError(f"Unknown subset {subset}")

        self.type = subset
        if subset == "train":
            images = all_images[: int(train_val_split * len(all_images))]
        else:
            images = all_images[int(train_val_split * len(all_images)) :]

        matched_pairs = []
        missing_masks = []
        for image_path in images:
            mask_path = helpers.find_related_file(image_path, self.mask_dir, target_index=mask_index)
            if mask_path is None:
                missing_masks.append(image_path)
                continue
            matched_pairs.append((image_path, mask_path))

        if not matched_pairs:
            raise FileNotFoundError(
                f"No matching masks found in {self.mask_dir} for images in {self.image_dir}."
            )

        if missing_masks:
            print(
                f"[ImageDataset] Skipping {len(missing_masks)} image(s) without a matching mask in "
                f"{self.mask_dir}."
            )

        for index, (image_path, mask_path) in enumerate(matched_pairs):
            self.add_image(f"{index:05d}", image_path, mask_path)

    def load_from_file(self, image_ids, is_mask):
        """Load the images (or masks, with `is_mask`) for one or more ids as a float32 array (N, H, W, 1).

        Images are contrast-clipped to `contrast_optimization_range` and scaled to
        [0, 1]; masks are thresholded at 0.5 to {0, 1} and resized to the image size."""
        images = []
        if isinstance(image_ids, str):
            image_ids = [image_ids]

        for image_id in image_ids:
            info = self.image_info[image_id]
            if is_mask:
                image = helpers.load_and_preprocess_images(
                    info["mask_path"],
                    normalization_range=(0, 1),
                    threshold_value=0.5,
                )[0]
                target_height, target_width = info["image_shape_hw"]
                image_2d = image[:, :, 0] if image.ndim == 3 else image
                if image_2d.shape != (target_height, target_width):
                    mask_uint8 = (image_2d > 0.5).astype(np.uint8) * 255
                    resized = Image.fromarray(mask_uint8).resize(
                        (target_width, target_height),
                        resample=Image.Resampling.NEAREST,
                    )
                    image = (np.asarray(resized, dtype="float32") > 0).astype("float32")
                    image = image[:, :, np.newaxis]
            else:
                image = helpers.load_and_preprocess_images(
                    info["image_path"],
                    normalization_range=(0, 1),
                    contrast_optimization_range=self.contrast_optimization_range,
                )[0]
            images.append(image)

        return np.asarray(images, dtype="float32")


class DataLoader(keras.utils.Sequence):
    """
    On-the-fly augmentation loader.

    Training samples are drawn with replacement and augmented each step. The
    validation loader iterates deterministically with no augmentation.
    """

    def __init__(
        self,
        dataset,
        batch_size=1,
        shuffle=True,
        is_training=True,
        samples_per_epoch=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.is_training = is_training
        self.samples_per_epoch = samples_per_epoch
        self.all_image_ids = self.dataset.image_ids.copy()
        if self.shuffle and not self.is_training:
            random.shuffle(self.all_image_ids)

    def __len__(self):
        if self.is_training and self.samples_per_epoch is not None:
            return math.ceil(int(self.samples_per_epoch) / self.batch_size)
        return math.ceil(len(self.all_image_ids) / self.batch_size)

    def __getitem__(self, idx):
        if self.is_training and self.samples_per_epoch is not None:
            base_ids = random.choices(self.dataset.image_ids, k=self.batch_size)
        else:
            start = idx * self.batch_size
            end = (idx + 1) * self.batch_size
            base_ids = self.all_image_ids[start:end]

        x = self.dataset.load_from_file(base_ids, is_mask=False)
        y = self.dataset.load_from_file(base_ids, is_mask=True)

        if x.ndim == 3:
            x = np.expand_dims(x, axis=-1)
        if y.ndim == 3:
            y = np.expand_dims(y, axis=-1)

        if self.is_training:
            x, y = data_augmentation.augment_batch(x, y, is_training=True)

        return x.astype("float32"), y.astype("float32")

    def on_epoch_end(self):
        """Reshuffle the image ids after each epoch (unless a fixed number of samples per epoch is used)."""
        if self.shuffle and not (self.is_training and self.samples_per_epoch is not None):
            random.shuffle(self.all_image_ids)


@keras.saving.register_keras_serializable()
class ReflectionPadding2D(keras.layers.Layer):
    """Reflection padding used by both local architectures."""

    def __init__(self, padding=(2, 2), **kwargs):
        self.padding = tuple(padding)
        super().__init__(**kwargs)

    def call(self, input_tensor, mask=None):
        """Pad `input_tensor` by reflection; `padding` is (width, height) in total pixels."""
        padding_width, padding_height = self.padding
        if padding_width == 0 and padding_height == 0:
            return input_tensor

        padding_tensor = (
            (0, 0),
            (padding_height // 2, padding_height // 2 + padding_height % 2),
            (padding_width // 2, padding_width // 2 + padding_width % 2),
            (0, 0),
        )
        return keras.ops.pad(input_tensor, padding_tensor, mode="reflect")


class SegmentationUNet:
    """
    Self-contained training and inference class for the local UNet_lines setup.

    Supported architectures:
    - ``multiresunet``: the existing MultiResUNet-style model
    - ``unetpp``: a nested skip-connection UNet++
    """

    def __init__(
        self,
        root_dir,
        image_dir,
        mask_dir,
        architecture=ARCH_MULTIRESUNET,
        allow_memory_growth=True,
        use_gpus_no=(0,),
    ):
        architecture = architecture.lower()
        if architecture not in {ARCH_MULTIRESUNET, ARCH_UNETPP}:
            raise ValueError(f"Unsupported architecture: {architecture}")

        this_dir = os.path.dirname(os.path.abspath(__file__))
        self.architecture = architecture
        self.root_dir = this_dir
        self.model_dir = os.path.join(self.root_dir, "Models")

        self.preview_root = os.path.join(self.root_dir, "Images")
        self.prefix = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())
        self.preview_dir = os.path.join(self.preview_root, self.prefix)

        self.preview_every_n_epochs = 1
        self.num_preview_images = 3
        self.save_model_every_n_epochs = 0

        self.image_dir = image_dir
        self.mask_dir = mask_dir

        self.use_dataloader = True
        self.contrast_optimization_range = (1, 99)

        self.batch_size = 1
        self.epochs = 100
        self.learning_rate = 0.001
        self.loss_function = "binary_crossentropy"
        self.lr_decay = "STEP_DECAY"
        self.image_shape = (384, 384, 1)
        self.filters = 16
        self.output_channels = 1
        self.early_stop_patience = 0
        self.early_stop_patience_dice = 0
        self.samples_per_epoch = None
        self.augmentation_factor = 1

        self.allow_memory_growth = allow_memory_growth
        self.use_gpus_no = use_gpus_no
        if os.environ.get("KERAS_BACKEND") == "tensorflow":
            gpus = tf.config.list_physical_devices("GPU")
            if gpus:
                try:
                    if self.allow_memory_growth:
                        for gpu in gpus:
                            tf.config.experimental.set_memory_growth(gpu, True)
                    if len(gpus) > 1:
                        distribution = keras.distribution.DataParallel(devices=gpus)
                        keras.distribution.set_distribution(distribution)
                except RuntimeError as exc:
                    print(exc)
        elif (
            os.environ.get("KERAS_BACKEND") == "torch"
            and torch.cuda.is_available()
            and len(self.use_gpus_no) > 1
        ):
            distribution = keras.distribution.DataParallel(
                devices=(torch.cuda.device(i) for i in self.use_gpus_no)
            )
            keras.distribution.set_distribution(distribution)

        self.dataset_train = None
        self.dataset_val = None
        self.training_data = None
        self.validation_data = None
        self.model = None
        self.preview_images = None
        self.preview_masks = None

    def step_decay(self, epoch, current_lr, drop=0.5, epochs_drop=10):
        """Step schedule: halve the learning rate every `epochs_drop` epochs."""
        return current_lr * drop if (epoch + 1) % epochs_drop == 0 else current_lr

    def linear_decay(self, epoch, current_lr):
        """Linear schedule: learning rate falls from `learning_rate` to zero over `epochs`."""
        power = 1
        decay = (1 - (epoch / float(self.epochs))) ** power
        return self.learning_rate * decay

    def _count_mask_balance(self):
        zeros = 0
        ones = 0
        example = None
        for image_id in self.dataset_train.image_ids:
            mask_arr = np.asarray(
                self.dataset_train.load_from_file(image_id, is_mask=True),
                dtype="float32",
            )
            example = mask_arr
            zeros += np.count_nonzero(mask_arr == 0)
            ones += np.count_nonzero(mask_arr)

        if example is None:
            raise RuntimeError("No training masks found in dataset_train.")

        self.image_shape = example.shape[1:3]
        return zeros / max(ones, 1)

    @staticmethod
    def _make_weighted_bce(weighting):
        unweighted_bce = keras.losses.BinaryCrossentropy(from_logits=False, reduction="none")

        def weighted_bce(y_true, y_pred):
            weights = (y_true * (weighting - 1)) + 1
            bce = keras.ops.expand_dims(unweighted_bce(y_true, y_pred), -1)
            return keras.ops.mean(bce * weights)

        return weighted_bce

    def _build_architecture_output(self, inputs):
        if self.architecture == ARCH_UNETPP:
            return self.build_unetpp(inputs, output_channels=self.output_channels, conv_filters=self.filters)
        return self.build_multires_unet(
            inputs,
            output_channels=self.output_channels,
            conv_filters=self.filters,
        )

    def create_model(self):
        """Build and compile the selected architecture (grayscale input, sigmoid output) with a class-weighted binary cross-entropy and IoU / Dice / MAE / accuracy metrics."""
        weighting = self._count_mask_balance()
        weighted_bce = self._make_weighted_bce(weighting)

        input_layer = keras.layers.Input(shape=(self.image_shape[0], self.image_shape[1], 1))
        network_output = self._build_architecture_output(input_layer)
        model = keras.models.Model(input_layer, network_output)

        if isinstance(self.lr_decay, float):
            optimizer = keras.optimizers.Adam(
                learning_rate=self.learning_rate,
                weight_decay=self.lr_decay,
            )
        else:
            optimizer = keras.optimizers.Adam(
                learning_rate=self.learning_rate,
                weight_decay=0.0,
            )

        model.compile(
            loss=weighted_bce,
            optimizer=optimizer,
            metrics=[iou_metric, dice_metric, "mae", "acc"],
        )
        return model

    def run_training(self):
        """Train the model on the image/mask folders and write Models/<prefix>/.

        Saves Checkpoint_Lowest_ValLoss.keras, model_last.keras and training_log.csv,
        and preview images during training.
        """
        helpers.ensure_dirs(self.model_dir, self.preview_dir)
        run_dir = os.path.join(self.model_dir, self.prefix)
        helpers.ensure_dirs(run_dir)

        self.dataset_train = ImageDataset(
            self.image_dir,
            self.mask_dir,
            self.contrast_optimization_range,
        )
        self.dataset_val = ImageDataset(
            self.image_dir,
            self.mask_dir,
            self.contrast_optimization_range,
        )
        self.dataset_train.initialize_images("train")
        self.dataset_val.initialize_images("val")

        if self.samples_per_epoch is None:
            n_train = len(self.dataset_train.image_ids)
            k = max(1, int(getattr(self, "augmentation_factor", 1) or 1))
            self.samples_per_epoch = k * n_train

        self.training_data = DataLoader(
            self.dataset_train,
            batch_size=self.batch_size,
            shuffle=True,
            is_training=True,
            samples_per_epoch=self.samples_per_epoch,
        )
        self.validation_data = DataLoader(
            self.dataset_val,
            batch_size=self.batch_size,
            shuffle=False,
            is_training=False,
            samples_per_epoch=None,
        )

        preview_ids = self.dataset_train.image_ids[: self.num_preview_images]
        if preview_ids:
            x_prev = self.dataset_train.load_from_file(preview_ids, is_mask=False)
            y_prev = self.dataset_train.load_from_file(preview_ids, is_mask=True)
            if x_prev.ndim == 3:
                x_prev = np.expand_dims(x_prev, axis=-1)
            if y_prev.ndim == 3:
                y_prev = np.expand_dims(y_prev, axis=-1)
            self.preview_images = x_prev.astype("float32")
            self.preview_masks = y_prev.astype("float32")

        self.model = self.create_model()

        checkpoint_path = os.path.join(self.model_dir, self.prefix, "Checkpoint_Lowest_ValLoss.keras")
        latest_checkpoint_path = os.path.join(self.model_dir, self.prefix, "model_last.keras")
        log_path = os.path.join(self.model_dir, self.prefix, "training_log.csv")

        callbacks = [
            keras.callbacks.ModelCheckpoint(
                checkpoint_path,
                monitor="val_loss",
                verbose=1,
                save_best_only=True,
                mode="min",
            ),
            keras.callbacks.ModelCheckpoint(
                latest_checkpoint_path,
                verbose=0,
                save_best_only=False,
            ),
            keras.callbacks.CSVLogger(log_path, separator=";", append=True),
        ]

        class PreviewCallback(keras.callbacks.Callback):
            def __init__(self, unet_instance):
                super().__init__()
                self.unet_instance = unet_instance

            def on_epoch_end(self, epoch, logs=None):
                if (epoch + 1) % max(1, self.unet_instance.preview_every_n_epochs) != 0:
                    return
                if self.unet_instance.preview_images is None or self.unet_instance.preview_masks is None:
                    return

                try:
                    x_batch = self.unet_instance.preview_images
                    y_batch = self.unet_instance.preview_masks
                    sample_count = min(self.unet_instance.num_preview_images, x_batch.shape[0])

                    for i in range(sample_count):
                        x = x_batch[i : i + 1]
                        y_true = y_batch[i]
                        y_pred = SegmentationUNet.to_numpy_array(self.model(x, training=False))[0]

                        x_img = x[0, :, :, 0]
                        y_true_img = y_true[:, :, 0] if y_true.ndim == 3 else y_true
                        y_pred_img = y_pred[:, :, 0] if y_pred.ndim == 3 else y_pred

                        def to_uint8(arr):
                            arr = np.asarray(arr, dtype="float32")
                            arr_min = float(arr.min())
                            arr_max = float(arr.max())
                            if arr_max > arr_min:
                                arr = (arr - arr_min) / (arr_max - arr_min)
                            else:
                                arr = np.zeros_like(arr)
                            return (arr * 255).astype(np.uint8)

                        x_vis = to_uint8(x_img)
                        y_true_vis = to_uint8(y_true_img)
                        y_pred_vis = to_uint8(y_pred_img)

                        base = f"epoch_{epoch + 1:04d}_sample_{i:02d}"
                        preview_path = os.path.join(self.unet_instance.preview_dir, base + "_preview.png")

                        x_pil = Image.fromarray(x_vis).convert("RGB")
                        gt_pil = Image.fromarray(y_true_vis).convert("L")
                        pred_pil = Image.fromarray(y_pred_vis).convert("L")

                        width, height = x_pil.size
                        input_rgba = x_pil.convert("RGBA")
                        red_layer = Image.new("RGBA", (width, height), (255, 0, 0, 0))
                        red_layer.putalpha(pred_pil)
                        overlay = Image.alpha_composite(input_rgba, red_layer).convert("RGB")

                        strip = Image.new("RGB", (4 * width, height))
                        strip.paste(x_pil, (0, 0))
                        strip.paste(gt_pil.convert("RGB"), (width, 0))
                        strip.paste(pred_pil.convert("RGB"), (2 * width, 0))
                        strip.paste(overlay, (3 * width, 0))
                        strip.save(preview_path)
                except Exception as exc:
                    print(f"[UNet preview] Failed to generate preview at epoch {epoch + 1}: {exc}")

        class EarlyStoppingOnValLoss(keras.callbacks.Callback):
            def __init__(self, patience):
                super().__init__()
                self.patience = int(patience or 0)
                self.best = None
                self.wait = 0

            def on_epoch_end(self, epoch, logs=None):
                if self.patience <= 0:
                    return
                current = (logs or {}).get("val_loss")
                if current is None:
                    return
                try:
                    current = float(current)
                except Exception:
                    return
                if np.isnan(current) or np.isinf(current):
                    self.model.stop_training = True
                    return
                if self.best is None or current < self.best - 1e-8:
                    self.best = current
                    self.wait = 0
                else:
                    self.wait += 1
                    if self.wait >= self.patience:
                        self.model.stop_training = True

        class EarlyStoppingOnMetric(keras.callbacks.Callback):
            def __init__(self, metric_name, patience):
                super().__init__()
                self.metric_name = metric_name
                self.patience = int(patience or 0)
                self.best = None
                self.wait = 0

            def on_epoch_end(self, epoch, logs=None):
                if self.patience <= 0:
                    return
                current = (logs or {}).get(self.metric_name)
                if current is None:
                    return
                try:
                    current = float(current)
                except Exception:
                    return
                if np.isnan(current) or np.isinf(current):
                    self.model.stop_training = True
                    return
                if self.best is None or current > self.best + 1e-8:
                    self.best = current
                    self.wait = 0
                else:
                    self.wait += 1
                    if self.wait >= self.patience:
                        self.model.stop_training = True

        class BestMetricTracker(keras.callbacks.Callback):
            def __init__(self, metric_name=BEST_METRIC_NAME):
                super().__init__()
                self.metric_name = metric_name
                self.best_value = None
                self.best_epoch = None

            def on_epoch_end(self, epoch, logs=None):
                current = (logs or {}).get(self.metric_name)
                if current is None:
                    return
                try:
                    value = float(current)
                except Exception:
                    return
                if np.isnan(value) or np.isinf(value):
                    return
                if self.best_value is None or value > self.best_value + 1e-8:
                    self.best_value = value
                    self.best_epoch = epoch + 1

        callbacks += [
            PreviewCallback(self),
            BestMetricTracker(),
        ]

        if int(getattr(self, "early_stop_patience", 0) or 0) > 0:
            callbacks.append(EarlyStoppingOnValLoss(self.early_stop_patience))
        if int(getattr(self, "early_stop_patience_dice", 0) or 0) > 0:
            callbacks.append(EarlyStoppingOnMetric(BEST_METRIC_NAME, self.early_stop_patience_dice))
        if self.lr_decay == "STEP_DECAY":
            callbacks.append(keras.callbacks.LearningRateScheduler(self.step_decay))
        elif self.lr_decay == "LINEAR_DECAY":
            callbacks.append(keras.callbacks.LearningRateScheduler(self.linear_decay))

        print("Start training the model: " + str(datetime.now()))
        self.model.fit(
            self.training_data,
            batch_size=self.batch_size,
            epochs=self.epochs,
            verbose=1,
            callbacks=callbacks,
            validation_data=self.validation_data,
        )

        self.model.save(latest_checkpoint_path)
        return self.model

    def _get_latest_model_path(self):
        if not os.path.isdir(self.model_dir):
            raise FileNotFoundError(f"No model_dir found: {self.model_dir}")
        subdirs = [
            os.path.join(self.model_dir, directory)
            for directory in os.listdir(self.model_dir)
            if os.path.isdir(os.path.join(self.model_dir, directory))
        ]
        if not subdirs:
            raise FileNotFoundError(f"No run subdirectories found under {self.model_dir}")
        latest_dir = max(subdirs, key=os.path.getmtime)
        for filename in (
            "Checkpoint_Lowest_ValLoss.keras",
            "model_last.keras",
            "model.keras",
        ):
            candidate = os.path.join(latest_dir, filename)
            if os.path.isfile(candidate):
                return candidate
        raise FileNotFoundError(f"No Keras checkpoint found in latest run: {latest_dir}")

    @staticmethod
    def _loading_custom_objects():
        dummy_loss = SegmentationUNet._make_weighted_bce(1.0)
        return {
            "weighted_bce": dummy_loss,
            "iou_metric": iou_metric,
            "dice_metric": dice_metric,
            "ReflectionPadding2D": ReflectionPadding2D,
        }

    def run_inference(
        self,
        files,
        output_directory,
        model=None,
        tile_images=False,
        threshold=-1,
        watershed_lines=True,
        min_distance=9,
        min_overlap=2,
        manage_overlap_mode=2,
        use_gpu=False,
    ):
        """Predict masks for a folder of SEM images.

        `model` is None (newest checkpoint), a checkpoint path, or a built model. With
        `tile_images` the image is tiled (overlap `min_overlap`, `manage_overlap_mode`
        as in HelperFunctions.stitch_image) else run whole. Writes <stem>_raw.tif
        (float probabilities) and the segmented mask (`threshold`, optional watershed)
        under the input file name in `output_directory`.
        """
        if self.model is None:
            if model is None:
                checkpoint_path = self._get_latest_model_path()
            elif isinstance(model, str) and model:
                checkpoint_path = model
            else:
                checkpoint_path = None

            if checkpoint_path is not None:
                self.model = keras.models.load_model(
                    checkpoint_path,
                    custom_objects=self._loading_custom_objects(),
                )
        else:
            if isinstance(model, keras.Model):
                self.model = model
            elif isinstance(model, str) and model:
                self.model = keras.models.load_model(
                    model,
                    custom_objects=self._loading_custom_objects(),
                )

        if self.model is None:
            raise RuntimeError("No model available for inference.")

        input_files = helpers.load_and_preprocess_images(
            files,
            normalization_range=(0, 1),
            contrast_optimization_range=self.contrast_optimization_range,
        )
        file_names = helpers.get_image_file_paths_from_directory(files)

        if (not tile_images) and tuple(input_files[0].shape[:2]) != tuple(self.image_shape[:2]):
            input_img = keras.layers.Input(shape=(input_files.shape[1], input_files.shape[2], 1))
            resized_output = self._build_architecture_output(input_img)
            resized_model = keras.models.Model(input_img, resized_output)
            resized_model.set_weights(self.model.get_weights())
            self.model = resized_model

        if os.environ.get("KERAS_BACKEND") == "torch":
            device = torch.device("cuda" if use_gpu else "cpu")
            self.model.to(device)

        keras_device = "gpu:0" if use_gpu else "cpu"
        with keras.device(keras_device):
            for index in tqdm(range(input_files.shape[0])):
                input_file = input_files[index]
                if tile_images:
                    tiles = np.asarray(
                        helpers.tile_image(
                            input_file,
                            self.image_shape[0],
                            self.image_shape[1],
                            min_overlap=min_overlap,
                        )
                    )
                    prediction = np.asarray(
                        [
                            SegmentationUNet.to_numpy_array(
                                self.model(
                                    tile.reshape(1, tile.shape[0], tile.shape[1], tile.shape[2]),
                                    training=False,
                                )
                            )[0]
                            for tile in tiles
                        ]
                    )
                    img = helpers.stitch_image(
                        prediction,
                        input_file.shape[1],
                        input_file.shape[0],
                        min_overlap=min_overlap,
                        manage_overlap_mode=manage_overlap_mode,
                    )
                else:
                    prediction = SegmentationUNet.to_numpy_array(
                        self.model(
                            input_file.reshape(
                                1,
                                input_file.shape[0],
                                input_file.shape[1],
                                input_file.shape[2],
                            ),
                            training=False,
                        )
                    )
                    img = prediction[0].copy()

                img = img[:, :, 0]
                raw_path = os.path.join(
                    output_directory,
                    os.path.split(file_names[index])[-1].replace(
                        os.path.splitext(file_names[index])[-1],
                        "_raw.tif",
                    ),
                )
                Image.fromarray(img.astype(np.float32)).save(raw_path)

                img_min = np.min(img)
                img_max = np.max(img)
                if img_max > img_min:
                    img = (img - img_min) / (img_max - img_min)
                else:
                    img = np.zeros_like(img)
                img = (img * 255).astype(np.uint8)
                img = helpers.segment(
                    image=img,
                    threshold=threshold,
                    watershed_lines=watershed_lines,
                    min_distance=min_distance,
                    use_four_connectivity=True,
                )
                Image.fromarray(img).save(
                    os.path.join(output_directory, os.path.split(file_names[index])[-1])
                )

    @staticmethod
    def to_numpy_array(x):
        """Convert a backend tensor to a detached numpy copy."""
        if os.environ.get("KERAS_BACKEND") == "torch":
            if torch.cuda.is_available():
                x = x.cpu()
            return x.data.numpy().copy()
        return x.numpy().copy()

    @staticmethod
    def conv2d_bn(
        x,
        filters,
        num_row,
        num_col,
        padding="same",
        strides=(1, 1),
        activation="relu",
        name=None,
    ):
        """Convolution without bias followed by batch norm and an optional activation."""
        x = keras.layers.Conv2D(
            filters,
            (num_row, num_col),
            strides=strides,
            padding=padding,
            use_bias=False,
        )(x)
        x = keras.layers.BatchNormalization(axis=3, scale=False)(x)
        if activation is None:
            return x
        return keras.layers.Activation(activation, name=name)(x)

    @staticmethod
    def trans_conv2d_bn(x, filters, num_row, num_col, padding="same", strides=(2, 2), name=None):
        """Transposed convolution followed by batch norm."""
        x = keras.layers.Conv2DTranspose(
            filters,
            (num_row, num_col),
            strides=strides,
            padding=padding,
        )(x)
        x = keras.layers.BatchNormalization(axis=3, scale=False)(x)
        return x

    @staticmethod
    def multi_res_block(u, inp, alpha=1.67):
        """MultiRes block: three chained 3x3 convolutions (widths 1/6, 1/3, 1/2 of alpha*u) concatenated and added to a 1x1 shortcut."""
        w = alpha * u
        shortcut = SegmentationUNet.conv2d_bn(
            inp,
            int(w * 0.167) + int(w * 0.333) + int(w * 0.5),
            1,
            1,
            activation=None,
            padding="same",
        )
        conv3x3 = SegmentationUNet.conv2d_bn(inp, int(w * 0.167), 3, 3, activation="relu", padding="same")
        conv5x5 = SegmentationUNet.conv2d_bn(conv3x3, int(w * 0.333), 3, 3, activation="relu", padding="same")
        conv7x7 = SegmentationUNet.conv2d_bn(conv5x5, int(w * 0.5), 3, 3, activation="relu", padding="same")
        out = keras.layers.concatenate([conv3x3, conv5x5, conv7x7], axis=3)
        out = keras.layers.BatchNormalization(axis=3)(out)
        out = keras.layers.add([shortcut, out])
        out = keras.layers.Activation("relu")(out)
        out = keras.layers.BatchNormalization(axis=3)(out)
        return out

    @staticmethod
    def res_path(filters, length, inp):
        """Residual path of `length` convolution blocks applied to the encoder skip connection."""
        shortcut = SegmentationUNet.conv2d_bn(inp, filters, 1, 1, activation=None, padding="same")
        out = SegmentationUNet.conv2d_bn(inp, filters, 3, 3, activation="relu", padding="same")
        out = keras.layers.add([shortcut, out])
        out = keras.layers.Activation("relu")(out)
        out = keras.layers.BatchNormalization(axis=3)(out)

        for _ in range(length - 1):
            shortcut = SegmentationUNet.conv2d_bn(out, filters, 1, 1, activation=None, padding="same")
            out = SegmentationUNet.conv2d_bn(out, filters, 3, 3, activation="relu", padding="same")
            out = keras.layers.add([shortcut, out])
            out = keras.layers.Activation("relu")(out)
            out = keras.layers.BatchNormalization(axis=3)(out)
        return out

    @staticmethod
    def build_multires_unet(inputs, output_channels=1, conv_filters=16):
        """Build the MultiResUNet graph on `inputs` (H, W, 1).

        The input is reflection-padded to a multiple of 16 and the output cropped back
        to (H, W, output_channels); sigmoid for one channel, softmax otherwise.
        """
        filters = conv_filters
        padding_height = ((2 ** 4 - inputs.shape[1] % 2 ** 4) % 2 ** 4)
        padding_width = ((2 ** 4 - inputs.shape[2] % 2 ** 4) % 2 ** 4)
        inputs_padded = ReflectionPadding2D((padding_width, padding_height))(inputs)

        mresblock1 = SegmentationUNet.multi_res_block(filters, inputs_padded)
        pool1 = keras.layers.MaxPooling2D(pool_size=(2, 2))(mresblock1)
        mresblock1 = SegmentationUNet.res_path(filters, 4, mresblock1)

        mresblock2 = SegmentationUNet.multi_res_block(filters * 2, pool1)
        pool2 = keras.layers.MaxPooling2D(pool_size=(2, 2))(mresblock2)
        mresblock2 = SegmentationUNet.res_path(filters * 2, 3, mresblock2)

        mresblock3 = SegmentationUNet.multi_res_block(filters * 4, pool2)
        pool3 = keras.layers.MaxPooling2D(pool_size=(2, 2))(mresblock3)
        mresblock3 = SegmentationUNet.res_path(filters * 4, 2, mresblock3)

        mresblock4 = SegmentationUNet.multi_res_block(filters * 8, pool3)
        pool4 = keras.layers.MaxPooling2D(pool_size=(2, 2))(mresblock4)
        mresblock4 = SegmentationUNet.res_path(filters * 8, 1, mresblock4)

        mresblock5 = SegmentationUNet.multi_res_block(filters * 16, pool4)

        up6 = keras.layers.concatenate(
            [
                keras.layers.Conv2DTranspose(filters * 8, (2, 2), strides=(2, 2), padding="same")(mresblock5),
                mresblock4,
            ],
            axis=3,
        )
        mresblock6 = SegmentationUNet.multi_res_block(32 * 8, up6)

        up7 = keras.layers.concatenate(
            [
                keras.layers.Conv2DTranspose(filters * 4, (2, 2), strides=(2, 2), padding="same")(mresblock6),
                mresblock3,
            ],
            axis=3,
        )
        mresblock7 = SegmentationUNet.multi_res_block(32 * 4, up7)

        up8 = keras.layers.concatenate(
            [
                keras.layers.Conv2DTranspose(filters * 2, (2, 2), strides=(2, 2), padding="same")(mresblock7),
                mresblock2,
            ],
            axis=3,
        )
        mresblock8 = SegmentationUNet.multi_res_block(32 * 2, up8)

        up9 = keras.layers.concatenate(
            [
                keras.layers.Conv2DTranspose(filters, (2, 2), strides=(2, 2), padding="same")(mresblock8),
                mresblock1,
            ],
            axis=3,
        )
        mresblock9 = SegmentationUNet.multi_res_block(filters, up9)

        cropped = keras.layers.Cropping2D(
            cropping=(
                (padding_height // 2, padding_height // 2 + padding_height % 2),
                (padding_width // 2, padding_width // 2 + padding_width % 2),
            )
        )(mresblock9)

        if output_channels == 1:
            return SegmentationUNet.conv2d_bn(cropped, 1, 1, 1, activation="sigmoid", name="output")

        conv10 = keras.layers.Conv2D(output_channels, (1, 1), strides=1, activation=None)(cropped)
        return keras.layers.Activation("softmax", name="output")(conv10)

    @staticmethod
    def build_unetpp(inputs, output_channels=1, conv_filters=16):
        """Build the nested U-Net++ graph (depth 4, dense skip connections) on `inputs` (H, W, 1).

        The input is reflection-padded to a multiple of 16 and the output cropped back
        to (H, W, output_channels); sigmoid for one channel, softmax otherwise.
        """
        depth = 4
        base_filters = conv_filters
        padding_height = ((2 ** depth - inputs.shape[1] % 2 ** depth) % 2 ** depth)
        padding_width = ((2 ** depth - inputs.shape[2] % 2 ** depth) % 2 ** depth)
        inputs_padded = ReflectionPadding2D((padding_width, padding_height))(inputs)
        filters = [base_filters * (2 ** i) for i in range(depth + 1)]

        def conv_block(x, filters_, name_prefix):
            x = SegmentationUNet.conv2d_bn(
                x,
                filters_,
                3,
                3,
                activation="relu",
                padding="same",
                name=name_prefix + "_conv1",
            )
            x = SegmentationUNet.conv2d_bn(
                x,
                filters_,
                3,
                3,
                activation="relu",
                padding="same",
                name=name_prefix + "_conv2",
            )
            return x

        def up(x, filters_, name_prefix):
            return SegmentationUNet.trans_conv2d_bn(
                x,
                filters_,
                2,
                2,
                strides=(2, 2),
                padding="same",
                name=name_prefix + "_up",
            )

        x0_0 = conv_block(inputs_padded, filters[0], "x0_0")
        x1_0 = conv_block(keras.layers.MaxPooling2D(pool_size=(2, 2))(x0_0), filters[1], "x1_0")
        x2_0 = conv_block(keras.layers.MaxPooling2D(pool_size=(2, 2))(x1_0), filters[2], "x2_0")
        x3_0 = conv_block(keras.layers.MaxPooling2D(pool_size=(2, 2))(x2_0), filters[3], "x3_0")
        x4_0 = conv_block(keras.layers.MaxPooling2D(pool_size=(2, 2))(x3_0), filters[4], "x4_0")

        x0_1 = conv_block(keras.layers.concatenate([x0_0, up(x1_0, filters[0], "x0_1")], axis=3), filters[0], "x0_1")
        x1_1 = conv_block(keras.layers.concatenate([x1_0, up(x2_0, filters[1], "x1_1")], axis=3), filters[1], "x1_1")
        x2_1 = conv_block(keras.layers.concatenate([x2_0, up(x3_0, filters[2], "x2_1")], axis=3), filters[2], "x2_1")
        x3_1 = conv_block(keras.layers.concatenate([x3_0, up(x4_0, filters[3], "x3_1")], axis=3), filters[3], "x3_1")

        x0_2 = conv_block(keras.layers.concatenate([x0_0, x0_1, up(x1_1, filters[0], "x0_2")], axis=3), filters[0], "x0_2")
        x1_2 = conv_block(keras.layers.concatenate([x1_0, x1_1, up(x2_1, filters[1], "x1_2")], axis=3), filters[1], "x1_2")
        x2_2 = conv_block(keras.layers.concatenate([x2_0, x2_1, up(x3_1, filters[2], "x2_2")], axis=3), filters[2], "x2_2")

        x0_3 = conv_block(keras.layers.concatenate([x0_0, x0_1, x0_2, up(x1_2, filters[0], "x0_3")], axis=3), filters[0], "x0_3")
        x1_3 = conv_block(keras.layers.concatenate([x1_0, x1_1, x1_2, up(x2_2, filters[1], "x1_3")], axis=3), filters[1], "x1_3")

        x0_4 = conv_block(
            keras.layers.concatenate([x0_0, x0_1, x0_2, x0_3, up(x1_3, filters[0], "x0_4")], axis=3),
            filters[0],
            "x0_4",
        )

        cropped = keras.layers.Cropping2D(
            cropping=(
                (padding_height // 2, padding_height // 2 + padding_height % 2),
                (padding_width // 2, padding_width // 2 + padding_width % 2),
            )
        )(x0_4)

        if output_channels == 1:
            return SegmentationUNet.conv2d_bn(cropped, 1, 1, 1, activation="sigmoid", name="output")

        conv_out = keras.layers.Conv2D(output_channels, (1, 1), strides=1, activation=None)(cropped)
        return keras.layers.Activation("softmax", name="output")(conv_out)
