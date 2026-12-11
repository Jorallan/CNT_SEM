import os
import time
from PIL import Image
from scipy import ndimage
import numpy as np
import keras
from tqdm import tqdm
import random
import glob
import shutil
import warnings
import yaml

import HelperFunctions

REALISM_SCORE_NUM_IMG = 20
REALISM_SCORE_EVERY = 1
REALISM_KID_SUBSETS = 10
# Samples per KID subset. Must not be confused with REALISM_KID_SUBSETS above:
# `subsets` is how many subsets are drawn, `subset_size` is how many samples
# each one contains. KID is a noisy MMD estimate below ~50 samples.
REALISM_KID_MAX_SUBSET_SIZE = 100
REALISM_TILE = 256
REALISM_STRIDE = 128

if os.environ.get("KERAS_BACKEND", "") == "torch":
    import torch
elif os.environ.get("KERAS_BACKEND", "") == "tensorflow":
    import tensorflow as tf
else:
    raise NotImplementedError(
        'Unsupported backend. Please set env var "KERAS_BACKEND" to "tensorflow" or "torch".'
    )


# -------------------------
# Optional SpectralNorm wrapper
# -------------------------
def maybe_spectral_norm(layer, use_sn: bool):
    """
    Keras 3 may or may not ship a ready SpectralNormalization wrapper depending on install.
    If not available, we fall back to no-op (and warn once).
    """
    if not use_sn:
        return layer
    try:
        # Some installs: keras.layers.SpectralNormalization
        SN = getattr(keras.layers, "SpectralNormalization", None)
        if SN is None:
            raise AttributeError
        return SN(layer)
    except Exception:
        warnings.warn(
            "[CycleGAN] SpectralNormalization not available in this Keras build; disabling SN.",
            RuntimeWarning,
        )
        return layer


# -------------------------
# Utilities for downsampling and Sobel
# -------------------------
def avg_pool2x(x, k=2):
    """Average-pool a feature map by factor `k` (non-overlapping k x k windows)."""
    # Backend-agnostic average pooling by resizing with area-like behavior.
    # Keras ops resize uses bilinear; average pooling is closer but not always available in ops.
    # For stability, use explicit pooling layers where possible.
    return keras.layers.AveragePooling2D(pool_size=(k, k), strides=(k, k), padding="valid")(x)


def sobel_mag(x):
    """
    Compute Sobel gradient magnitude per-image (expects N,H,W,C).
    Works in TF (tf.image.sobel_edges) and Torch (manual conv).
    Output shape: N,H,W,1
    """
    if os.environ["KERAS_BACKEND"] == "tensorflow":
        # tf.image.sobel_edges -> [N,H,W,C,2]
        s = tf.image.sobel_edges(x)
        gx = s[..., 0]
        gy = s[..., 1]
        mag = tf.sqrt(tf.maximum(gx * gx + gy * gy, 1e-12))
        # Reduce channels then keep single channel
        mag = tf.reduce_mean(mag, axis=-1, keepdims=True)
        return mag
    else:
        # Torch: depthwise conv with Sobel kernels
        # x is torch tensor when using torch backend in train_step_torch;
        # but here this function may be called in TF-graph-like code.
        # We implement a torch-only variant in the torch train step directly.
        raise RuntimeError("sobel_mag() is TF-only in this helper. Torch uses an internal implementation.")


def torch_sobel_mag(x: torch.Tensor) -> torch.Tensor:
    """
    Torch-only Sobel magnitude. x: (N,H,W,C) float tensor.
    Returns (N,H,W,1)
    """
    # Convert NHWC -> NCHW
    x_nchw = x.permute(0, 3, 1, 2)

    kx = torch.tensor([[-1., 0., 1.],
                       [-2., 0., 2.],
                       [-1., 0., 1.]], device=x.device, dtype=x.dtype).view(1, 1, 3, 3)
    ky = torch.tensor([[-1., -2., -1.],
                       [ 0.,  0.,  0.],
                       [ 1.,  2.,  1.]], device=x.device, dtype=x.dtype).view(1, 1, 3, 3)

    # Depthwise per channel
    C = x_nchw.shape[1]
    kx = kx.repeat(C, 1, 1, 1)
    ky = ky.repeat(C, 1, 1, 1)

    gx = torch.nn.functional.conv2d(x_nchw, kx, padding=1, groups=C)
    gy = torch.nn.functional.conv2d(x_nchw, ky, padding=1, groups=C)
    mag = torch.sqrt(torch.clamp(gx * gx + gy * gy, min=1e-12))
    # Mean over channels -> N,1,H,W
    mag = mag.mean(dim=1, keepdim=True)
    # Back to NHWC -> N,H,W,1
    mag = mag.permute(0, 2, 3, 1)
    return mag


# -------------------------
# Main wrapper
# -------------------------
class CycleGAN:
    """Trainer and inference wrapper for the mask <-> SEM CycleGAN (Keras 3, torch or TensorFlow backend).

    Domain A is real SEM, domain B is binary masks; generator `gen_a` maps A -> B
    and `gen_b` maps B -> A. Images are single-channel tiles scaled to [-1, 1]
    (or [0, 1] with binary cross-entropy). Hyper-parameters come from the
    `config` dict (the `cyclegan:` and `run:` sections of config.yaml).
    """
    def __init__(
        self,
        root_dir="./",
        image_shape=(384, 384, 1),
        allow_memory_growth=True,
        use_gpus_no=(0,),
        config: dict | None = None,
        inference_only: bool = False,
    ):
        self.config = config or {}

        # Optional: path of the source YAML, copied into the run folder when training starts.
        # Accepted keys: config["config_yaml_path"] or config["config_yml"].
        self.config_yaml_path = self.config.get("config_yaml_path") or self.config.get("config_yml")

        # -------------------------
        # Defaults
        # -------------------------
        # Training
        self.batch_size = 1
        self.epochs = 50
        # Steps-per-epoch limiter (config `run:` section). Without it,
        # steps/epoch = max(len(trainA), len(trainB)); with it, steps/epoch =
        # ceil(num_simulated_masks / batch_size).
        self.use_limiter = True
        self.num_simulated_masks = 100
        # Gaussian instance noise on disc_b inputs (domain B is binary; see the
        # note at the disc_forward_split call site). 0.0 = off, 0.05-0.15 typical.
        self.disc_b_instance_noise = 0.0
        # Skip instance norm after spectral-normalised convs (they cancel).
        self.sn_skip_norm = True
        # DiffAugment policy, applied to BOTH D(real)/D(fake) and the
        # generator's adversarial path. "" disables it.
        self.diffaug_policy = ""
        self.learning_rate = 5e-5              # kept for backward compat (used if lr_gen/lr_disc not set)
        self.lr_gen = None                     # if None -> use learning_rate
        self.lr_disc = None                    # if None -> use learning_rate
        self.beta1 = 0.5
        self.beta2 = 0.999

        self.use_data_loader = False
        self.preview_interval_epochs = 1

        # Update ratio control
        self.d_steps = 1
        self.g_steps = 1

        # Architecture
        self.filters = 32
        self.num_downsampling_blocks_gen = 3
        self.num_residual_blocks_gen = 9
        self.num_upsampling_blocks_gen = 3
        self.num_downsampling_blocks_disc = 3

        # Multi-scale discriminator
        self.use_multiscale_disc = False
        self.multiscale_downsample = 2
        self.multiscale_weight = 0.5
        self.num_downsampling_blocks_disc_ms = None  # if None -> num_downsampling_blocks_disc

        # Loss weights
        self.lambda_cycle_a = 10
        self.lambda_cycle_b = 10
        self.lambda_identity_a = 0.5
        self.lambda_identity_b = 0.5

        # GAN loss type
        # options: "lsgan" (MSE), "hinge"
        self.gan_loss = "lsgan"

        # R1 regularization (on real images)
        self.use_r1 = False
        self.r1_gamma = 10.0       # typical values 1..10 depending on scale
        self.r1_interval = 1       # apply every N steps (1 = every step)

        # Discriminator regularization legacy
        self.label_smoothing_factor = 0.0
        self.gaussian_noise_value = 0.0

        # Spectral normalization (optional; may no-op if unavailable)
        self.use_spectral_norm = False

        # Structural “axis-following” loss (Mask->SEM i.e. B->A)
        # Encourages edges/texture in fake SEM to align with input mask edges.
        self.use_structural_loss = False
        self.structural_loss_type = "sobel"      # currently only "sobel"
        self.lambda_struct_b2a = 0.0            # weight; if 0 => effectively off even if enabled
        self.structural_blur_sigma = 0.0        # optional blur before sobel (TF only); 0 disables

        # Linear decay
        self.use_linear_decay = True
        # decay_epoch will be derived after config applied

        # Misc
        self.use_skip_connection = False
        self.use_resize_convolution = True
        self.use_binary_crossentropy = False
        self.invert_images = False
        self.image_pool_size = 50

        # Callbacks control
        self.cyclegan_early_stop = 0
        self.cyclegan_topk_k = 10
        self.num_score_img = REALISM_SCORE_NUM_IMG
        self.score_every = REALISM_SCORE_EVERY
        self.kid_subsets = REALISM_KID_SUBSETS
        self.score_tile = REALISM_TILE
        self.score_stride = REALISM_STRIDE

        # Subdir naming (for robustness if repo is reorganized)
        self.cyclegan_subdir = "CycleGAN"

        # -------------------------
        # Apply config overrides
        # -------------------------
        if config is not None:
            for k, v in config.items():
                if hasattr(self, k):
                    setattr(self, k, v)

        # Resolve learning rates
        if self.lr_gen is None:
            self.lr_gen = float(self.learning_rate)
        if self.lr_disc is None:
            self.lr_disc = float(self.learning_rate)

        # decay epoch after overrides
        self.decay_epoch = int(0.75 * self.epochs)

        # Identity loss cannot be combined with the binary cross-entropy cycle loss
        assert not (
            self.use_binary_crossentropy
            and (self.lambda_identity_a > 0 or self.lambda_identity_b > 0)
        ), (
            'In this implementation, binary crossentropy cannot be used with identity mapping. '
            'Set use_binary_crossentropy=False or lambda_identity_a=lambda_identity_b=0.'
        )

        # -------------------------
        # GPU configuration (unchanged)
        # -------------------------
        self.allow_memory_growth = allow_memory_growth
        self.use_gpus_no = use_gpus_no
        if os.environ["KERAS_BACKEND"] == "tensorflow":
            gpus = tf.config.list_physical_devices("GPU")
            if gpus:
                try:
                    if self.allow_memory_growth:
                        for gpu in gpus:
                            tf.config.experimental.set_memory_growth(gpu, True)
                    if len(gpus) > 1:
                        distribution = keras.distribution.DataParallel(devices=gpus)
                        keras.distribution.set_distribution(distribution)
                except RuntimeError as e:
                    print(e)
        elif os.environ["KERAS_BACKEND"] == "torch" and torch.cuda.is_available() and len(self.use_gpus_no) > 1:
            distribution = keras.distribution.DataParallel(devices=(torch.cuda.device(i) for i in self.use_gpus_no))
            keras.distribution.set_distribution(distribution)

        # -------------------------
        # Directories / data lists
        # -------------------------
        self.root_dir = root_dir
        self.image_shape = image_shape
        self.prefix = config.get("run_prefix") or time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())

        self.model_dir = os.path.join(self.root_dir, self.cyclegan_subdir, "Models")

        # Model handles
        self.gen_a = None
        self.gen_b = None
        self.disc_a = None
        self.disc_b = None
        self.disc_a_ms = None
        self.disc_b_ms = None
        self.model = None
        self.data = None
        self.kernel_init = None
        self.gamma_init = None

        # Loss fns
        self.cycle_loss_fn_a = keras.losses.MeanAbsoluteError()
        self.cycle_loss_fn_b = keras.losses.MeanAbsoluteError()
        self.identity_loss_fn_a = keras.losses.MeanAbsoluteError()
        self.identity_loss_fn_b = keras.losses.MeanAbsoluteError()

        # Pools
        self.image_pool_a = ImagePool(batch_size=self.batch_size, pool_size=self.image_pool_size)
        self.image_pool_b = ImagePool(batch_size=self.batch_size, pool_size=self.image_pool_size)

        # Data lists
        base_data = self.config.get("dataset_root") or os.path.join(self.root_dir, self.cyclegan_subdir, "data")
        if inference_only:
            self.train_a = []
            self.test_a = []
            self.train_b = []
            self.test_b = []
        else:
            self.train_a = HelperFunctions.get_image_file_paths_from_directory(os.path.join(base_data, "trainA"))
            self.test_a  = HelperFunctions.get_image_file_paths_from_directory(os.path.join(base_data, "testA"))
            self.train_b = HelperFunctions.get_image_file_paths_from_directory(os.path.join(base_data, "trainB"))
            self.test_b  = HelperFunctions.get_image_file_paths_from_directory(os.path.join(base_data, "testB"))
    # -------------------------
    # Config persistence helpers
    # -------------------------
    def _dump_effective_config_dict(self) -> dict:
        """
        Produce a YAML-safe dict describing the *effective* run configuration.
        This includes:
          - original self.config entries
          - resolved hyperparameters that matter
          - image shape / backend / run metadata
        """
        d = {}
        # start with original config (launcher-provided)
        if isinstance(self.config, dict):
            d.update(self.config)

        # add/override with the resolved core knobs that matter
        d.update({
            "run_prefix": self.prefix,
            "ker_as_backend": os.environ.get("KERAS_BACKEND", ""),
            "root_dir": self.root_dir,
            "cyclegan_subdir": self.cyclegan_subdir,
            "image_shape": tuple(int(x) for x in self.image_shape),
            "batch_size": int(self.batch_size),
            "epochs": int(self.epochs),
            "learning_rate": float(self.learning_rate),
            "lr_gen": float(self.lr_gen),
            "lr_disc": float(self.lr_disc),
            "beta1": float(self.beta1),
            "beta2": float(self.beta2),
            "filters": int(self.filters),
            "num_downsampling_blocks_gen": int(self.num_downsampling_blocks_gen),
            "num_residual_blocks_gen": int(self.num_residual_blocks_gen),
            "num_upsampling_blocks_gen": int(self.num_upsampling_blocks_gen),
            "num_downsampling_blocks_disc": int(self.num_downsampling_blocks_disc),
            "use_multiscale_disc": bool(self.use_multiscale_disc),
            "multiscale_downsample": int(self.multiscale_downsample),
            "multiscale_weight": float(self.multiscale_weight),
            "lambda_cycle_a": float(self.lambda_cycle_a),
            "lambda_cycle_b": float(self.lambda_cycle_b),
            "lambda_identity_a": float(self.lambda_identity_a),
            "lambda_identity_b": float(self.lambda_identity_b),
            "gan_loss": str(self.gan_loss),
            "use_r1": bool(self.use_r1),
            "r1_gamma": float(self.r1_gamma),
            "r1_interval": int(self.r1_interval),
            "label_smoothing_factor": float(self.label_smoothing_factor),
            "gaussian_noise_value": float(self.gaussian_noise_value),
            "use_spectral_norm": bool(self.use_spectral_norm),
            "use_structural_loss": bool(self.use_structural_loss),
            "lambda_struct_b2a": float(self.lambda_struct_b2a),
            "disc_b_instance_noise": float(self.disc_b_instance_noise),
            "sn_skip_norm": bool(self.sn_skip_norm),
            "diffaug_policy": str(self.diffaug_policy),
            "structural_loss_type": str(self.structural_loss_type),
            "structural_blur_sigma": float(self.structural_blur_sigma),
            "use_linear_decay": bool(self.use_linear_decay),
            "decay_epoch": int(self.decay_epoch),
            "use_skip_connection": bool(self.use_skip_connection),
            "use_resize_convolution": bool(self.use_resize_convolution),
            "use_binary_crossentropy": bool(self.use_binary_crossentropy),
            "invert_images": bool(self.invert_images),
            "image_pool_size": int(self.image_pool_size),
            "cyclegan_early_stop": int(self.cyclegan_early_stop) if isinstance(self.cyclegan_early_stop, (int, float)) else self.cyclegan_early_stop,
            "cyclegan_topk_k": int(self.cyclegan_topk_k),
            "preview_interval_epochs": int(self.preview_interval_epochs),
            "num_score_img": int(self.num_score_img),
            "score_every": int(self.score_every),
            "kid_subsets": int(self.kid_subsets),
            "score_tile": int(self.score_tile),
            "score_stride": int(self.score_stride),
            "d_steps": int(self.d_steps),
            "g_steps": int(self.g_steps),
            "config_yaml_path": self.config_yaml_path,
        })
        return d

    def _save_run_config_files(self, run_dir: str) -> None:
        """
        Save config files into run_dir.
        - Always saves config_used.yaml (effective config)
        - If self.config_yaml_path exists, copies it to config_original.yaml
        """
        os.makedirs(run_dir, exist_ok=True)

        # 1) effective config (always)
        cfg_used = self._dump_effective_config_dict()
        used_path = os.path.join(run_dir, "config.yaml")
        with open(used_path, "w") as f:
            yaml.safe_dump(cfg_used, f, sort_keys=False)

        # 2) original YAML copy (optional)
        if self.config_yaml_path and os.path.exists(self.config_yaml_path):
            try:
                shutil.copy2(self.config_yaml_path, os.path.join(run_dir, "config_original.yaml"))
            except Exception as e:
                print(f"[CycleGAN] WARNING: failed to copy original config yaml: {e}")

    # -------------------------
    # Losses
    # -------------------------
    def _gan_generator_loss(self, disc_fake):
        # disc_fake: Patch map output
        if self.gan_loss == "hinge":
            return -keras.ops.mean(disc_fake)
        # lsgan default
        # (use label smoothing only for lsgan)
        target = keras.ops.ones_like(disc_fake) * (1.0 - self.label_smoothing_factor) + (self.label_smoothing_factor / 2.0)
        return keras.losses.MeanSquaredError()(target, disc_fake)

    def _gan_discriminator_loss(self, disc_real, disc_fake):
        if self.gan_loss == "hinge":
            # E[relu(1 - D(real))] + E[relu(1 + D(fake))]
            real_loss = keras.ops.mean(keras.ops.relu(1.0 - disc_real))
            fake_loss = keras.ops.mean(keras.ops.relu(1.0 + disc_fake))
            total = 0.5 * (real_loss + fake_loss)
            return total, real_loss, fake_loss

        # lsgan (MSE)
        target_real = keras.ops.ones_like(disc_real) * (1.0 - self.label_smoothing_factor) + (self.label_smoothing_factor / 2.0)
        target_fake = keras.ops.zeros_like(disc_fake) * (1.0 - self.label_smoothing_factor) + (self.label_smoothing_factor / 2.0)
        mse = keras.losses.MeanSquaredError()
        real_loss = mse(target_real, disc_real)
        fake_loss = mse(target_fake, disc_fake)
        return 0.5 * (real_loss + fake_loss), real_loss, fake_loss

    # Structural loss (TF path via sobel_mag; torch path computed in train_step_torch)
    def _structural_loss_tf(self, mask_b, fake_a):
        # Both tensors are N,H,W,1 in [-1,1] typically
        # Convert to [0,1] for edge calculation stability
        mb = (mask_b + 1.0) * 0.5
        fa = (fake_a + 1.0) * 0.5

        if self.structural_blur_sigma > 0:
            # Blur is not implemented in this TensorFlow path; the setting is ignored here.
            pass

        mb_edge = sobel_mag(mb)
        fa_edge = sobel_mag(fa)

        # Normalize per-image to reduce scale issues
        mb_edge = mb_edge / (tf.reduce_mean(mb_edge, axis=[1, 2, 3], keepdims=True) + 1e-6)
        fa_edge = fa_edge / (tf.reduce_mean(fa_edge, axis=[1, 2, 3], keepdims=True) + 1e-6)

        return tf.reduce_mean(tf.abs(fa_edge - mb_edge))

    # -------------------------
    # LR schedule
    # -------------------------
    def linear_decay(self, epoch, current_lr):
        """Kept for compatibility. See LinearLRDecay for the live schedule.

        Not used with keras.callbacks.LearningRateScheduler: that writes to
        `model.optimizer`, but CycleGanModel.compile() calls
        super().compile() with no optimizer, so Keras installed a default
        rmsprop that nothing trains with. The four real Adam optimizers were
        never touched, and lr_gen was bit-identical at epoch 0 and epoch 199
        across a full 200-epoch run. It also multiplied the ALREADY-decayed LR
        each epoch, making the schedule geometric rather than linear.
        """
        if epoch < self.decay_epoch:
            return current_lr
        power = 1
        initial_lrate = current_lr
        decay = (1 - ((epoch - self.decay_epoch) / float(self.epochs - self.decay_epoch))) ** power
        return initial_lrate * decay

    def _ms_down(self, x):
        f = int(self.multiscale_downsample)
        # backend-safe downsample
        return keras.layers.AveragePooling2D(pool_size=f, strides=f, padding="valid")(x)

    # -------------------------
    # Create model
    # -------------------------
    def create_model(self):
        """Build both generators, both discriminators (plus optional multi-scale ones) and the compiled CycleGanModel.

        Stores them on `self` and returns the model.
        """
        if self.use_binary_crossentropy:
            self.cycle_loss_fn_a = keras.losses.BinaryCrossentropy()
            self.cycle_loss_fn_b = keras.losses.MeanAbsoluteError()
            self.identity_loss_fn_a = keras.losses.BinaryCrossentropy()
            self.identity_loss_fn_b = keras.losses.MeanAbsoluteError()

        self.kernel_init = keras.initializers.GlorotUniform(keras.random.SeedGenerator(0))
        self.gamma_init = "ones"

        # Build generators
        self.gen_a = self.get_resnet_generator(
            name="generator_A",
            filters=self.filters,
            num_downsampling_blocks=self.num_downsampling_blocks_gen,
            num_residual_blocks=self.num_residual_blocks_gen,
            num_upsample_blocks=self.num_upsampling_blocks_gen,
            use_binary_crossentropy=self.use_binary_crossentropy,
        )
        self.gen_b = self.get_resnet_generator(
            name="generator_B",
            filters=self.filters,
            num_downsampling_blocks=self.num_downsampling_blocks_gen,
            num_residual_blocks=self.num_residual_blocks_gen,
            num_upsample_blocks=self.num_upsampling_blocks_gen,
            use_binary_crossentropy=False,
        )

        padding = "valid"  # for torch backend consistency
        self.disc_a = self.get_discriminator(
            name="discriminator_A",
            num_downsampling_blocks=self.num_downsampling_blocks_disc,
            filters=2 * self.filters,
            padding=padding,
            use_spectral_norm=self.use_spectral_norm,
        )
        self.disc_b = self.get_discriminator(
            name="discriminator_B",
            num_downsampling_blocks=self.num_downsampling_blocks_disc,
            filters=2 * self.filters,
            padding=padding,
            use_spectral_norm=self.use_spectral_norm,
        )

        # Multi-scale discriminators (optional)
        if self.use_multiscale_disc:
            n_ms = self.num_downsampling_blocks_disc_ms
            if n_ms is None:
                n_ms = self.num_downsampling_blocks_disc

            # Build MS discriminators on downsampled resolution
            H, W, C = self.image_shape
            ds = int(self.multiscale_downsample) if self.multiscale_downsample else 2
            ms_shape = (H // ds, W // ds, C)

            old_shape = self.image_shape
            self.image_shape = ms_shape
            try:
                self.disc_a_ms = self.get_discriminator(
                    name="discriminator_A_ms",
                    num_downsampling_blocks=n_ms,
                    filters=2 * self.filters,
                    padding=padding,
                    use_spectral_norm=self.use_spectral_norm,
                )
                self.disc_b_ms = self.get_discriminator(
                    name="discriminator_B_ms",
                    num_downsampling_blocks=n_ms,
                    filters=2 * self.filters,
                    padding=padding,
                    use_spectral_norm=self.use_spectral_norm,
                )
            finally:
                self.image_shape = old_shape
        else:
            self.disc_a_ms = None
            self.disc_b_ms = None

        model = CycleGanModel(
            generator_a=self.gen_a,
            generator_b=self.gen_b,
            discriminator_a=self.disc_a,
            discriminator_b=self.disc_b,
            discriminator_a_ms=self.disc_a_ms,
            discriminator_b_ms=self.disc_b_ms,
            image_pool_a=self.image_pool_a,
            image_pool_b=self.image_pool_b,
            lambda_cycle_a=self.lambda_cycle_a,
            lambda_cycle_b=self.lambda_cycle_b,
            lambda_identity_a=self.lambda_identity_a,
            lambda_identity_b=self.lambda_identity_b,
            gan_loss=self.gan_loss,
            use_r1=self.use_r1,
            r1_gamma=self.r1_gamma,
            r1_interval=self.r1_interval,
            d_steps=self.d_steps,
            g_steps=self.g_steps,
            use_multiscale_disc=self.use_multiscale_disc,
            multiscale_downsample=self.multiscale_downsample,
            multiscale_weight=self.multiscale_weight,
            use_structural_loss=self.use_structural_loss,
            lambda_struct_b2a=self.lambda_struct_b2a,
            disc_b_instance_noise=self.disc_b_instance_noise,
            diffaug_policy=self.diffaug_policy,
        )

        model.compile(
            gen_a_optimizer=keras.optimizers.Adam(learning_rate=self.lr_gen, beta_1=self.beta1, beta_2=self.beta2),
            gen_b_optimizer=keras.optimizers.Adam(learning_rate=self.lr_gen, beta_1=self.beta1, beta_2=self.beta2),
            disc_x_optimizer=keras.optimizers.Adam(learning_rate=self.lr_disc, beta_1=self.beta1, beta_2=self.beta2),
            disc_y_optimizer=keras.optimizers.Adam(learning_rate=self.lr_disc, beta_1=self.beta1, beta_2=self.beta2),
            cycle_loss_fn_a=self.cycle_loss_fn_a,
            cycle_loss_fn_b=self.cycle_loss_fn_b,
            identity_loss_fn_a=self.identity_loss_fn_a,
            identity_loss_fn_b=self.identity_loss_fn_b,
            gan_generator_loss_fn=self._gan_generator_loss,
            gan_discriminator_loss_fn=self._gan_discriminator_loss,
            structural_loss_fn_tf=self._structural_loss_tf,
        )

        return model

    # -------------------------
    # Training
    # -------------------------
    def start_training(self):
        """Train from scratch for `epochs` epochs and write the run folder Models/<prefix>/.

        Saves the config copies, top-k realism-score checkpoints, `latest.weights.h5`,
        `model.weights.h5` (best), `training_log.csv` and `final.weights.h5`, and
        preview images under <cyclegan_subdir>/images/<prefix>/. Returns the model.
        """
        run_dir = os.path.join(self.model_dir, self.prefix)
        os.makedirs(run_dir, exist_ok=True)

        images_run_dir = os.path.join(self.root_dir, self.cyclegan_subdir, "images", self.prefix)
        os.makedirs(images_run_dir, exist_ok=True)

        self.decay_epoch = int(0.75 * self.epochs)

        # Persist the configs immediately so they survive a crashed job.
        self._save_run_config_files(run_dir)

        # Load test and train sets
        self.test_a = self.load_images(self.test_a, scale_for_binary_crossentropy=False, invert=self.invert_images)
        self.test_b = self.load_images(self.test_b, scale_for_binary_crossentropy=self.use_binary_crossentropy)

        if not self.use_data_loader:
            self.train_a = self.load_images(self.train_a, scale_for_binary_crossentropy=False, invert=self.invert_images)
            self.train_b = self.load_images(self.train_b, scale_for_binary_crossentropy=self.use_binary_crossentropy)

        # max_a / max_b = None: use every tile (the steps-per-epoch limiter is max_steps).
        self.data = DataLoader(
            self.train_a,
            self.train_b,
            batch_size=self.batch_size,
            use_dataloader=self.use_data_loader,
            scale_for_binary_crossentropy=self.use_binary_crossentropy,
            invert_images=self.invert_images,
            max_a=None,
            max_b=None,
            max_steps=(int(self.num_simulated_masks) // max(1, int(self.batch_size))
                       if self.use_limiter and self.num_simulated_masks else None),
        )
        print(f"[CycleGAN] trainA={len(self.train_a)} trainB={len(self.train_b)} "
              f"steps/epoch={len(self.data)} (limiter={'on' if self.use_limiter else 'off'})")

        if self.model is None:
            self.model = self.create_model()

        plotter = GANMonitor(
            self.test_a,
            self.test_b,
            output_dir=os.path.join(self.root_dir, self.cyclegan_subdir, "images", self.prefix),
            num_img=2,
            num_score_img=self.num_score_img,
            score_every=self.score_every,
            kid_subsets=self.kid_subsets,
            score_tile=self.score_tile,
            score_stride=self.score_stride,
            save_every=self.preview_interval_epochs,
        )

        topk_cb = TopKCheckpoint(run_dir=run_dir, k=getattr(self, "cyclegan_topk_k", 10))
        csv_logger = keras.callbacks.CSVLogger(os.path.join(run_dir, "training_log.csv"), separator=";", append=True)

        callbacks_list = [plotter, topk_cb, csv_logger]

        patience = getattr(self, "cyclegan_early_stop", 0)
        if isinstance(patience, (int, float)) and int(patience) > 0:
            callbacks_list.append(GeneratorEarlyStopping(patience=int(patience)))

        if self.use_linear_decay:
            callbacks_list.append(LinearLRDecay(self.decay_epoch, self.epochs))

        self.model.fit(
            self.data,
            batch_size=self.batch_size,
            epochs=self.epochs,
            callbacks=callbacks_list,
        )

        # Always save final weights (in addition to the top-k callback files)
        final_path = os.path.join(run_dir, "final.weights.h5")
        self.model.save_weights(final_path, overwrite=True)
        return self.model

    # -------------------------
    # Inference
    # -------------------------
    def run_inference(
        self,
        files,
        output_directory,
        source_domain,
        model=None,
        tile_images=False,
        min_overlap=2,
        manage_overlap_mode=2,
        use_gpu=False,
    ):
        """Translate images with a trained generator and save them as 8-bit images.

        Args: `files` is an image folder; `source_domain` selects the direction
        ("a"/"sem" = SEM -> mask, "b"/"mask" = mask -> SEM); `model` is None (newest
        run in the model folder), a weights path, or a built model. With
        `tile_images` (or when the image size differs from the trained tile size) the
        input is tiled, translated per tile and stitched with `min_overlap` /
        `manage_overlap_mode`. Output is min-max scaled to 0-255 and written to
        `output_directory` under the input file names.
        """
        if self.model is None:
            self.model = self.create_model()

            if model is None:
                run_dirs = [d for d in os.listdir(self.model_dir) if os.path.isdir(os.path.join(self.model_dir, d))]
                if not run_dirs:
                    raise RuntimeError(f"No runs found in {self.model_dir}")
                run_dirs = sorted(run_dirs)
                latest_run = run_dirs[-1]
                w_path = os.path.join(self.model_dir, latest_run, "latest.weights.h5")
                if not os.path.exists(w_path):
                    w_path = os.path.join(self.model_dir, latest_run, "model.weights.h5")
                if not os.path.exists(w_path):
                    raise RuntimeError(f"No weights found in {os.path.join(self.model_dir, latest_run)}")
                print(f"[CycleGAN] Loading weights from {w_path}")
                self.model.load_weights(w_path)

            elif isinstance(model, str):
                # model is a weights path
                print(f"[CycleGAN] Loading weights from explicit path: {model}")
                self.model.load_weights(model)

            else:
                # user passed an already-built model
                self.model = model

        sd = (source_domain or "").strip().lower()

        # Explicit routing only (avoid substring traps like "b2a" containing "a")
        A_KEYS = {"a", "a2b", "sem", "sems", "domain_a"}
        B_KEYS = {"b", "b2a", "mask", "masks", "domain_b"}

        if sd in A_KEYS:
            generator_model = self.model.gen_a   # A -> B
        elif sd in B_KEYS:
            generator_model = self.model.gen_b   # B -> A
        else:
            raise ValueError(
                f"Invalid source_domain={source_domain!r}. "
                f"Use one of: {sorted(A_KEYS)} for A->B or {sorted(B_KEYS)} for B->A."
            )

        input_files = HelperFunctions.load_and_preprocess_images(files, normalization_range=(-1, 1))
        file_names = HelperFunctions.get_image_file_paths_from_directory(files)

        if not tile_images and input_files[0].shape != self.image_shape:
            print(
                "[CycleGAN] WARNING: input image shape "
                f"{input_files[0].shape} != trained image_shape {self.image_shape}. "
                "Falling back to tile-based inference."
            )
            tile_images = True

        if os.environ["KERAS_BACKEND"] == "torch":
            if use_gpu:
                device = torch.device("cuda")
            else:
                device = torch.device("cpu")
            generator_model.to(device)
            device_str = "gpu:0" if use_gpu else "cpu"
        else:
            device_str = "gpu:0" if use_gpu else "cpu"

        os.makedirs(output_directory, exist_ok=True)

        with keras.device(device_str):
            for i in tqdm(range(0, input_files.shape[0])):
                input_file = input_files[i]
                if "a" in source_domain.lower() and self.invert_images:
                    input_file *= -1

                if tile_images:
                    tiles = np.asarray(
                        HelperFunctions.tile_image(
                            input_file,
                            self.image_shape[0],
                            self.image_shape[1],
                            min_overlap=min_overlap,
                        )
                    )
                    prediction = np.asarray(
                        [
                            CycleGanModel.to_numpy_array(
                                generator_model(
                                    img.reshape(1, img.shape[0], img.shape[1], img.shape[2]),
                                    training=False,
                                )
                            )[0]
                            for img in tiles
                        ]
                    )
                    img = HelperFunctions.stitch_image(
                        prediction,
                        input_file.shape[1],
                        input_file.shape[0],
                        min_overlap=min_overlap,
                        manage_overlap_mode=manage_overlap_mode,
                    )
                else:
                    prediction = CycleGanModel.to_numpy_array(
                        generator_model(
                            input_file.reshape(1, input_file.shape[0], input_file.shape[1], input_file.shape[2]),
                            training=False,
                        )
                    )
                    img = prediction[0].copy()

                img = img[:, :, 0]
                if sd in B_KEYS and self.invert_images:
                    img *= -1
                img -= np.min(img)
                mx = np.max(img)
                if mx > 0:
                    img /= mx
                img *= 255
                img = img.astype(np.uint8)
                Image.fromarray(img).save(os.path.join(output_directory, os.path.split(file_names[i])[-1]))

    @staticmethod
    def load_images(image_list, scale_for_binary_crossentropy=False, invert=False):
        """Load image files into float32 (N, H, W, 1), scaled to [-1, 1] (or [0, 1] for binary cross-entropy); `invert` flips the sign."""
        r = (0, 1) if scale_for_binary_crossentropy else (-1, 1)
        images = HelperFunctions.load_and_preprocess_images(
            input_dir_or_filelist=image_list,
            threshold_value=None,
            normalization_range=r,
            output_channels=1,
            contrast_optimization_range=None,
        )
        if invert:
            images *= -1.0
        return images

    # -------------------------
    # Network architecture
    # -------------------------
    def residual_block(self, input_tensor, activation, kernel_size=(3, 3), strides=(1, 1), padding="valid", use_bias=False):
        """ResNet block: two reflection-padded 3x3 convolutions with group norm and a skip connection."""
        dim = input_tensor.shape[-1]
        x = ReflectionPadding2D()(input_tensor)
        x = keras.layers.Conv2D(dim, kernel_size, strides=strides, kernel_initializer=self.kernel_init, padding=padding, use_bias=use_bias)(x)
        x = keras.layers.GroupNormalization(axis=3, groups=-1, center=True, gamma_initializer=self.gamma_init, epsilon=1e-5)(x, training=True)
        x = activation(x)

        x = ReflectionPadding2D()(x)
        x = keras.layers.Conv2D(dim, kernel_size, strides=strides, kernel_initializer=self.kernel_init, padding=padding, use_bias=use_bias)(x)
        x = keras.layers.GroupNormalization(axis=3, groups=-1, center=True, gamma_initializer=self.gamma_init, epsilon=1e-5)(x, training=True)
        x = keras.layers.add([input_tensor, x])
        return x

    def downsample(self, x, filters, activation, kernel_size=(3, 3), strides=(2, 2), padding="same", use_bias=False, use_sn=False):
        """Strided convolution + group norm + activation (optionally spectral-normalised).

        Group norm is skipped when spectral norm is on and `sn_skip_norm` is set.
        """
        conv = keras.layers.Conv2D(filters, kernel_size, strides=strides, kernel_initializer=self.kernel_init, padding=padding, use_bias=use_bias)
        conv = maybe_spectral_norm(conv, use_sn)
        x = conv(x)
        # Instance norm directly after a spectral-normalised conv rescales the
        # activations by a learned/data-dependent factor and destroys the
        # Lipschitz bound SN just imposed -- the two cancel. SN-GAN and BigGAN
        # discriminators use no normalisation for exactly this reason. Skip it
        # whenever SN is active so "hinge + spectral norm" actually means that.
        if not (use_sn and self.sn_skip_norm):
            x = keras.layers.GroupNormalization(axis=3, groups=-1, center=True, gamma_initializer=self.gamma_init, epsilon=1e-5)(x, training=True)
        if activation:
            x = activation(x)
        return x

    def upsample(self, x, filters, activation, kernel_size=(3, 3), strides=(2, 2), padding="same", use_bias=False):
        """Upsample by 2 (resize-convolution or transposed convolution) followed by group norm and activation."""
        if self.use_resize_convolution:
            x = keras.layers.UpSampling2D(size=(2, 2))(x)
            x = ReflectionPadding2D()(x)
            x = keras.layers.Conv2D(filters=filters, kernel_size=kernel_size, strides=1, padding="valid", use_bias=use_bias)(x)
        else:
            x = keras.layers.Conv2DTranspose(filters, kernel_size, strides=strides, padding=padding, kernel_initializer=self.kernel_init, use_bias=use_bias)(x)
        x = keras.layers.GroupNormalization(axis=3, groups=-1, center=True, gamma_initializer=self.gamma_init, epsilon=1e-5)(x, training=True)
        if activation:
            x = activation(x)
        return x

    def get_resnet_generator(self, filters=64, num_downsampling_blocks=2, num_residual_blocks=9, num_upsample_blocks=2, name=None, use_binary_crossentropy=False, padding="same"):
        """Build a ResNet generator: 7x7 stem, strided down-blocks, residual blocks, up-blocks, 7x7 output.

        The input is reflection-padded to a multiple of 2**num_downsampling_blocks
        and cropped back afterwards. Output activation is tanh ([-1, 1]) or sigmoid
        ([0, 1]) with `use_binary_crossentropy`.
        """
        img_input = keras.layers.Input(shape=self.image_shape, name=name + "_img_input")

        padding_height = ((2 ** num_downsampling_blocks - img_input.shape[1] % 2 ** num_downsampling_blocks) % 2 ** num_downsampling_blocks)
        padding_width = ((2 ** num_downsampling_blocks - img_input.shape[2] % 2 ** num_downsampling_blocks) % 2 ** num_downsampling_blocks)

        x = ReflectionPadding2D(padding=(padding_width, padding_height))(img_input)
        x = ReflectionPadding2D(padding=(6, 6))(x)

        x = keras.layers.Conv2D(filters, (7, 7), kernel_initializer=self.kernel_init, use_bias=False)(x)
        x = keras.layers.GroupNormalization(axis=3, groups=-1, center=True, gamma_initializer=self.gamma_init, epsilon=1e-5)(x, training=True)
        x = keras.layers.Activation("relu")(x)

        for _ in range(num_downsampling_blocks):
            filters *= 2
            x = self.downsample(x, filters=filters, activation=keras.layers.Activation("relu"), padding=padding)

        for _ in range(num_residual_blocks):
            x = self.residual_block(x, activation=keras.layers.Activation("relu"))

        for _ in range(num_upsample_blocks):
            filters //= 2
            x = self.upsample(x, filters, activation=keras.layers.Activation("relu"), padding=padding)

        x = ReflectionPadding2D(padding=(6, 6))(x)
        x = keras.layers.Conv2D(self.image_shape[-1], (7, 7), padding="valid")(x)
        x = keras.layers.Cropping2D(
            cropping=((padding_height // 2, padding_height // 2 + padding_height % 2),
                      (padding_width // 2, padding_width // 2 + padding_width % 2))
        )(x)

        if self.use_skip_connection:
            shortcut = img_input
            shortcut = keras.layers.Conv2D(filters, (1, 1), kernel_initializer=self.kernel_init, activation=None, use_bias=False)(shortcut)
            shortcut = keras.layers.GroupNormalization(axis=3, groups=-1, center=True, gamma_initializer=self.gamma_init, epsilon=1e-5)(shortcut, training=True)
            shortcut = keras.layers.Activation("relu")(shortcut)

            out = ReflectionPadding2D()(img_input)
            out = keras.layers.Conv2D(filters, (3, 3), kernel_initializer=self.kernel_init, use_bias=False)(out)
            out = keras.layers.GroupNormalization(axis=3, groups=-1, center=True, gamma_initializer=self.gamma_init, epsilon=1e-5)(out, training=True)
            out = keras.layers.Activation("relu")(out)

            out = keras.layers.add([shortcut, out])
            out = keras.layers.GroupNormalization(axis=3, groups=-1, center=True, gamma_initializer=self.gamma_init, epsilon=1e-5)(out, training=True)
            out = keras.layers.Activation("relu")(out)

            x = keras.layers.concatenate([out, x], axis=3)
            x = keras.layers.Conv2D(self.image_shape[-1], (1, 1), kernel_initializer=self.kernel_init, activation=None, use_bias=False)(x)

        if use_binary_crossentropy:
            x = keras.layers.Activation("sigmoid", name=f"output_{name}")(x)
        else:
            x = keras.layers.Activation("tanh", name=f"output_{name}")(x)

        return keras.models.Model(img_input, x, name=name)

    def get_discriminator(self, filters=32, num_downsampling_blocks=3, name=None, padding="same", use_spectral_norm=False):
        """Build a PatchGAN discriminator (4x4 strided convolutions, LeakyReLU 0.2) returning a patch map of real/fake scores."""
        img_input = keras.layers.Input(shape=self.image_shape, name=name + "_img_input")

        x = img_input
        if self.gaussian_noise_value and self.gaussian_noise_value > 0:
            x = keras.layers.GaussianNoise(self.gaussian_noise_value)(x)

        conv0 = keras.layers.Conv2D(filters, (4, 4), strides=(2, 2), padding=padding, kernel_initializer=self.kernel_init)
        conv0 = maybe_spectral_norm(conv0, use_spectral_norm)
        x = conv0(x)
        x = keras.layers.LeakyReLU(0.2)(x)

        for num_downsample_block in range(num_downsampling_blocks):
            filters *= 2
            if self.gaussian_noise_value and self.gaussian_noise_value > 0:
                x = keras.layers.GaussianNoise(self.gaussian_noise_value)(x)

            if num_downsample_block < 3:
                x = self.downsample(
                    x,
                    filters=filters,
                    activation=keras.layers.LeakyReLU(0.2),
                    kernel_size=(4, 4),
                    strides=(2, 2),
                    padding=padding,
                    use_sn=use_spectral_norm,
                )
            else:
                x = self.downsample(
                    x,
                    filters=filters,
                    activation=keras.layers.LeakyReLU(0.2),
                    kernel_size=(4, 4),
                    strides=(1, 1),
                    padding=padding,
                    use_sn=use_spectral_norm,
                )

        if self.gaussian_noise_value and self.gaussian_noise_value > 0:
            x = keras.layers.GaussianNoise(self.gaussian_noise_value)(x)

        conv_out = keras.layers.Conv2D(1, (4, 4), strides=(1, 1), padding=padding, kernel_initializer=self.kernel_init, name=f"output_{name}")
        conv_out = maybe_spectral_norm(conv_out, use_spectral_norm)
        x = conv_out(x)

        return keras.models.Model(inputs=img_input, outputs=x, name=name)


# -------------------------
# DataLoader
# -------------------------
class DataLoader(keras.utils.Sequence):
    """keras Sequence yielding random (SEM, mask) batches of paired-by-chance tiles from the two domains.

    With `use_dataloader` the batches are read from disk lazily; otherwise
    `train_a` / `train_b` are already-loaded arrays. `max_steps` caps the epoch
    length.
    """

    def __init__(
        self,
        train_a,
        train_b,
        batch_size=1,
        max_a=100,
        max_b=100,
        max_steps=None,
        use_dataloader=False,
        scale_for_binary_crossentropy=False,
        invert_images=False,
        **kwargs
    ):
        super().__init__(**kwargs)

        if max_a is not None:
            train_a = random.sample(train_a, min(max_a, len(train_a)))

        if max_b is not None:
            train_b = random.sample(train_b, min(max_b, len(train_b)))

        self.train_a = train_a
        self.train_b = train_b

        self.batch_size = batch_size
        self.use_dataloader = use_dataloader
        self.scale_for_binary_crossentropy = scale_for_binary_crossentropy
        self.invert_images = invert_images

        self.max_steps = max_steps

        self.len_a = len(self.train_a)
        self.len_b = len(self.train_b)

        self.dataset_size = max(self.len_a, self.len_b)

    def __len__(self):

        if self.max_steps is not None:
            return self.max_steps

        return self.dataset_size // self.batch_size

    @property
    def num_batches(self):
        """Number of batches per epoch (same as len())."""
        return self.__len__()

    def __getitem__(self, idx):

        idx_a = np.random.randint(0, self.len_a, self.batch_size)
        idx_b = np.random.randint(0, self.len_b, self.batch_size)

        batch_a = [self.train_a[i] for i in idx_a]
        batch_b = [self.train_b[i] for i in idx_b]

        if self.use_dataloader:

            batch_a = CycleGAN.load_images(
                batch_a,
                scale_for_binary_crossentropy=False,
                invert=self.invert_images
            )

            batch_b = CycleGAN.load_images(
                batch_b,
                scale_for_binary_crossentropy=self.scale_for_binary_crossentropy
            )

        return np.asarray(batch_a), np.asarray(batch_b)

    def on_epoch_end(self):
        """Shuffle both domains at the end of each epoch."""

        np.random.shuffle(self.train_a)
        np.random.shuffle(self.train_b)


@keras.saving.register_keras_serializable()
class ReflectionPadding2D(keras.layers.Layer):
    """Keras layer that pads the height and width of a (N, H, W, C) tensor by reflection; `padding` is (width, height) in total pixels."""
    def __init__(self, padding=(2, 2), **kwargs):
        self.padding = tuple(padding)
        super(ReflectionPadding2D, self).__init__(**kwargs)

    def call(self, input_tensor, mask=None):
        """Pad `input_tensor` by reflection and return it."""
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


# -------------------------
# Core CycleGAN model with:
# - hinge/lsgan selectable
# - R1 selectable
# - D:G ratio
# - multi-scale D selectable
# - structural loss selectable (B->A)
# -------------------------
@keras.saving.register_keras_serializable()
class CycleGanModel(keras.Model):
    """keras.Model holding both generators and discriminators and the CycleGAN training step.

    Supports hinge or LSGAN losses, R1 penalty, spectral-norm discriminators,
    multi-scale discriminators, DiffAugment and the Sobel structural loss for the
    B -> A direction. Inputs are batches (real_a, real_b): SEM and mask tiles.
    """
    def __init__(
        self,
        generator_a,
        generator_b,
        discriminator_a,
        discriminator_b,
        discriminator_a_ms=None,
        discriminator_b_ms=None,
        image_pool_a=None,
        image_pool_b=None,
        lambda_cycle_a=10.0,
        lambda_cycle_b=10.0,
        lambda_identity_a=0.5,
        lambda_identity_b=0.5,
        gan_loss="lsgan",
        use_r1=False,
        r1_gamma=10.0,
        r1_interval=1,
        d_steps=1,
        g_steps=1,
        use_multiscale_disc=False,
        multiscale_downsample=2,
        multiscale_weight=0.5,
        use_structural_loss=False,
        lambda_struct_b2a=0.0,
        disc_b_instance_noise=0.0,
        diffaug_policy="",
        **kwargs,
    ):
        super(CycleGanModel, self).__init__(**kwargs)
        self.gen_a = generator_a
        self.gen_b = generator_b
        self.disc_a = discriminator_a
        self.disc_b = discriminator_b

        self.disc_a_ms = discriminator_a_ms
        self.disc_b_ms = discriminator_b_ms

        self.lambda_cycle_a = float(lambda_cycle_a)
        self.lambda_cycle_b = float(lambda_cycle_b)
        self.lambda_identity_a = float(lambda_identity_a)
        self.lambda_identity_b = float(lambda_identity_b)

        self.gan_loss = gan_loss

        self.use_identity_loss = (self.lambda_identity_a > 0) or (self.lambda_identity_b > 0)

        self.use_r1 = bool(use_r1)
        self.r1_gamma = float(r1_gamma)
        self.r1_interval = int(r1_interval) if r1_interval else 1

        self.d_steps = int(d_steps) if d_steps else 1
        self.g_steps = int(g_steps) if g_steps else 1

        self.use_multiscale_disc = bool(use_multiscale_disc)
        self.multiscale_downsample = int(multiscale_downsample) if multiscale_downsample else 2
        self.multiscale_weight = float(multiscale_weight)

        self.use_structural_loss = bool(use_structural_loss)
        self.lambda_struct_b2a = float(lambda_struct_b2a)
        self.disc_b_instance_noise = float(disc_b_instance_noise)
        self.diffaug_policy = str(diffaug_policy or "")

        self.gen_a_optimizer = None
        self.gen_b_optimizer = None
        self.disc_a_optimizer = None
        self.disc_b_optimizer = None

        self.cycle_loss_fn_a = None
        self.cycle_loss_fn_b = None
        self.identity_loss_fn_a = None
        self.identity_loss_fn_b = None

        self.gan_generator_loss_fn = None
        self.gan_discriminator_loss_fn = None
        self.structural_loss_fn_tf = None

        self.image_pool_a = image_pool_a if image_pool_a is not None else ImagePool(1, 0)
        self.image_pool_b = image_pool_b if image_pool_b is not None else ImagePool(1, 0)

        # Step counter for interval-based penalties
        self._step = 0

        # Metrics
        self.losses_log = {
            "d_a": [], "d_b": [],
            "d_fake_a": [], "d_real_a": [], "d_fake_b": [], "d_real_b": [],
            "g_a": [], "g_b": [],
            "g_adv_a": [], "g_adv_b": [],
            "g_cyc_a": [], "g_cyc_b": [],
            "g_id_a": [], "g_id_b": [],
            "g_struct_b2a": [],
            "r1_a": [], "r1_b": [],
        }

        self.d_a_loss_tracker = keras.metrics.Mean(name="d_a")
        self.d_b_loss_tracker = keras.metrics.Mean(name="d_b")
        self.d_fake_a_loss_tracker = keras.metrics.Mean(name="d_fake_a")
        self.d_fake_b_loss_tracker = keras.metrics.Mean(name="d_fake_b")
        self.d_real_a_loss_tracker = keras.metrics.Mean(name="d_real_a")
        self.d_real_b_loss_tracker = keras.metrics.Mean(name="d_real_b")
        self.g_a_loss_tracker = keras.metrics.Mean(name="g_a")
        self.g_b_loss_tracker = keras.metrics.Mean(name="g_b")
        self.g_adv_a_loss_tracker = keras.metrics.Mean(name="g_adv_a")
        self.g_adv_b_loss_tracker = keras.metrics.Mean(name="g_adv_b")
        self.g_cyc_a_loss_tracker = keras.metrics.Mean(name="g_cyc_a")
        self.g_cyc_b_loss_tracker = keras.metrics.Mean(name="g_cyc_b")
        self.g_id_a_loss_tracker = keras.metrics.Mean(name="g_id_a")
        self.g_id_b_loss_tracker = keras.metrics.Mean(name="g_id_b")
        self.g_struct_b2a_tracker = keras.metrics.Mean(name="g_struct_b2a")
        self.r1_a_tracker = keras.metrics.Mean(name="r1_a")
        self.r1_b_tracker = keras.metrics.Mean(name="r1_b")

        self.built = True

    @property
    def metrics(self):
        """Loss trackers reported to Keras at the end of each epoch."""
        return [
            self.d_a_loss_tracker, self.d_b_loss_tracker,
            self.d_fake_a_loss_tracker, self.d_fake_b_loss_tracker,
            self.d_real_a_loss_tracker, self.d_real_b_loss_tracker,
            self.g_a_loss_tracker, self.g_b_loss_tracker,
            self.g_adv_a_loss_tracker, self.g_adv_b_loss_tracker,
            self.g_cyc_a_loss_tracker, self.g_cyc_b_loss_tracker,
            self.g_id_a_loss_tracker, self.g_id_b_loss_tracker,
            self.g_struct_b2a_tracker,
            self.r1_a_tracker, self.r1_b_tracker,
        ]

    def compile(
        self,
        gen_a_optimizer,
        gen_b_optimizer,
        disc_x_optimizer,
        disc_y_optimizer,
        cycle_loss_fn_a=keras.losses.MeanAbsoluteError(),
        cycle_loss_fn_b=keras.losses.MeanAbsoluteError(),
        identity_loss_fn_a=keras.losses.MeanAbsoluteError(),
        identity_loss_fn_b=keras.losses.MeanAbsoluteError(),
        gan_generator_loss_fn=None,
        gan_discriminator_loss_fn=None,
        structural_loss_fn_tf=None,
        **kwargs,
    ):
        """Attach the four optimizers (gen A/B, disc A/B) and the loss functions."""
        super(CycleGanModel, self).compile(**kwargs)
        self.gen_a_optimizer = gen_a_optimizer
        self.gen_b_optimizer = gen_b_optimizer
        self.disc_a_optimizer = disc_x_optimizer
        self.disc_b_optimizer = disc_y_optimizer

        self.cycle_loss_fn_a = cycle_loss_fn_a
        self.cycle_loss_fn_b = cycle_loss_fn_b
        self.identity_loss_fn_a = identity_loss_fn_a
        self.identity_loss_fn_b = identity_loss_fn_b

        self.gan_generator_loss_fn = gan_generator_loss_fn
        self.gan_discriminator_loss_fn = gan_discriminator_loss_fn
        self.structural_loss_fn_tf = structural_loss_fn_tf

    def train_step(self, batch_data):
        """Run one training step with the implementation for the active KERAS_BACKEND."""
        if os.environ["KERAS_BACKEND"] == "torch":
            return self.train_step_torch(batch_data)
        elif os.environ["KERAS_BACKEND"] == "tensorflow":
            return self.train_step_tensorflow(batch_data)
        else:
            raise NotImplementedError


    # -------------------------
    # Torch train step (SN-safe)
    # -------------------------
    def train_step_torch(self, batch_data):
        """One training step on the torch backend: generator update(s) then discriminator update(s).

        `batch_data` is (real_a, real_b) in [-1, 1]. Returns a dict of losses and
        learning rates for the Keras logs.
        """
        real_a, real_b = batch_data  # a=SEM, b=mask
        self._step += 1

        # Helper: do ONE discriminator forward for real+fake then split
        def diff_augment(x):
            """DiffAugment (Zhao et al. 2020): brightness / contrast / translation.

            Applied to BOTH D(real) and D(fake), and differentiably so the
            generator's adversarial path sees the same transform. With a real
            SEM domain of ~100 tiles this is the standard remedy for a
            discriminator that memorises its training set.
            """
            policy = str(self.diffaug_policy or "")
            if not policy:
                return x
            # "color" is DiffAugment's shorthand for brightness + contrast
            if "color" in policy:
                policy = policy + ",brightness,contrast"
            if "brightness" in policy:
                x = x + (torch.rand(x.size(0), 1, 1, 1, device=x.device, dtype=x.dtype) - 0.5)
            if "contrast" in policy:
                mean = x.mean(dim=[1, 2, 3], keepdim=True)
                f = torch.rand(x.size(0), 1, 1, 1, device=x.device, dtype=x.dtype) + 0.5
                x = (x - mean) * f + mean
            if "translation" in policy:
                # channels-last (N,H,W,C); shift by up to 1/8 of each side
                n, h, w = x.size(0), x.size(1), x.size(2)
                sh, sw = int(h * 0.125), int(w * 0.125)
                if sh > 0 and sw > 0:
                    ty = torch.randint(-sh, sh + 1, (1,), device=x.device).item()
                    tx = torch.randint(-sw, sw + 1, (1,), device=x.device).item()
                    x = torch.roll(x, shifts=(int(ty), int(tx)), dims=(1, 2))
            return x

        def disc_forward_split(disc, real, fake, sigma=0.0):
            # real: (N,H,W,C), fake: (N,H,W,C)
            x = torch.cat([real, fake], dim=0)
            if sigma and sigma > 0.0:
                # Instance noise, applied identically to real and fake so the
                # discriminator cannot separate them by the noise itself.
                x = x + torch.randn_like(x) * float(sigma)
            x = diff_augment(x)
            y = disc(x, training=True)
            y_real, y_fake = torch.chunk(y, 2, dim=0)
            return y_real, y_fake

        # -------------------------
        # 1) Generator steps
        # -------------------------
        g_loss_a_val = 0.0
        g_loss_b_val = 0.0
        g_adv_a_val = 0.0
        g_adv_b_val = 0.0
        g_cyc_a_val = 0.0
        g_cyc_b_val = 0.0
        g_id_a_val = 0.0
        g_id_b_val = 0.0
        g_struct_val = 0.0

        for _ in range(max(1, self.g_steps)):
            fake_b = self.gen_a(real_a, training=True)  # A->B
            fake_a = self.gen_b(real_b, training=True)  # B->A

            cycled_a = self.gen_b(fake_b, training=True)
            cycled_b = self.gen_a(fake_a, training=True)

            if self.use_identity_loss:
                same_a = self.gen_b(real_a, training=True)
                same_b = self.gen_a(real_b, training=True)

            # adversarial (generators)
            # DiffAugment must be applied on the generator's path too, with the
            # same differentiable transform, or D and G see different data.
            disc_fake_a = self.disc_a(diff_augment(fake_a), training=True)
            disc_fake_b = self.disc_b(diff_augment(fake_b), training=True)
            adv_loss_a = self.gan_generator_loss_fn(disc_fake_b)  # gen_a wants disc_b(fake_b) high
            adv_loss_b = self.gan_generator_loss_fn(disc_fake_a)  # gen_b wants disc_a(fake_a) high

            # multi-scale adversarial (optional)
            if self.use_multiscale_disc and (self.disc_a_ms is not None) and (self.disc_b_ms is not None):
                fa_low = avg_pool2x(fake_a, k=self.multiscale_downsample)
                fb_low = avg_pool2x(fake_b, k=self.multiscale_downsample)
                da_ms = self.disc_a_ms(fa_low, training=True)
                db_ms = self.disc_b_ms(fb_low, training=True)
                adv_loss_b = adv_loss_b + self.multiscale_weight * self.gan_generator_loss_fn(da_ms)
                adv_loss_a = adv_loss_a + self.multiscale_weight * self.gan_generator_loss_fn(db_ms)

            # cycle
            cycle_loss_a = self.cycle_loss_fn_a(real_b, cycled_b) * self.lambda_cycle_a
            cycle_loss_b = self.cycle_loss_fn_b(real_a, cycled_a) * self.lambda_cycle_b

            # identity
            if self.use_identity_loss:
                id_loss_a = self.identity_loss_fn_a(real_b, same_b) * self.lambda_cycle_a * self.lambda_identity_a
                id_loss_b = self.identity_loss_fn_b(real_a, same_a) * self.lambda_cycle_b * self.lambda_identity_b
            else:
                id_loss_a = 0.0
                id_loss_b = 0.0

            # structural (B->A only): align edges(fake_a) with edges(real_b)
            if self.use_structural_loss and self.lambda_struct_b2a > 0:
                mb = (real_b + 1.0) * 0.5
                fa = (fake_a + 1.0) * 0.5
                mb_edge = torch_sobel_mag(mb)
                fa_edge = torch_sobel_mag(fa)
                mb_edge = mb_edge / (mb_edge.mean(dim=(1, 2, 3), keepdim=True) + 1e-6)
                fa_edge = fa_edge / (fa_edge.mean(dim=(1, 2, 3), keepdim=True) + 1e-6)
                struct_loss = torch.mean(torch.abs(fa_edge - mb_edge)) * self.lambda_struct_b2a
            else:
                struct_loss = 0.0

            total_gen_loss_a = adv_loss_a + cycle_loss_a + id_loss_a
            total_gen_loss_b = adv_loss_b + cycle_loss_b + id_loss_b + struct_loss

            # IMPORTANT: one backward call, no retain_graph
            total_gen_loss = total_gen_loss_a + total_gen_loss_b

            self.gen_a.zero_grad()
            self.gen_b.zero_grad()
            total_gen_loss.backward()

            with torch.no_grad():
                self.gen_a_optimizer.apply(
                    [v.value.grad for v in self.gen_a.trainable_weights],
                    self.gen_a.trainable_weights,
                )
                self.gen_b_optimizer.apply(
                    [v.value.grad for v in self.gen_b.trainable_weights],
                    self.gen_b.trainable_weights,
                )

            # metrics snapshot
            g_loss_a_val = float(total_gen_loss_a.detach().cpu().item())
            g_loss_b_val = float(total_gen_loss_b.detach().cpu().item())
            g_adv_a_val = float(adv_loss_a.detach().cpu().item())
            g_adv_b_val = float(adv_loss_b.detach().cpu().item())
            g_cyc_a_val = float(cycle_loss_a.detach().cpu().item())
            g_cyc_b_val = float(cycle_loss_b.detach().cpu().item())
            g_id_a_val = float(id_loss_a.detach().cpu().item()) if self.use_identity_loss else 0.0
            g_id_b_val = float(id_loss_b.detach().cpu().item()) if self.use_identity_loss else 0.0
            g_struct_val = float(struct_loss.detach().cpu().item()) if (self.use_structural_loss and self.lambda_struct_b2a > 0) else 0.0

        # -------------------------
        # 2) Discriminator steps
        # -------------------------
        d_a_val = 0.0
        d_b_val = 0.0
        d_a_real_val = 0.0
        d_a_fake_val = 0.0
        d_b_real_val = 0.0
        d_b_fake_val = 0.0
        r1_a_val = 0.0
        r1_b_val = 0.0

        for _ in range(max(1, self.d_steps)):
            # Recompute fakes (fresh) to match standard GAN training; detach for D updates
            with torch.no_grad():

                fake_b = self.gen_a(real_a, training=True)
                fake_a = self.gen_b(real_b, training=True)

            fake_a_det = self.image_pool_a.query(fake_a.detach())
            fake_b_det = self.image_pool_b.query(fake_b.detach())

            # If R1 is enabled this step, we need real inputs requiring grad,
            # but we MUST NOT do extra discriminator forwards (SN-safe).
            do_r1 = self.use_r1 and (self.r1_interval <= 1 or (self._step % self.r1_interval == 0))

            if do_r1:
                real_a_in = real_a.detach().clone().requires_grad_(True)
                real_b_in = real_b.detach().clone().requires_grad_(True)
            else:
                real_a_in = real_a
                real_b_in = real_b

            # ONE forward per discriminator (real+fake), then split
            disc_real_a, disc_fake_a = disc_forward_split(self.disc_a, real_a_in, fake_a_det)
            # Domain B is EXACTLY binary, so disc_b can separate real from fake
            # by asking "is this pixel exactly +/-1", which a tanh generator can
            # never satisfy. Left alone it saturates completely: measured d_b
            # 0.945 -> 0.0002 over 200 epochs while g_adv_a rose 0.11 -> 2.04,
            # i.e. the A->B branch stops carrying gradient information.
            # Instance noise on the B discriminator's inputs removes that
            # degenerate cue without touching the architecture.
            disc_real_b, disc_fake_b = disc_forward_split(
                self.disc_b, real_b_in, fake_b_det, sigma=self.disc_b_instance_noise)

            total_disc_a_loss, disc_a_loss_real, disc_a_loss_fake = self.gan_discriminator_loss_fn(disc_real_a, disc_fake_a)
            total_disc_b_loss, disc_b_loss_real, disc_b_loss_fake = self.gan_discriminator_loss_fn(disc_real_b, disc_fake_b)

            # Multi-scale D (optional) — NOTE: requires MS discriminators built at downsampled shape
            if self.use_multiscale_disc and (self.disc_a_ms is not None) and (self.disc_b_ms is not None):
                ra_low = avg_pool2x(real_a_in, k=self.multiscale_downsample)
                fa_low = avg_pool2x(fake_a_det, k=self.multiscale_downsample)
                rb_low = avg_pool2x(real_b_in, k=self.multiscale_downsample)
                fb_low = avg_pool2x(fake_b_det, k=self.multiscale_downsample)

                da_r, da_f = disc_forward_split(self.disc_a_ms, ra_low, fa_low)
                db_r, db_f = disc_forward_split(self.disc_b_ms, rb_low, fb_low)

                da_ms_total, _, _ = self.gan_discriminator_loss_fn(da_r, da_f)
                db_ms_total, _, _ = self.gan_discriminator_loss_fn(db_r, db_f)

                total_disc_a_loss = total_disc_a_loss + self.multiscale_weight * da_ms_total
                total_disc_b_loss = total_disc_b_loss + self.multiscale_weight * db_ms_total

            # R1 penalty computed from SAME forward pass outputs (no extra D forward)
            if do_r1:
                grad_a = torch.autograd.grad(outputs=disc_real_a.sum(), inputs=real_a_in, create_graph=True)[0]
                grad_b = torch.autograd.grad(outputs=disc_real_b.sum(), inputs=real_b_in, create_graph=True)[0]

                r1_a = 0.5 * self.r1_gamma * (grad_a.pow(2).reshape(grad_a.shape[0], -1).sum(dim=1).mean())
                r1_b = 0.5 * self.r1_gamma * (grad_b.pow(2).reshape(grad_b.shape[0], -1).sum(dim=1).mean())

                total_disc_a_loss = total_disc_a_loss + r1_a
                total_disc_b_loss = total_disc_b_loss + r1_b

                r1_a_val = float(r1_a.detach().cpu().item())
                r1_b_val = float(r1_b.detach().cpu().item())

            # IMPORTANT: one backward call for D, no retain_graph
            total_disc_loss = total_disc_a_loss + total_disc_b_loss

            self.disc_a.zero_grad()
            self.disc_b.zero_grad()
            if self.disc_a_ms is not None:
                self.disc_a_ms.zero_grad()
            if self.disc_b_ms is not None:
                self.disc_b_ms.zero_grad()

            total_disc_loss.backward()

            with torch.no_grad():
                # --- D_A (main + ms) ---
                vars_a = list(self.disc_a.trainable_weights)
                grads_a = [v.value.grad for v in vars_a]

                if self.use_multiscale_disc and (self.disc_a_ms is not None):
                    vars_a += list(self.disc_a_ms.trainable_weights)
                    grads_a += [v.value.grad for v in self.disc_a_ms.trainable_weights]

                self.disc_a_optimizer.apply(grads_a, vars_a)

                # --- D_B (main + ms) ---
                vars_b = list(self.disc_b.trainable_weights)
                grads_b = [v.value.grad for v in vars_b]

                if self.use_multiscale_disc and (self.disc_b_ms is not None):
                    vars_b += list(self.disc_b_ms.trainable_weights)
                    grads_b += [v.value.grad for v in self.disc_b_ms.trainable_weights]

                self.disc_b_optimizer.apply(grads_b, vars_b)

            # metrics snapshot
            d_a_val = float(total_disc_a_loss.detach().cpu().item())
            d_b_val = float(total_disc_b_loss.detach().cpu().item())
            d_a_real_val = float(disc_a_loss_real.detach().cpu().item())
            d_a_fake_val = float(disc_a_loss_fake.detach().cpu().item())
            d_b_real_val = float(disc_b_loss_real.detach().cpu().item())
            d_b_fake_val = float(disc_b_loss_fake.detach().cpu().item())

        # -------------------------
        # Metrics update
        # -------------------------
        self.d_a_loss_tracker.update_state(d_a_val)
        self.d_b_loss_tracker.update_state(d_b_val)
        self.d_fake_a_loss_tracker.update_state(d_a_fake_val)
        self.d_fake_b_loss_tracker.update_state(d_b_fake_val)
        self.d_real_a_loss_tracker.update_state(d_a_real_val)
        self.d_real_b_loss_tracker.update_state(d_b_real_val)

        self.g_a_loss_tracker.update_state(g_loss_a_val)
        self.g_b_loss_tracker.update_state(g_loss_b_val)
        self.g_adv_a_loss_tracker.update_state(g_adv_a_val)
        self.g_adv_b_loss_tracker.update_state(g_adv_b_val)
        self.g_cyc_a_loss_tracker.update_state(g_cyc_a_val)
        self.g_cyc_b_loss_tracker.update_state(g_cyc_b_val)
        self.g_id_a_loss_tracker.update_state(g_id_a_val)
        self.g_id_b_loss_tracker.update_state(g_id_b_val)
        self.g_struct_b2a_tracker.update_state(g_struct_val)
        self.r1_a_tracker.update_state(r1_a_val)
        self.r1_b_tracker.update_state(r1_b_val)

        logs = {m.name: m.result() for m in self.metrics}

        # Report the real LRs (what actually updates weights)
        try:
            logs["lr_gen"]  = float(self.gen_a_optimizer.learning_rate)
            logs["lr_disc"] = float(self.disc_a_optimizer.learning_rate)
        except Exception:
            pass

        return logs

    # -------------------------
    # TensorFlow train step
    # -------------------------
    def train_step_tensorflow(self, batch_data):
        """One training step on the TensorFlow backend (GradientTape); same inputs and logged losses as the torch step."""
        real_a, real_b = batch_data
        self._step += 1

        # Generator updates
        for _ in range(max(1, self.g_steps)):
            with tf.GradientTape(persistent=True) as tape:
                fake_b = self.gen_a(real_a, training=True)
                fake_a = self.gen_b(real_b, training=True)

                cycled_a = self.gen_b(fake_b, training=True)
                cycled_b = self.gen_a(fake_a, training=True)

                if self.use_identity_loss:
                    same_a = self.gen_b(real_a, training=True)
                    same_b = self.gen_a(real_b, training=True)

                disc_fake_a = self.disc_a(fake_a, training=True)
                disc_fake_b = self.disc_b(fake_b, training=True)

                adv_loss_a = self.gan_generator_loss_fn(disc_fake_b)
                adv_loss_b = self.gan_generator_loss_fn(disc_fake_a)

                if self.use_multiscale_disc and (self.disc_a_ms is not None) and (self.disc_b_ms is not None):
                    fa_low = avg_pool2x(fake_a, k=self.multiscale_downsample)
                    fb_low = avg_pool2x(fake_b, k=self.multiscale_downsample)
                    da_ms = self.disc_a_ms(fa_low, training=True)
                    db_ms = self.disc_b_ms(fb_low, training=True)
                    adv_loss_b = adv_loss_b + self.multiscale_weight * self.gan_generator_loss_fn(da_ms)
                    adv_loss_a = adv_loss_a + self.multiscale_weight * self.gan_generator_loss_fn(db_ms)

                cycle_loss_a = self.cycle_loss_fn_a(real_b, cycled_b) * self.lambda_cycle_a
                cycle_loss_b = self.cycle_loss_fn_b(real_a, cycled_a) * self.lambda_cycle_b

                if self.use_identity_loss:
                    id_loss_a = self.identity_loss_fn_a(real_b, same_b) * self.lambda_cycle_a * self.lambda_identity_a
                    id_loss_b = self.identity_loss_fn_b(real_a, same_a) * self.lambda_cycle_b * self.lambda_identity_b
                else:
                    id_loss_a = 0.0
                    id_loss_b = 0.0

                if self.use_structural_loss and self.lambda_struct_b2a > 0 and self.structural_loss_fn_tf is not None:
                    struct_loss = self.structural_loss_fn_tf(real_b, fake_a) * self.lambda_struct_b2a
                else:
                    struct_loss = 0.0

                total_gen_loss_a = adv_loss_a + cycle_loss_a + id_loss_a
                total_gen_loss_b = adv_loss_b + cycle_loss_b + id_loss_b + struct_loss

            self.gen_a_optimizer.apply(tape.gradient(total_gen_loss_a, self.gen_a.trainable_variables), self.gen_a.trainable_variables)
            self.gen_b_optimizer.apply(tape.gradient(total_gen_loss_b, self.gen_b.trainable_variables), self.gen_b.trainable_variables)

        # Discriminator updates
        r1_a_val = 0.0
        r1_b_val = 0.0

        for _ in range(max(1, self.d_steps)):
            with tf.GradientTape(persistent=True) as tape:
                fake_b = self.gen_a(real_a, training=True)
                fake_a = self.gen_b(real_b, training=True)

                disc_real_a = self.disc_a(real_a, training=True)
                disc_fake_a = self.disc_a(self.image_pool_a.query(tf.stop_gradient(fake_a)), training=True)

                disc_real_b = self.disc_b(real_b, training=True)
                disc_fake_b = self.disc_b(self.image_pool_b.query(tf.stop_gradient(fake_b)), training=True)

                total_disc_a_loss, disc_a_loss_real, disc_a_loss_fake = self.gan_discriminator_loss_fn(disc_real_a, disc_fake_a)
                total_disc_b_loss, disc_b_loss_real, disc_b_loss_fake = self.gan_discriminator_loss_fn(disc_real_b, disc_fake_b)

                if self.use_multiscale_disc and (self.disc_a_ms is not None) and (self.disc_b_ms is not None):
                    ra_low = avg_pool2x(real_a, k=self.multiscale_downsample)
                    fa_low = avg_pool2x(self.image_pool_a.query(tf.stop_gradient(fake_a)), k=self.multiscale_downsample)
                    rb_low = avg_pool2x(real_b, k=self.multiscale_downsample)
                    fb_low = avg_pool2x(self.image_pool_b.query(tf.stop_gradient(fake_b)), k=self.multiscale_downsample)

                    da_r = self.disc_a_ms(ra_low, training=True)
                    da_f = self.disc_a_ms(fa_low, training=True)
                    db_r = self.disc_b_ms(rb_low, training=True)
                    db_f = self.disc_b_ms(fb_low, training=True)

                    da_ms_total, _, _ = self.gan_discriminator_loss_fn(da_r, da_f)
                    db_ms_total, _, _ = self.gan_discriminator_loss_fn(db_r, db_f)

                    total_disc_a_loss = total_disc_a_loss + self.multiscale_weight * da_ms_total
                    total_disc_b_loss = total_disc_b_loss + self.multiscale_weight * db_ms_total

                # R1
                if self.use_r1 and (self.r1_interval <= 1 or (self._step % self.r1_interval == 0)):
                    with tf.GradientTape() as gp_tape_a:
                        gp_tape_a.watch(real_a)
                        da = self.disc_a(real_a, training=True)
                    grad_a = gp_tape_a.gradient(tf.reduce_sum(da), real_a)
                    r1_a = 0.5 * self.r1_gamma * tf.reduce_mean(tf.reduce_sum(tf.square(grad_a), axis=[1, 2, 3]))

                    with tf.GradientTape() as gp_tape_b:
                        gp_tape_b.watch(real_b)
                        db = self.disc_b(real_b, training=True)
                    grad_b = gp_tape_b.gradient(tf.reduce_sum(db), real_b)
                    r1_b = 0.5 * self.r1_gamma * tf.reduce_mean(tf.reduce_sum(tf.square(grad_b), axis=[1, 2, 3]))

                    total_disc_a_loss = total_disc_a_loss + r1_a
                    total_disc_b_loss = total_disc_b_loss + r1_b

                    r1_a_val = float(r1_a.numpy())
                    r1_b_val = float(r1_b.numpy())

            vars_a = list(self.disc_a.trainable_variables)
            if self.use_multiscale_disc and (self.disc_a_ms is not None):
                vars_a += list(self.disc_a_ms.trainable_variables)
            grads_a = tape.gradient(total_disc_a_loss, vars_a)
            self.disc_a_optimizer.apply(grads_a, vars_a)

            vars_b = list(self.disc_b.trainable_variables)
            if self.use_multiscale_disc and (self.disc_b_ms is not None):
                vars_b += list(self.disc_b_ms.trainable_variables)
            grads_b = tape.gradient(total_disc_b_loss, vars_b)
            self.disc_b_optimizer.apply(grads_b, vars_b)

            del tape

        # Update metrics
        self.d_a_loss_tracker.update_state(total_disc_a_loss)
        self.d_b_loss_tracker.update_state(total_disc_b_loss)
        self.d_fake_a_loss_tracker.update_state(disc_a_loss_fake)
        self.d_fake_b_loss_tracker.update_state(disc_b_loss_fake)
        self.d_real_a_loss_tracker.update_state(disc_a_loss_real)
        self.d_real_b_loss_tracker.update_state(disc_b_loss_real)

        self.g_a_loss_tracker.update_state(total_gen_loss_a)
        self.g_b_loss_tracker.update_state(total_gen_loss_b)
        self.g_adv_a_loss_tracker.update_state(adv_loss_a)
        self.g_adv_b_loss_tracker.update_state(adv_loss_b)
        self.g_cyc_a_loss_tracker.update_state(cycle_loss_a)
        self.g_cyc_b_loss_tracker.update_state(cycle_loss_b)
        self.g_id_a_loss_tracker.update_state(id_loss_a if self.use_identity_loss else 0.0)
        self.g_id_b_loss_tracker.update_state(id_loss_b if self.use_identity_loss else 0.0)
        self.g_struct_b2a_tracker.update_state(struct_loss if (self.use_structural_loss and self.lambda_struct_b2a > 0) else 0.0)
        self.r1_a_tracker.update_state(r1_a_val)
        self.r1_b_tracker.update_state(r1_b_val)

        logs = {m.name: m.result() for m in self.metrics}

        # Report the real LRs (what actually updates weights)
        try:
            logs["lr_gen"]  = float(self.gen_a_optimizer.learning_rate)
            logs["lr_disc"] = float(self.disc_a_optimizer.learning_rate)
        except Exception:
            pass

        return logs

    @staticmethod
    def to_numpy_array(x):
        """Convert a backend tensor to a detached numpy copy."""
        if os.environ["KERAS_BACKEND"] == "torch":
            if torch.cuda.is_available():
                x = x.cpu()
            return x.data.numpy().copy()
        else:
            return x.numpy().copy()


# -------------------------
# Image pool
# -------------------------
class ImagePool:
    """Buffer of previously generated images (size `pool_size`) used to feed the discriminators a history of fakes."""
    def __init__(self, batch_size=1, pool_size=50):
        self.batch_size = batch_size
        self.pool_size = pool_size
        self.images = []

    def query(self, images):
        """Insert the new images into the pool and return a batch where each is, with probability 0.5, swapped for a stored older image."""
        if self.pool_size <= 0:
            return images

        if os.environ["KERAS_BACKEND"] == "torch":
            # images is torch tensor
            out = []
            for i in range(images.shape[0]):
                img = images[i : i + 1]
                if len(self.images) < self.pool_size:
                    self.images.append(img)
                    out.append(img)
                else:
                    if random.random() > 0.5:
                        idx = random.randint(0, self.pool_size - 1)
                        tmp = self.images[idx].clone()
                        self.images[idx] = img
                        out.append(tmp)
                    else:
                        out.append(img)
            return torch.cat(out, dim=0)

        # TF path
        out = []
        for i in range(images.shape[0]):
            img = images[i : i + 1]
            if len(self.images) < self.pool_size:
                self.images.append(img)
                out.append(img)
            else:
                if random.random() > 0.5:
                    idx = random.randint(0, self.pool_size - 1)
                    tmp = tf.identity(self.images[idx])
                    self.images[idx] = img
                    out.append(tmp)
                else:
                    out.append(img)
        return tf.concat(out, axis=0)


# -------------------------
# Callbacks
# -------------------------
class LinearLRDecay(keras.callbacks.Callback):
    """Linearly decay all four optimizers from their INITIAL LR to ~0.

    keras.callbacks.LearningRateScheduler cannot be used here: it writes to
    `model.optimizer`, and CycleGanModel keeps four separate Adams
    (gen_a/gen_b/disc_a/disc_b) that Keras knows nothing about. Factors are
    computed from the initial LR captured at train start, so the schedule is
    linear rather than a compounding product of per-epoch factors.
    """

    OPT_ATTRS = ("gen_a_optimizer", "gen_b_optimizer", "disc_a_optimizer", "disc_b_optimizer")

    def __init__(self, decay_epoch, total_epochs):
        super().__init__()
        self.decay_epoch = int(decay_epoch)
        self.total_epochs = int(total_epochs)
        self._initial = {}

    def on_train_begin(self, logs=None):
        """Record the initial learning rate of each optimizer."""
        for attr in self.OPT_ATTRS:
            opt = getattr(self.model, attr, None)
            if opt is not None:
                self._initial[attr] = float(keras.ops.convert_to_numpy(opt.learning_rate))

    def on_epoch_begin(self, epoch, logs=None):
        """Hold the learning rate until `decay_epoch`, then decay it linearly to zero at `total_epochs`."""
        span = max(1, self.total_epochs - self.decay_epoch)
        frac = 1.0 if epoch < self.decay_epoch else max(0.0, 1.0 - (epoch - self.decay_epoch) / float(span))
        for attr, lr0 in self._initial.items():
            opt = getattr(self.model, attr, None)
            if opt is not None:
                opt.learning_rate = lr0 * frac
        # train_step_torch already logs lr_gen/lr_disc straight off the
        # optimizers, so the decay now shows up in training_log.csv by itself.


class GeneratorEarlyStopping(keras.callbacks.Callback):
    """Stop training when the checkpoint score (or mean generator loss) has not improved for `patience` epochs; a NaN/Inf metric stops immediately."""
    def __init__(self, patience: int = 0):
        super().__init__()
        self.patience = int(patience) if patience is not None else 0
        self.best = None
        self.wait = 0

    def on_epoch_end(self, epoch, logs=None):
        """Update the best metric and stop training after `patience` epochs without improvement."""
        if self.patience <= 0:
            return
        logs = logs or {}

        # Prefer task-specific checkpoint score if available
        metric = logs.get("ckpt_score", None)

        if metric is None:
            # Fallback to old behavior
            g_a = logs.get("g_a")
            g_b = logs.get("g_b")
            if g_a is None or g_b is None:
                return
            try:
                metric = float(g_a + g_b) / 2.0
            except Exception:
                return
        else:
            try:
                metric = float(metric)
            except Exception:
                return

        if np.isnan(metric) or np.isinf(metric):
            print(f"[EarlyStop] NaN/Inf metric at epoch {epoch + 1}; stopping training.")
            self.model.stop_training = True
            return

        if self.best is None or metric < self.best - 1e-8:
            self.best = metric
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                print(f"[EarlyStop] No metric improvement for {self.patience} epochs; stopping at epoch {epoch + 1}.")
                self.model.stop_training = True


class TopKCheckpoint(keras.callbacks.Callback):
    """Save weights every epoch and keep only the `k` best checkpoints (lowest score).

    Files: ckpt_epoch-NNNN_ckptscore-X.XXXXXX.weights.h5, plus `latest.weights.h5`
    and `model.weights.h5` (best so far).
    """
    def __init__(self, run_dir, k=10, latest_name="latest.weights.h5"):
        super().__init__()
        self.run_dir = run_dir
        self.k = max(1, int(k))
        self.latest_name = latest_name
        os.makedirs(self.run_dir, exist_ok=True)
        self.best = None  # (metric, path)

    def on_epoch_end(self, epoch, logs=None):
        """Save this epoch's weights named with its score, refresh the latest/best copies and prune to the top k."""
        logs = logs or {}

        # Prefer task-specific checkpoint score if available
        metric = logs.get("ckpt_score", None)
        tag = "ckptscore"

        if metric is None:
            # Fallback to old behavior
            g_a = logs.get("g_a")
            g_b = logs.get("g_b")
            if g_a is None or g_b is None:
                print("[TopKCheckpoint] WARNING: 'ckpt_score' missing and 'g_a' or 'g_b' not in logs; skipping checkpoint.")
                return
            try:
                metric = float(g_a + g_b) / 2.0
            except Exception:
                print("[TopKCheckpoint] WARNING: could not convert g_a/g_b to float; skipping checkpoint.")
                return
            tag = "gmean"
        else:
            try:
                metric = float(metric)
            except Exception:
                print("[TopKCheckpoint] WARNING: could not convert ckpt_score to float; skipping checkpoint.")
                return

        if np.isnan(metric) or np.isinf(metric):
            print(f"[TopKCheckpoint] Skipping epoch {epoch + 1}: metric is NaN/Inf.")
            return

        epoch_idx = epoch + 1
        fname = f"ckpt_epoch-{epoch_idx:04d}_{tag}-{metric:.6f}.weights.h5"
        fpath = os.path.join(self.run_dir, fname)

        # Save weights only (Keras 3-safe)
        self.model.save_weights(fpath, overwrite=True)

        # latest pointer
        if self.latest_name:
            latest_path = os.path.join(self.run_dir, self.latest_name)
            try:
                if os.path.exists(latest_path):
                    os.remove(latest_path)
            except OSError:
                pass
            try:
                shutil.copy2(fpath, latest_path)
            except Exception as e:
                print(f"[TopKCheckpoint] WARNING: failed to copy latest weights: {e}")

        # best pointer
        if self.best is None or metric < self.best[0]:
            self.best = (metric, fpath)
            best_path = os.path.join(self.run_dir, "model.weights.h5")
            try:
                if os.path.exists(best_path):
                    os.remove(best_path)
            except OSError:
                pass
            try:
                shutil.copy2(fpath, best_path)
            except Exception as e:
                print(f"[TopKCheckpoint] WARNING: failed to copy best weights: {e}")

        self._prune_checkpoints()

    def _prune_checkpoints(self):
        pattern = os.path.join(self.run_dir, "ckpt_epoch-*.weights.h5")
        files = glob.glob(pattern)
        if len(files) <= self.k:
            return

        def parse_metric(path):
            base = os.path.basename(path)
            try:
                if "ckptscore-" in base:
                    metric_str = base.split("ckptscore-", 1)[1].replace(".weights.h5", "")
                elif "gmean-" in base:
                    metric_str = base.split("gmean-", 1)[1].replace(".weights.h5", "")
                else:
                    return float("inf")
                return float(metric_str)
            except Exception:
                return float("inf")

        scored = [(parse_metric(p), p) for p in files]
        scored.sort(key=lambda x: x[0])  # lower is better

        keep = set(p for (_, p) in scored[: self.k])
        for (_, p) in scored[self.k :]:
            if p in keep:
                continue
            try:
                os.remove(p)
            except OSError:
                pass


class GANMonitor(keras.callbacks.Callback):
    """Epoch callback that writes preview images and computes the realism checkpoint score.

    The score (`ckpt_score`, lower is better) is KID between real and generated
    SEM tiles plus a radial power-spectrum term.
    """
    def __init__(
        self,
        test_a,
        test_b,
        output_dir,
        num_img=2,
        num_score_img=REALISM_SCORE_NUM_IMG,
        save_every=1,
        score_every=REALISM_SCORE_EVERY,
        kid_subsets=REALISM_KID_SUBSETS,
        score_tile=REALISM_TILE,
        score_stride=REALISM_STRIDE,
    ):
        super(GANMonitor, self).__init__()
        self.num_img = num_img
        self.num_score_img = int(num_score_img)
        self.test_a = test_a
        self.test_b = test_b
        self.output_dir = output_dir
        self.save_every = 1 if save_every is None else int(save_every)
        self.score_every = 1 if score_every is None else int(score_every)
        self.kid_subsets = max(1, int(kid_subsets))
        self.score_tile = int(score_tile)
        self.score_stride = int(score_stride)

    def on_epoch_end(self, epoch, logs=None):
        """Compute `ckpt_score` into the logs every `score_every` epochs and save a preview every `save_every` epochs."""
        logs = logs or {}
        logs.setdefault("ckpt_score", None)

        if self.score_every > 0 and (epoch + 1) % self.score_every == 0:
            try:
                logs["ckpt_score"] = float(self.compute_ckpt_score(self.model, nex=self.num_score_img))
            except Exception as e:
                print(f"[GANMonitor] WARNING: failed to compute ckpt_score: {e}")

        if self.save_every <= 0:
            return
        if (epoch + 1) % self.save_every != 0:
            return
            
        # This keeps using the original 2 for the preview images
        self.plot_reconstruction(self.model, epoch + 1, nex=self.num_img)

    # --------------------------------------------------------------
    # Realism-based checkpoint score (KID + radial power spectrum)
    # --------------------------------------------------------------
    # KID: Bińkowski et al. 2018, "Demystifying MMD GANs". Unbiased at small
    #      sample counts, unlike FID. InceptionV3 features.
    # RPS: average radial Fourier power spectrum of patches, log-scaled. Catches
    #      over-sharpened / cartoon outputs whose frequency content is wrong.
    # The previous contrast+edge score unboundedly rewarded white-on-black
    # outputs and selected unrealistic checkpoints; this replaces it.
    def _to_uint8_rgb(self, arr_neg11):
        import torch
        a = np.asarray(arr_neg11)
        if a.ndim == 3:
            a = a[..., None]
        a = a[..., 0]
        a = np.clip((a + 1.0) * 127.5, 0, 255).astype(np.uint8)
        a3 = np.stack([a, a, a], axis=1)
        return torch.from_numpy(a3)

    def _tile_neg11(self, arr_neg11, tile=256, stride=128):
        a = np.asarray(arr_neg11)
        out = []
        for k in range(a.shape[0]):
            img = a[k, :, :, 0]
            H, W = img.shape
            if H < tile or W < tile:
                continue
            for y in range(0, H - tile + 1, stride):
                for x in range(0, W - tile + 1, stride):
                    out.append(img[y:y+tile, x:x+tile])
        if not out:
            return np.empty((0, tile, tile, 1), dtype=a.dtype)
        return np.stack(out, axis=0)[..., None]

    def _radial_power_spectrum(self, tiles_neg11):
        arr = np.asarray(tiles_neg11)[..., 0].astype(np.float32)
        if arr.shape[0] == 0:
            return np.zeros(1, dtype=np.float32)
        N, H, W = arr.shape
        arr = arr - arr.mean(axis=(1, 2), keepdims=True)
        wy = np.hanning(H).astype(np.float32)[:, None]
        wx = np.hanning(W).astype(np.float32)[None, :]
        arr = arr * (wy * wx)
        F = np.fft.fftshift(np.fft.fft2(arr, axes=(1, 2)), axes=(1, 2))
        P = F.real * F.real + F.imag * F.imag
        cy, cx = H // 2, W // 2
        yy, xx = np.indices((H, W))
        r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        n_bins = min(H, W) // 2
        r_int = np.clip(r.astype(int), 0, n_bins - 1).ravel()
        counts = np.bincount(r_int, minlength=n_bins)[:n_bins].astype(np.float64) + 1e-12
        rps = np.zeros((N, n_bins), dtype=np.float64)
        for k in range(N):
            rps[k] = np.bincount(r_int, weights=P[k].ravel(), minlength=n_bins)[:n_bins] / counts
        return np.log1p(rps.mean(axis=0))

    def _ensure_realism_init(self):
        if getattr(self, "_realism_ready", False):
            return
        real_tiles = self._tile_neg11(self.test_a, tile=self.score_tile, stride=self.score_stride)
        self._real_rps = self._radial_power_spectrum(real_tiles)
        self._real_tiles_u8_rgb = self._to_uint8_rgb(real_tiles)
        n = int(self._real_tiles_u8_rgb.shape[0])
        # KID needs subset_size <= min(n_real, n_fake).
        # `subset_size` (samples per subset) is distinct from `kid_subsets`
        # (how many subsets are drawn); using kid_subsets here would estimate
        # MMD from a handful of feature vectors and make the epoch ranking
        # used by TopKCheckpoint close to random.
        self._kid_subset_size = max(2, min(n, REALISM_KID_MAX_SUBSET_SIZE))
        self._realism_ready = True
        print(f"[GANMonitor] realism eval ready: {n} real tiles "
              f"(subset_size={self._kid_subset_size}, subsets={self.kid_subsets}, "
              f"tile={self.score_tile}, stride={self.score_stride}, rps_bins={len(self._real_rps)})")

    def compute_ckpt_score(self, model, nex=4):
        """
        Lower is better. KID(real,fake) + alpha * L1(log radial power spectrum).
        Realism-based, unbiased at small sample counts.
        """
        try:
            from torchmetrics.image.kid import KernelInceptionDistance
        except Exception as e:
            raise RuntimeError(
                "compute_ckpt_score needs torchmetrics[image]: "
                "`pip install torchmetrics[image]`"
            ) from e
        import torch

        self._ensure_realism_init()
        if self._real_tiles_u8_rgb.shape[0] == 0:
            return 0.0

        n = min(int(nex), len(self.test_b))
        fakes = []
        for i in range(n):
            fakeA_t = model.gen_b(self.test_b[i:i+1], training=False)
            fakeA = CycleGanModel.to_numpy_array(fakeA_t)[0, :, :, 0]
            fakes.append(fakeA[..., None])
        if not fakes:
            return float("inf")
        fakes = np.stack(fakes, axis=0)

        fake_tiles = self._tile_neg11(fakes, tile=self.score_tile, stride=self.score_stride)
        if fake_tiles.shape[0] == 0:
            return float("inf")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        sub = min(self._kid_subset_size, fake_tiles.shape[0])
        kid = KernelInceptionDistance(subset_size=sub, subsets=self.kid_subsets, normalize=False).to(device)
        kid.update(self._real_tiles_u8_rgb.to(device), real=True)
        kid.update(self._to_uint8_rgb(fake_tiles).to(device), real=False)
        kid_mean, _ = kid.compute()
        kid_val = float(kid_mean)

        fake_rps = self._radial_power_spectrum(fake_tiles)
        denom = float(np.mean(np.abs(self._real_rps))) + 1e-6
        rps_dist = float(np.mean(np.abs(self._real_rps - fake_rps)) / denom)

        # alpha keeps RPS in the same ~order as KID so neither term dominates.
        alpha = 0.5
        return kid_val + alpha * rps_dist

    def plot_reconstruction(self, model, epoch, nex=2):
        """Save a preview PNG with `nex` samples: input, translation, cycle reconstruction and mask overlay for both A-B-A and B-A-B."""
        w = self.test_a.shape[2]
        h = self.test_a.shape[1]
        n = min(nex, len(self.test_a), len(self.test_b))

        # 2 rows per sample (ABA, BAB), 4 columns per row
        canvas = np.zeros((2 * n * h, 4 * w, 3), dtype=np.uint8)

        def norm_u8(x2d):
            x = x2d.astype(np.float32)
            x -= x.min()
            mx = x.max()
            if mx > 0:
                x /= mx
            return (255.0 * x).astype(np.uint8)

        def bin_u8(x2d, thr=127):
            return (x2d >= thr).astype(np.uint8)

        def boundary_mask(binary01):
            # binary01: 0/1 uint8
            up = np.pad(binary01[1:, :], ((0, 1), (0, 0)), mode="constant")
            dn = np.pad(binary01[:-1, :], ((1, 0), (0, 0)), mode="constant")
            lf = np.pad(binary01[:, 1:], ((0, 0), (0, 1)), mode="constant")
            rt = np.pad(binary01[:, :-1], ((0, 0), (1, 0)), mode="constant")
            b = binary01
            # boundary: pixels where any 4-neighbor differs
            bd = ((b != up) | (b != dn) | (b != lf) | (b != rt)) & (b == 1)
            return bd.astype(np.uint8)

        def overlay_boundary(base_gray_u8, boundary01_u8):
            # base -> RGB
            rgb = np.stack([base_gray_u8]*3, axis=-1)
            # draw boundary in green
            rgb[boundary01_u8.astype(bool), 0] = 0
            rgb[boundary01_u8.astype(bool), 1] = 255
            rgb[boundary01_u8.astype(bool), 2] = 0
            return rgb

        for i in range(n):
            # ---------- A -> B -> A ----------
            A = self.test_a[i, :, :, 0]
            A_u8 = norm_u8(A)

            fakeB_t = model.gen_a(self.test_a[i:i+1], training=False)
            fakeB = CycleGanModel.to_numpy_array(fakeB_t)[0, :, :, 0]
            fakeB_u8 = norm_u8(fakeB)

            cycA_t = model.gen_b(model.gen_a(self.test_a[i:i+1], training=False), training=False)
            cycA = CycleGanModel.to_numpy_array(cycA_t)[0, :, :, 0]
            cycA_u8 = norm_u8(cycA)

            # Overlay: boundary of fakeB on A
            fakeB_bin = bin_u8(fakeB_u8, thr=127)
            fakeB_bd = boundary_mask(fakeB_bin)
            ov_ABA = overlay_boundary(A_u8, fakeB_bd)

            r0 = (2 * i) * h
            # col0: A
            canvas[r0:r0+h, 0*w:1*w, :] = np.stack([A_u8]*3, axis=-1)
            # col1: A->B
            canvas[r0:r0+h, 1*w:2*w, :] = np.stack([fakeB_u8]*3, axis=-1)
            # col2: A->B->A
            canvas[r0:r0+h, 2*w:3*w, :] = np.stack([cycA_u8]*3, axis=-1)
            # col3: overlay
            canvas[r0:r0+h, 3*w:4*w, :] = ov_ABA

            # ---------- B -> A -> B ----------
            B = self.test_b[i, :, :, 0]
            B_u8 = norm_u8(B)

            fakeA_t = model.gen_b(self.test_b[i:i+1], training=False)
            fakeA = CycleGanModel.to_numpy_array(fakeA_t)[0, :, :, 0]
            fakeA_u8 = norm_u8(fakeA)

            cycB_t = model.gen_a(model.gen_b(self.test_b[i:i+1], training=False), training=False)
            cycB = CycleGanModel.to_numpy_array(cycB_t)[0, :, :, 0]
            cycB_u8 = norm_u8(cycB)

            # Overlay: boundary of input B on fakeA (diagnostic)
            B_bin = bin_u8(B_u8, thr=127)
            B_bd = boundary_mask(B_bin)
            ov_BAB = overlay_boundary(fakeA_u8, B_bd)

            r1 = (2 * i + 1) * h
            # col0: B
            canvas[r1:r1+h, 0*w:1*w, :] = np.stack([B_u8]*3, axis=-1)
            # col1: B->A
            canvas[r1:r1+h, 1*w:2*w, :] = np.stack([fakeA_u8]*3, axis=-1)
            # col2: B->A->B
            canvas[r1:r1+h, 2*w:3*w, :] = np.stack([cycB_u8]*3, axis=-1)
            # col3: overlay
            canvas[r1:r1+h, 3*w:4*w, :] = ov_BAB

        os.makedirs(self.output_dir, exist_ok=True)
        Image.fromarray(canvas).save(os.path.join(self.output_dir, f"epoch_{epoch:04d}.png"))
