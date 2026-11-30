"""Tiny forward/shape checks of the network builders (CPU, 64x64 input)."""
import numpy as np
import pytest

pytest.importorskip("keras")
pytest.importorskip("torch")

import keras  # noqa: E402

SHAPE = (64, 64, 1)


@pytest.mark.parametrize("builder", ["build_unetpp", "build_multires_unet"])
def test_local_unet_forward(load, builder):
    arch = load("UNet/local", "unet_architecture")
    inputs = keras.layers.Input(shape=SHAPE)
    outputs = getattr(arch.SegmentationUNet, builder)(inputs, output_channels=1, conv_filters=4)
    model = keras.models.Model(inputs, outputs)
    out = model.predict(np.zeros((1, *SHAPE), np.float32), verbose=0)
    assert out.shape == (1, 64, 64, 1)
    assert np.all((out >= 0) & (out <= 1))  # sigmoid output


def test_library_unetpp_forward(load):
    torch = pytest.importorskip("torch")
    pytest.importorskip("segmentation_models_pytorch")
    infer = load("UNet/library", "infer_UNet")
    model = infer.build_model(
        {"model": {"architecture": "unetplusplus", "encoder_name": "resnet18", "in_channels": 1, "classes": 1}}
    ).eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 1, 64, 64))
    assert tuple(out.shape) == (1, 1, 64, 64)


@pytest.mark.parametrize("variant", ["h5", "keras"])
def test_cyclegan_generator_forward(load, variant, tmp_path):
    mod = load(f"CycleGAN/{variant}", "CycleGAN")
    kwargs = {"config": {}, "inference_only": True} if variant == "h5" else {}
    gan = mod.CycleGAN(root_dir=str(tmp_path), image_shape=SHAPE, **kwargs)
    gan.kernel_init = keras.initializers.GlorotUniform(seed=0)
    gan.gamma_init = "ones"
    gan.use_skip_connection = False
    gen = gan.get_resnet_generator(
        filters=4, num_downsampling_blocks=2, num_residual_blocks=1, num_upsample_blocks=2, name="g_test"
    )
    out = gen.predict(np.zeros((1, *SHAPE), np.float32), verbose=0)
    assert out.shape == (1, 64, 64, 1)
    assert np.all(np.abs(out) <= 1.0 + 1e-6)  # tanh output
