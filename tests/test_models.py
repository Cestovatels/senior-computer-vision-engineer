"""Decoder/encoder combinations, re-parameterization and the claims made in references/encoders.md."""

import pytest
import segmentation_models_pytorch as smp
import timm
import torch
from models import CVModel, Deploy, reparameterize
from recommend import ENCODERS

COMBOS = [
    ("Unet", "mobilenetv4_conv_medium.e500_r256_in1k", {}),
    ("UnetPlusPlus", "tf_efficientnetv2_s.in21k_ft_in1k", {}),
    ("FPN", "hgnetv2_b4.ssld_stage2_ft_in1k", {}),
    ("Segformer", "convnext_tiny.in12k_ft_in1k", {}),
    ("UPerNet", "convnext_tiny.dinov3_lvd1689m", {"decoder_channels": 128}),
    ("DPT", "vit_small_patch16_dinov3.lvd1689m", {"dynamic_img_size": True}),
    ("Unet", "repvit_m1_1.dist_300e_in1k", {}),
]


def build(arch, encoder, decoder=None, **kw):
    cfg = dict(task="segmentation", mode="multiclass", classes=["a", "b"], data=dict(size=[128, 128]))
    return CVModel({**cfg, "model": dict(arch=arch, encoder=encoder, decoder=decoder or {}, **kw)}, pretrained=False).eval()


@pytest.mark.parametrize("arch,encoder,decoder", COMBOS)
def test_build_and_reparameterize(arch, encoder, decoder):
    model, x = build(arch, encoder, decoder, aux_cls=True), torch.randint(0, 255, (2, 3, 128, 128), dtype=torch.uint8)
    with torch.no_grad():
        before = Deploy(model, seg_output="probs")(x)
        after = Deploy(reparameterize(model), seg_output="probs")(x)
        classmap, present = Deploy(model)(x)
    assert before[0].shape == (2, 3, 128, 128) and present.shape == (2, 2)
    assert classmap.dtype == torch.uint8 and classmap.shape == (2, 128, 128)
    assert torch.allclose(before[0], after[0], atol=1e-4)


@pytest.mark.parametrize("key", ENCODERS)
def test_encoder_table_is_correct(key):
    name, params, stride, license_ = ENCODERS[key]
    assert timm.get_pretrained_cfg(name).license == license_
    features = timm.create_model(name, features_only=True, pretrained=False)
    assert features.feature_info.reduction()[0] == stride
    assert abs(sum(p.numel() for p in timm.create_model(name, num_classes=0).parameters()) / 1e6 - params) < 0.3


def test_stride4_encoder_gives_unet_an_empty_half_resolution_skip():
    encoder = smp.Unet("tu-convnext_tiny.in12k_ft_in1k", encoder_weights=None).encoder
    assert encoder(torch.zeros(1, 3, 64, 64))[1].shape == (1, 0, 32, 32)


@pytest.mark.parametrize("name", ["convnextv2_tiny.fcmae_ft_in22k_in1k", "convnext_tiny.eupe_lvd1689m"])
def test_documented_noncommercial_weights(name):
    license_ = timm.get_pretrained_cfg(name).license
    assert "-nc" in license_ or "noncommercial" in license_
