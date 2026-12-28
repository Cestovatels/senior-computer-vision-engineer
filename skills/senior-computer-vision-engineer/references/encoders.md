# Encoders, pretraining, decoders and speed
Verified December 2026 with smp 0.6.0 + timm 1.0.32. Compatibility, strides and licenses were read by running the code; the encoder table is covered by `tests/test_models.py` in the repository.

## Contents
1. Encoder table · 2. Incompatible encoders · 3. Choosing pretraining · 4. Licenses · 5. Decoders · 6. Measured speed

## 1. Encoder table
smp takes timm encoders with a `tu-` prefix (`models.py` adds it). In smp 0.6 set `encoder_weights=True` and keep the weight tag in the name: `tu-convnext_tiny.in12k_ft_in1k`.

| Encoder (timm) | M params | First stride | Use for |
|---|---|---|---|
| `mobilenetv4_conv_small.e2400_r224_in1k` | 2.5 | **2** | CPU, mobile, lowest memory |
| `mobilenetv4_conv_medium.e500_r256_in1k` | 8.4 | **2** | production default, strong on thin structures |
| `tf_efficientnetv2_s.in21k_ft_in1k` | 20.2 | **2** | thin structures on GPU, in21k pretraining |
| `resnet50d.ra4_e3600_r224_in1k` | 23.5 | **2** | plain convolutions, broad compiler/NPU support |
| `hgnetv2_b2/b4.ssld_stage2_ft_in1k` | 9 / 18 | 4 | fast plain convolutions for GPU/TensorRT (the D-FINE and DEIM backbone family) |
| `repvit_m1_1.dist_300e_in1k` | 7.8 | 4 | mobile NPUs; folded into single branches at export (`reparameterize`) |
| `convnext_nano.r384_ad_in12k` | 15 | 4 | small but in12k-pretrained |
| `convnext_tiny.in12k_ft_in1k` | 27.8 | 4 | strong backbone with a permissive license |
| `convnext_tiny/small.dinov3_lvd1689m` | 28 / 50 | 4 | strongest candidate on little data; DINOv3 license |
| `pvt_v2_b0/b2.in1k` | 3.4 / 25 | 4 | hierarchical transformer, SegFormer-like |
| `vit_small_patch16_dinov3.lvd1689m` | 21.6 | 16 | only with `DPT`; batch processing |

**Why the first stride matters:** when an encoder starts at 1/4, smp inserts a zero-channel placeholder at 1/2. That Unet stage gets no skip, so 2-3 px lines and edges are guessed from 1/4 features. This is why "thin edges → ConvNeXt + Unet" is a poor rule. Try a stride-2 encoder first.

## 2. Encoders that failed with smp Unet/FPN
`swin*`, `swinv2_cr*`, `maxvit_*_tf_512` (fixed window/resolution), `efficientformerv2` (fixed resolution), `csatv2` (starts at stride 8). If you need something Swin-like, use smp's own `mit_b0-b5` or `pvt_v2`. `DeepLabV3Plus` does not work with many newer encoders (HGNet, RepViT, EfficientViT, PVT); it works with MobileNetV4, EfficientNetV2, ResNet and ConvNeXt. Plain ViTs (DINOv2/v3, EVA-02) are not hierarchical and do not fit a Unet; use `DPT`.

## 3. Choosing pretraining
| Situation | Prefer | Why |
|---|---|---|
| < ~1000 images, GPU available | DINOv3 ConvNeXt-T, **fully fine-tuned** | a study on industrial RGB data reports gains of up to +10 mIoU over the ImageNet ConvNeXt-T. The same study finds no difference on one dataset (Severstal) and no consistent advantage when the encoder is frozen |
| Medium data, permissive license needed | `in12k` / `in21k` / `in22k` tags | saw more classes, more general than 1k |
| Very small models | `dist`, `ssld`, long recipes (`e2400`, `e500`) | for small models the training recipe makes the difference |
| Grayscale / X-ray / thermal | still RGB pretraining, copied to 3 channels | almost always beats training from scratch; the DINOv3 advantage may shrink |
| Satellite | DINOv3 ConvNeXt first; `sat493m` weights if you need a ViT | |
| More than 3 channels | widen the first layer (`in_channels=N`, timm adapts the weights) | extend reading in `data.py` and mean/std in `models.py` |

If the domain is very different and unlabeled data is plentiful, self-supervised pretraining on your own data is a second-stage improvement, not the first experiment.

## 4. Licenses (production / commercial)
`python -c "import timm;print(timm.get_pretrained_cfg('NAME').license)"`

| Weights | License | Commercial |
|---|---|---|
| MobileNetV4, EfficientNetV2, HGNetV2, RepViT, ConvNeXt (v1), ResNet-D, PVTv2, DINOv2 | Apache-2.0 | yes |
| ConvNeXt/ViT `dinov3*` | dinov3-license | yes, with conditions (military/export limits, ship the license); tell the user |
| **ConvNeXtV2 (all)** | CC-BY-NC-4.0 | **no** |
| **`eupe_*`** | FAIR Noncommercial | **no** |
| FastViT, MobileOne | Apple's own licenses | read the text |
| MobileCLIP2 (`mclip2`) | apple-amlr | **no** (research) |
| Ultralytics YOLO (code + weights) | AGPL-3.0 | only with a paid license or by opening your source |
| AlbumentationsX | AGPL-3.0 | same; the old `albumentations` 2.0.8 is MIT but no longer developed |

This is not legal advice. The user must verify licenses for their product.

## 5. Choosing a decoder (smp)
| Decoder | Output | When | Watch out |
|---|---|---|---|
| `Unet` | 1/1 | thin structures, small objects, boundaries | slim it down: `[128,64,48,32,16]` |
| `UnetPlusPlus` | 1/1 | thin structures with a generous budget | ~2x the compute of Unet with the same encoder |
| `FPN` | 1/4 → x4 | medium/large objects, production | production default; `decoder_pyramid_channels=128, decoder_segmentation_channels=64` |
| `Segformer` (MLP decoder) | 1/4 → x4 | few parameters | soft boundaries; measured slower than FPN on CPU |
| `UPerNet` | 1/4 → x4 | large scenes with many classes | very heavy at the default 256 channels, use `decoder_channels=128` |
| `DeepLabV3Plus` | 1/4 → x4 | large objects, context | incompatible with several new encoders |
| `DPT` | 1/1 | DINOv2/v3 ViT backbones, batch processing | heavy for real time |

Segformer/UPerNet/DPT checkpoints pretrained on ADE20K including the decoder: `smp.from_pretrained("smp-hub/...")`. A good start for indoor/outdoor scenes with little data.

## 6. Measured speed (512x512, batch 1, binary)
**2-core cloud CPU, ONNX Runtime 1.29, fp32.** Use it for ranking, not absolute values. The ranking changes on GPU, where depthwise-heavy models are slow for their MACs and plain convolutions are fast. Run `benchmark.py` on your own hardware.

| Decoder | Encoder | Channels | M params | GMAC | p50 ms |
|---|---|---|---|---|---|
| FPN | mobilenetv4_conv_small | slim | 1.8 | 3.0 | **70** |
| FPN | mobilenetv4_conv_medium | slim | 7.8 | 6.5 | **121** |
| FPN | hgnetv2_b2 | slim | 6.8 | 8.4 | 153 |
| Unet | mobilenetv4_conv_small | slim | 2.9 | 7.9 | 156 |
| Unet | mobilenetv4_conv_medium | slim | 8.9 | 11.5 | 210 |
| FPN | mobilenetv4_conv_medium | default | 9.1 | 12.5 | 221 |
| FPN | repvit_m1_1 | slim | 8.3 | 9.2 | 242 |
| FPN | hgnetv2_b4 | slim | 14.4 | 16.9 | 267 |
| Unet | mobilenetv4_conv_medium | default | 11.1 | 16.3 | 272 |
| Unet | hgnetv2_b2 | slim | 9.3 | 15.0 | 272 |
| Segformer | mobilenetv4_conv_medium | default | 7.9 | 10.6 | 318 |
| Unet | repvit_m1_1 | slim | 9.1 | 13.4 | 325 |
| Unet | tf_efficientnetv2_s | slim | 20.7 | 21.0 | 396 |
| Unet | hgnetv2_b4 | slim | 17.8 | 24.7 | 406 |
| UnetPlusPlus | mobilenetv4_conv_medium | default | 11.8 | 31.3 | 480 |
| Unet | convnext_nano | slim | 16.5 | 19.6 | 522 |
| Unet | resnet50d | slim | 27.8 | 35.2 | 549 |
| Unet | convnext_tiny | slim | 29.6 | 30.5 | 778 |
| UPerNet | mobilenetv4_conv_medium | default | 17.0 | 57.2 | 835 |

Reading it: with the same encoder, going from Unet to FPN cut latency by 25-55%, and slimming the decoder channels cut it by 23-45%. Try both before you shrink the encoder.

## Sources
- DINOv3 vs ImageNet for industrial inspection: https://arxiv.org/abs/2605.23472
- smp release notes: https://github.com/qubvel-org/segmentation_models.pytorch/releases
- timm: https://github.com/huggingface/pytorch-image-models
- DINOv3 license: https://github.com/facebookresearch/dinov3
