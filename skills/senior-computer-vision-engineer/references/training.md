# Training recipe and debugging

## Splits
- With groups, use `StratifiedGroupKFold`: patient, scene, camera, video, production batch, recording day. **The group is whatever will be new in production** (a new patient, a new device, a new factory?).
- For processes that change over time (manufacturing, surveillance), use the most recent period as the test set.
- < 500 images: run all 5 folds and report mean ± std:
  `for f in 0 1 2 3 4; do python train.py --config config.yaml --set data.fold=$f out_dir=runs/f$f; done`
- ≥ 500: a `test_fold` is held out and measured once, at the very end. Thresholds and temperature come from val.

## Optimization defaults
| | CNN encoders (MobileNetV4, EffNetV2, HGNet, ResNet) | ConvNeXt / ViT / DINOv3 |
|---|---|---|
| LR (decoder/head) | 1e-3 | 4e-4 |
| `encoder_lr_mult` | 0.3 | 0.2 (0.1 for ViT) |
| Weight decay | 0.05 | 0.05 |

AdamW + 1-3 warmup epochs + cosine. EMA on. Gradient clipping at 1.0. AMP: bf16 where supported, otherwise fp16 + GradScaler. If batches are small use `accum`; below 8 set `freeze_bn: true` to keep the pretrained BN statistics.
Muon, Lion and others exist in timm. Do not replace AdamW for fine-tuning until they beat it **on this data**.

**Freezing the encoder:** only with < ~200 images and only for the first 2-5 epochs (`freeze_epochs`). Freezing it for good usually costs accuracy, DINOv3 included.

## Augmentation
The question is always the same: "can this happen in production, and does it keep the label valid?" Parameters live in `data.aug`. Geometry is applied as one affine transform (one interpolation). Albumentations is not used: the MIT version is no longer developed and its successor is AGPL. Add what you need in `photometric`.

## Symptom → cause → fix
| Symptom | Likely cause | Do |
|---|---|---|
| Loss does not drop in the smoke test | shifted labels, wrong class index, LR | check `overview.jpg`; LR x3 / ÷3 |
| Loss is NaN | fp16 overflow, broken label | try `amp: off`; if that helps, use bf16 |
| Train good, val bad | overfitting | more data/augmentation, smaller encoder, `drop_path`, fewer epochs |
| Val good, production bad | leakage, preprocessing mismatch, distribution shift | check the group definition; is `Predictor` used (BGR/RGB!)?; compare production frames with training data |
| Train bad too | resolution too low, inconsistent labels, model too small | try in this order |
| High Dice, small objects missing | the global metric hides it | `cc_dice`, resolution, object recall |
| High recall, low precision | Tversky/pos_weight too strong, too few negatives | lower beta/pos_weight, add empty images |
| Score jumps between epochs | small val set, high LR | trust the EMA, average folds, LR ÷2 |
| Everything is background | imbalance | focal + region loss, `oversample`, `tile_fg_prob` |
| Probabilities are always 0.99 | Dice dominates | raise the CE/BCE weight, smoothing, calibration |

## Experiment discipline
Baseline first (the default config). Then **one change at a time**. Typical order of impact: label quality > resolution > amount of data > pretraining > augmentation > loss > architecture. A difference smaller than the fold std is no difference.
