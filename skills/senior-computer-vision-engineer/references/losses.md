# Loss guide
Rule: start simple, tie every extra term to evidence in the data, and measure after adding it. In `config.yaml`:
```yaml
loss: [{name: bce, weight: 1.0}, {name: dice, weight: 1.0}, {name: skeleton_recall, weight: 1.0}]
```

## Contents
Segmentation · Classification · Detection · Keypoints · Common pitfalls · Adding a loss

## Segmentation (`losses.py: SegLoss`)
| Name | When | Parameters | Pitfall |
|---|---|---|---|
| `ce` / `bce` | always, as the base term | `smoothing`, `class_weights`, `pos_weight`, `topk` (OHEM: hardest k% of pixels) | alone, it drifts to "everything is background" under heavy imbalance |
| `dice` | foreground ≥ ~2% | `log_loss` | overconfident probabilities; always pair it with CE/BCE |
| `focal` | foreground < 2% | `gamma=2`, `alpha` | harmful on balanced data: breaks calibration, training plateaus early. In comparison studies it is usually among the weakest choices **on its own** |
| `tversky` | FN and FP have different costs | `alpha`=FP, `beta`=FN, `gamma>1`=focal Tversky | expensive misses: 0.3/0.7. 0.1/0.9 inflates masks |
| `jaccard` / `lovasz` | the target metric is IoU | | use Lovasz for fine-tuning in the last ~20% of training, not from scratch |
| `skeleton_recall` | > 30% of the area is thin/elongated (vessels, cracks, roads, cables) | | it is recall only: without CE + Dice it inflates masks |
| `cc_dice` | many objects per image, area ratio > ~8x (lesions, defects) | `weight: 0.5` | raises small-object recall, may lower precision; watch both |
| `boundary` | boundary accuracy is critical | `weight: 0.01-0.1` | collapses alone; only an extra term next to a region loss |

**Why Skeleton Recall and not clDice:** clDice computes a differentiable skeleton on the GPU, which costs memory and time. Skeleton Recall extracts the skeleton once, from the label only, on the CPU, and its reported topology results are on par or better. clDice is still useful as an evaluation metric.

**An smp pitfall (measured on 0.6.0):** `smp.losses.FocalLoss(mode="multiclass")` applies a per-class **sigmoid** BCE. At gamma=0 it equals sigmoid BCE and differs from softmax CE. That does not match softmax inference, so the `focal` in this pipeline is a true softmax focal loss.

**Empty masks:** smp Dice returns 0 when a batch has no positives, so it learns nothing from negative images. CE/BCE teaches those. If more than 30% of masks are empty, use `aux_cls: true` + `oversample: true`.

**Noisy labels** (coarse outlines, annotator disagreement): `smoothing: 0.05-0.1`, and set the uncertain border band to 255 (ignore). Do not add a boundary loss; it would memorize the noise.

## Classification (`ClsLoss`)
| Situation | Loss | Why |
|---|---|---|
| Balanced, single label | `ce` + `smoothing: 0.1` | |
| 5-100x imbalance, every class matters equally | `ce` + `logit_adjust_tau: 1.0` | the log-prior is added in training only; avoids the instability of inverse-frequency weights |
| Imbalanced, same distribution in production, overall accuracy matters | plain `ce` | correcting the imbalance lowers overall accuracy |
| Extreme long tail (> 100x) | logit adjustment + two stages: features with normal sampling, last layer with balanced sampling | |
| Binary, positives < 20% | `bce` + `pos_weight = sqrt(neg/pos)` (at most 10) + threshold tuning | full weighting floods you with false alarms |
| Multi-label | `bce` baseline, then `asl` (gamma_neg=4, gamma_pos=0, clip=0.05) | |
| Multi-label with a long tail | `db` (Distribution-Balanced), `twoway`, `zlpr` | available in the timm 1.0.3x factory; drop them if they do not beat ASL |
| Ordinal classes (stage 0-4, grade A-D) | CORN/CORAL, or one regression output + cut points; metric: quadratic kappa | CE treats 0↔4 like 0↔1. Not in the pipeline, must be added |
| Very similar classes / classes will be added later | embeddings with ArcFace / SupCon + kNN | not in the pipeline, must be added |

Use Mixup/CutMix only with single labels and only if fine detail is not decisive. CutMix can cut out a small defect and make the label wrong.

## Detection
- **RF-DETR / D-FINE / DEIM:** the loss is part of the library (Hungarian matching + IoU-aware class loss + L1 + GIoU; D-FINE adds FGL/DDF for box distributions, DEIM adds MAL, which also uses low-quality matches). Leave the weights alone.
- **Compact route (`DetLoss`):** `heatmap_focal` (center heatmap, penalty-reduced focal) + `giou` (weight 5) + optional `nwd`. NWD: on boxes below 16 px, a 1-2 px shift zeroes IoU while the Wasserstein similarity stays smooth.
- Class imbalance: try `oversample: true` (images with rare classes) before loss weights.

## Keypoints (`KptLoss`)
| Name | Structure | When |
|---|---|---|
| `simcc` | 1D softmax per axis + KL with Gaussian soft labels (sigma = sqrt(bins/16)) | production, enough data |
| `dsnt` | heatmap + soft-argmax; coordinate L2 + Jensen-Shannon | little data, sub-pixel precision |
| RF-DETR Keypoint | regression + NLL (learned uncertainty) | many objects in one pass |

Do not put sigmoid + MSE on heatmaps: background pixels dominate and the peak fades. If you must regress heatmaps, use Adaptive Wing.
Invisible/unlabeled points are masked out of the loss (`vis`), not pulled to (0,0).

## Common pitfalls
- Dice/Tversky sums overflow in fp16. Compute losses outside autocast in float32 (the pipeline does).
- Do not feed sigmoid outputs to `BCEWithLogits`, and do not add `activation=` to the model. Losses expect logits.
- Compare the size of the loss terms in the first epoch (the log lists each one). If one is 10x the other, fix the weights.
- When you change the loss, change nothing else: same fold, same seed.

## Adding a loss
Write an `nn.Module` with `forward(logits, target, batch)` in `losses.py` and add it to the `SEG` dict. If it needs a map derived from the label, build it on the CPU in `data.py: seg_extras` and register it in `EXTRAS`. Then check: is a random prediction worse than a perfect one? Is it finite on empty masks? Are gradients finite? Does `--smoke` pass?

## Sources
Skeleton Recall https://arxiv.org/abs/2404.03010 · CC-DiceCE https://arxiv.org/abs/2511.17146 · Segmentation loss survey https://arxiv.org/abs/2312.05391 · nnU-Net loss comparisons https://github.com/JunMa11/SegLossOdyssey · DEIM/MAL https://arxiv.org/abs/2412.04234 · Boundary (Kervadec 2019), Logit adjustment (Menon 2021), ASL (Ridnik 2021), NWD (Wang 2021), SimCC (Li 2022), DSNT (Nibali 2018)
