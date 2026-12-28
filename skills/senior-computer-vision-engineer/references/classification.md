# Classification decision guide

## Ask first
- Does the decision depend on the **whole image** or on a small region? With a small region (micro crack, small stain) a classifier memorizes the background. Suggest detection/segmentation, or high resolution + cropping.
- Will **unknown classes** appear in production? Softmax assigns a class to everything. You need a confidence threshold + "unknown", or an embedding distance.
- Will classes be added often? Embeddings (ArcFace/SupCon) + kNN grow without retraining.

## Baseline (a 15-minute sanity check)
Frozen DINOv2/DINOv3 features + logistic regression. If a fine-tuned model does not clearly beat it, the problem is the data or labels, not the model.
```python
m = timm.create_model("vit_small_patch14_reg4_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224).eval()  # Apache-2.0
```

## Choice
| Target | Encoder | Input |
|---|---|---|
| CPU/mobile | `mobilenetv4_conv_small` | 224 |
| real-time GPU, tight budget | `hgnetv2_b2`, `mobilenetv4_conv_medium` | 224-256 |
| real-time GPU, accuracy | `convnext_tiny.dinov3_lvd1689m` / `.in12k_ft_in1k` | 256-384 |

- For fine-detail problems, 1.5x resolution usually helps more than a bigger encoder. It costs ~2.25x the compute.
- Letterbox if the aspect ratio carries information; otherwise stretching uses more pixels.

## Activation and loss
| | Output | Loss |
|---|---|---|
| Binary | 1 logit, sigmoid | BCE; `pos_weight=sqrt(neg/pos)` if positives < 20% |
| Multi-class, single label | softmax | CE + smoothing; logit adjustment if imbalanced |
| Multi-label | sigmoid | BCE baseline first, then ASL |
| Ordinal | see `losses.md` | CORN/CORAL (must be added) |

"Softmax-2 or sigmoid for a binary problem?" They are mathematically equivalent. Sigmoid is preferred because one threshold can follow the cost of errors.

## Metrics
- `acc` misleads under imbalance: use `macro_f1`, `balanced_acc`, and for binary/multi-label `map` (PR curve). AUROC is optimistic under heavy imbalance.
- `ece` is a must if a business rule uses the probability ("auto-approve above 90%"). The pipeline applies temperature scaling on val (`temperature`, `ece_calibrated`) and `predict.py` uses it.
- Safety/medicine: report "what is the precision at recall ≥ 98%?" directly.

## Frequent mistakes
1. Images of the same patient/product in two splits → `--group-regex`.
2. Memorizing the source: positives come from device A and negatives from device B. Cross-tabulate class and device, and check with Grad-CAM where the model looks.
3. Label errors: samples in `worst.csv` that the model gets "wrong" with high confidence are often label errors.
4. Scoring a class with fewer than 20 samples: the confidence interval exceeds ±0.2.
