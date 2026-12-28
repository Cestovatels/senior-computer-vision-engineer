# Detection and instance segmentation
Reference numbers: from the RF-DETR repository and papers, December 2026. COCO val, T4 + TensorRT FP16, batch 1. The ranking may differ on your data.

## Two routes
| | A) RF-DETR (`train_rfdetr.py`) | B) Compact timm + smp (`train.py`) |
|---|---|---|
| Pretraining | the whole model on COCO | only the encoder, on ImageNet/DINOv3 |
| When | GPU available, general scenes, little to medium data: **default** | CPU, < ~10M parameters, one fixed scene type, very small/dense objects |
| Output scale | 1/16 | 1/4 |
| NMS | none | none (peak picking) |
| Weak spot | 30M+ parameters, very small objects | low mAP on diverse scenes |

If the budget allows, train both and compare on the same val set. Offer B as "smaller", not as "better".

## Model table (route A and alternatives)
| Model | COCO AP | T4 ms | M params | License |
|---|---|---|---|---|
| RF-DETR N / S / M / L | 48.4 / 53.0 / 54.7 / 56.5 | 2.3 / 3.5 / 4.4 / 6.8 | 30.5 / 32.1 / 33.7 / 33.9 | Apache-2.0 |
| RF-DETR-Seg N / S / M / L | 40.3 / 43.1 / 45.3 / 47.1 (mask) | 3.4 / 4.4 / 5.9 / 8.8 | 33.6 - 36.2 | Apache-2.0 |
| D-FINE N / S / M / L | 42.7 / 50.6 / 55.0 / 57.2 | 2.1 / 3.5 / 5.4 / 7.5 | **3.8 / 10.2** / 19.2 / 31.0 | Apache-2.0 |
| DEIMv2-S | 50.9 | | 9.7 | code Apache-2.0; DINOv3 terms apply to DINOv3-derived backbones |
| YOLO26 N / S / M | 40.3 / 47.7 / 52.5 | 1.7 / 2.6 / 4.4 | 2.6 / 9.4 / 20.1 | **AGPL-3.0** |

- **When VRAM is tight**, D-FINE-N/S are the best permissively licensed option: AP close to RF-DETR with 3-8x fewer parameters. RF-DETR stands out when transferring to custom (non-COCO) datasets.
- RF-DETR XL/2XL and Atto/Femto/Pico use the PML-1.0 license; the script leaves them out on purpose.
- Default RF-DETR resolution: N 384, S 512, M 576, L 704. `--resolution` must be a multiple of 32 (24 for Seg and Keypoint). N-L use a single 1/16 scale (verified in the package config): for objects below 16 px at the input, compare with D-FINE (starts at 1/8) or route B.

### Training D-FINE (transformers)
Forward and backward passes were tested with random weights; downloading the pretrained weights was not.
```python
from transformers import AutoModelForObjectDetection

name = "ustc-community/dfine-small-coco"  # verify the name on the Hub
m = AutoModelForObjectDetection.from_pretrained(name, num_labels=K, ignore_mismatched_sizes=True)
out = m(pixel_values=x, labels=[{"class_labels": c, "boxes": cxcywh_0_1}, ...])  # out.loss is ready (VFL + L1 + GIoU + FGL)
```
AdamW lr 1e-4 (backbone 1e-5), EMA, 640 px, and turn strong augmentation off for the last epochs.

## Decision signals (report.json → detection)
| Signal | Meaning | Do |
|---|---|---|
| `tiny_at_640` > 20% | objects below 16 px | raise the resolution, tile, route B + `nwd` |
| `crowded_ratio` > 10% | overlapping objects | an NMS-free model is a must; check for images that exceed RF-DETR's 300 queries |
| `aspect_p95` > 5 | very elongated objects | axis-aligned boxes fit badly; suggest oriented boxes (OBB) or segmentation |
| max `boxes_per_image` > 300 | query limit | tile, or route B (raise `topk`) |
| class ratio > 20x | rare classes | `oversample`, copy-paste (if you have instance masks) |
| empty images | valuable negatives | keep them; a share of 10-20% lowers false alarms |

## Augmentation
Free rotation, even ±10°, inflates axis-aligned boxes. In this pipeline's synthetic test (a single run), turning it off raised mAP from 0.37 to 0.48 and AP75 from 0.09 to 0.38. If orientation does not matter, use `rot90`. On route A, mosaic and similar are the library's job.

## Metric and threshold
Select models by mAP@[.5:.95]. Choose the production threshold **per class** on val, by F1 or by the precision you need (`meta.json`: thresholds). In counting applications the real metric is the counting error (`worst.csv` is sorted by it). For video, detection + tracking (ByteTrack) removes single-frame errors: lower the threshold and rely on track continuity.

## Sources
RF-DETR https://github.com/roboflow/rf-detr · paper https://arxiv.org/abs/2511.09554 · DEIMv2 https://arxiv.org/abs/2509.20787 · comparison https://roboflow.com/blog/best-real-time-object-detection-models (by the makers of RF-DETR, so not neutral)
