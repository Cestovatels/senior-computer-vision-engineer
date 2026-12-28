# Keypoint / pose decision guide

## Which architecture
| Situation | Choice | Why |
|---|---|---|
| One object per image, or a fixed crop (face, hand, gauge, part) | timm + **SimCC** or smp FPN + **DSNT** (`train.py`) | lightest; 2.5-10M parameters |
| A few objects per image (≤ ~5) | detector + cropped SimCC (`--route compact`, `data.crop: true`) | highest precision; cost grows with every object |
| Many objects per image | **RF-DETR Keypoint Preview** (`train_rfdetr.py`) | single pass, constant time, Apache-2.0 |
| COCO/human skeleton, a ready model is enough | RTMPose (Apache-2.0, fast on CPU too) | no training needed |

RF-DETR Keypoint: 71.8 COCO AP, 9.7 ms on a T4, 40.7M parameters, labeled "preview". In an independent qualitative test it was cleaner than YOLO26-pose on a custom skeleton (210 frames) but missed upside-down and acrobatic human poses. YOLO26-pose is AGPL-3.0.

## SimCC or DSNT
| | SimCC | DSNT heatmap |
|---|---|---|
| Decoder | none | FPN |
| Data | comfortable above ~1000 instances | generalizes better on little data |
| Precision | 0.5 px bins | sub-pixel (continuous) |
| Ambiguity with two peaks | argmax picks one | drifts to the mean (may land on an empty spot between two candidates) |

In this pipeline's synthetic test, from scratch with 48 training samples, DSNT reached PCK@0.05 = 1.00 after 11 epochs and SimCC peaked at 0.81 in 120 epochs. The encoders differed (HGNetV2-B4 / MobileNetV4-S) and the data was very easy. It supports DSNT on little data; it is not a general ranking.

## Activation
Softmax runs **over positions**, not over keypoints: each keypoint picks one place in its own map or axis. Use sigmoid heatmaps only when one channel can hold several peaks (bottom-up methods).

## Data details
- **flip_pairs**: horizontal flips swap the left↔right channels. Otherwise the model confuses left and right and the score hits a ceiling. The analyzer finds pairs by name (left/right); if it cannot, fill them in by hand or set `hflip: false`.
- **Visibility** v: 0 unlabeled (left out of the loss), 1 occluded (used), 2 visible.
- `crop_pad: 1.25` adds context around the crop. In production the box comes from a detector and is slightly off; `translate`/`scale` augmentation mimics that, so keep it on.
- Measure annotator agreement: let two people label the same 30 images. The model cannot be better than their difference.

## Metrics
`pck@0.05`: share of points whose error is below 5% of the object scale (√box area). `nme/<point>` shows which point is hard. For human pose use COCO OKS-AP (reported on the RF-DETR route). In measurement applications (angle, length), report the error in that unit.

## Production
`Predictor(img, boxes=...)` runs crops one by one; batch them when there are many boxes (the ONNX batch axis is dynamic). For video, a One-Euro filter removes jitter and is cheaper than a bigger model.

## Sources
RF-DETR Keypoint https://blog.roboflow.com/real-time-keypoint-detection-with-rf-detr/ · independent test https://learnopencv.com/rf-detr-keypoint-vs-yolo26-pose/
