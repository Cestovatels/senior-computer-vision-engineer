# Segmentation decision guide

## Name the problem first
- **Semantic**: "which class is this pixel?" → this file.
- **Instance**: "how many, and which is which?" If touching/overlapping objects must be counted → `--task instance` (RF-DETR-Seg, `detection.md`). If objects never touch, semantic + connected components is faster and lighter.
- If only an **area or ratio** is needed, classification or a coarse (1/4) mask may be enough, and it is the cheap option in production.

## Order of decisions
1. **Resolution**. `rel_width_p10` is the width of the thinnest 10% of objects / long side. Structures below 3 px at the input cannot be learned. Required input = 3 / rel_width_p10. If that exceeds the budget, tile.
2. **Decoder**. Thin structures (`thin_area_fraction` > 0.3) or a median width < 12 px at the input → Unet. Otherwise FPN.
3. **Encoder**. With Unet, one whose first stride is 2 (`encoders.md`).
4. **Activation**. One class → sigmoid. `overlap_ratio` ≥ 0.2% → multi-channel sigmoid. Otherwise softmax C+1.
5. **Loss**. `losses.md`.

## Tiling or downscaling?
| | Downscale (letterbox) | Tile |
|---|---|---|
| When | the p10 object stays ≥ 3 px after downscaling | it does not, and the image is > ~1.3x the budget size |
| Production cost | 1 pass | number of tiles x 1 pass |
| Risk | losing small objects | losing context (if a tile alone cannot be interpreted) |

Middle ground: a coarse model finds candidate regions on the full image, and a fine model runs only on those tiles. A large win when objects are sparse.
`predict.py` blends tiles with 25% overlap and Gaussian weights. In training, `tile_fg_prob` is the share of positive tiles; with many false positives go from 0.6 to 0.4.

## Many empty images (> 30%)
`aux_cls: true` adds an "is this class present?" head on the encoder. In production, zero the mask when `present < 0.3` (choose that threshold on val). `dice_per_image` shows false positives on empty images; global `dice` does not. A large gap between the two means the problem is in the empty images.

## Metrics
| Metric | What it shows |
|---|---|
| `dice`, `iou` | all pixels together; large objects dominate |
| `dice` minus `dice@0.5` | > 0.03 means the threshold matters or the model is not calibrated |
| `dice_per_image` | every image counts equally; errors on empty images |
| object recall / precision | the real criterion for small lesions and defects; add it with connected-component matching if needed |
| HD95 / NSD | for boundary measurement; add if needed |

If the clinical or quality decision is made per object ("defect yes/no"), select checkpoints with an object-level metric too.

## Post-processing in production
`Predictor(min_area=...)`: slightly below the p1 object area in the ground truth. Fill holes or keep the largest component only with an anatomical or physical reason.

## Ladder to a better score (in order, measure each step)
1. Clean labels (`worst.csv`) → 2. resolution x1.5 → 3. 1-2 more folds to see the real variance → 4. a DINOv3/in12k-pretrained encoder → 5. an extra loss that the data calls for → 6. pseudo-labels on unlabeled data (from a large teacher) → 7. distillation: large teacher, production-size student. Use ensembles and TTA for the teacher, not in production.

## Ready-made alternatives
- Very few labels: create masks with SAM 2/3 and let a human correct them to speed up annotation. The production model is still a small Unet/FPN.
- 3D volumes (CT/MR): do not propose a custom architecture before beating an nnU-Net v2 baseline. This pipeline is 2D. Slices must be tied to patients with `--group-regex`.
