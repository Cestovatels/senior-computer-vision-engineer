![Senior Computer Vision Engineer: a Claude skill that reads your dataset, then chooses the model and writes the pipeline](docs/banner.png)

# Senior Computer Vision Engineer

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**A Claude skill that looks at your dataset, decides the model and loss with evidence, and hands you tested training-to-production code.**

Give it images and labels. It measures the data, picks the encoder, decoder, pretraining, loss, sigmoid/softmax, resolution and split, tells you *why* with numbers from your own data, and then builds the pipeline with [segmentation_models.pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) and [timm](https://github.com/huggingface/pytorch-image-models).

Segmentation · Detection · Instance segmentation · Classification · Keypoints

![Predictions of the exported ONNX models on the synthetic demo data](docs/demo.jpg)

<sub>Exported ONNX models on validation images of the synthetic self-test data, picked from the middle of the score range. Trained from random weights on a 2-core CPU: this shows that the pipeline works, not how it scores on real data.</sub>

## How it works

```mermaid
flowchart LR
    A[Your dataset] --> B[analyze_dataset.py<br/>stats, leakage, bad labels]
    B --> C[Claude looks at<br/>the label overlay]
    C --> D[recommend.py<br/>decision table + config]
    D --> E[benchmark.py<br/>latency and VRAM<br/>on your hardware]
    E --> F[train.py<br/>smoke test first]
    F --> G[export.py<br/>ONNX, fp16, INT8<br/>+ metric check]
    G --> H[predict.py<br/>no torch needed]
```

The decision table is the heart of it. This is an excerpt from a real run on the thin-line demo data (`--target gpu --latency-ms 4 --cost fn`):

| Component | Choice | Evidence in the data | Why |
|---|---|---|---|
| Activation | sigmoid, 1 channel | a single foreground class | with one logit the threshold can follow the cost of errors |
| Encoder | `mobilenetv4_conv_medium` | target=gpu, budget=tight | first features at 1/2 resolution, so thin edges reach the decoder with real detail |
| Decoder | Unet | median object width is 6 px at the input | a skip at every scale and a full-resolution output keep thin edges |
| Loss | bce + dice + skeleton_recall | foreground 2.2%, 100% of it thin | Dice barely punishes a broken line; skeleton recall protects continuity |
| Split | StratifiedGroupKFold(5) | 15 patients / 60 images | frames of one patient in both train and val inflate the score |
| Threshold | maximizes F2 on val | misses are expensive | 0.5 is rarely right on imbalanced data |

It also lists what it rejected and what you still have to verify.

## Install

**Claude Code**

```
/plugin marketplace add Cestovatels/senior-computer-vision-engineer
/plugin install senior-computer-vision-engineer@senior-computer-vision-engineer
```

Or copy the skill by hand:

```bash
git clone https://github.com/Cestovatels/senior-computer-vision-engineer
cp -r senior-computer-vision-engineer/skills/senior-computer-vision-engineer ~/.claude/skills/
```

**Claude on web or desktop**: download the `.skill` file from [Releases](https://github.com/Cestovatels/senior-computer-vision-engineer/releases) and upload it on the plugins page (claude.ai/plugins → Add → Upload plugin).

## Use

Describe the problem and the constraints. The skill triggers by itself.

> I want crack segmentation from this data. It has to run under 15 ms on an RTX 3060, a miss is worse than a false alarm, and the first part of the file name is the camera ID.

> My YOLO-format dataset has tiny objects and the app is closed source. Which detector should I train?

> My Unet is too slow for production and takes too much VRAM. Make it faster without losing Dice.

### Without Claude

The scripts are ordinary Python and work on their own:

```bash
cd skills/senior-computer-vision-engineer
pip install -r assets/pipeline/requirements.txt
python scripts/analyze_dataset.py /path/to/data --out runs/analysis --group-regex '(patient\d+)'
python scripts/recommend.py runs/analysis --target edge --latency-ms 20 --cost fn --out config.yaml
python assets/pipeline/train.py --config config.yaml --smoke
python assets/pipeline/train.py --config config.yaml
python assets/pipeline/export.py --run runs/exp1 --eval --int8
```

Recognized datasets: COCO, YOLO (boxes, polygons, pose), mask folders (index, binary, color, one folder per class), Pascal VOC, CSV labels, class folders.

## Things it knows that are easy to miss

Each of these was checked by running code; the first five are locked in by the tests in [`tests/`](tests).

- `smp.losses.FocalLoss(mode="multiclass")` applies a per-class **sigmoid**, which does not match softmax inference. The pipeline ships a true softmax focal loss.
- ConvNeXt, HGNetV2, RepViT and ViT encoders have **no 1/2-resolution features**. smp's Unet gets an empty skip there, which hurts thin structures.
- All ConvNeXtV2 weights are **CC-BY-NC**: not for commercial products.
- `cv2.fillPoly` also paints the outline, so polygons rasterized with it grow by about a pixel. Small objects notice.
- Near-duplicate images across train and val are found and the leaking split is ignored.
- Free rotation inflates axis-aligned boxes. In one synthetic run, turning it off moved AP75 from 0.09 to 0.38.

## What you get

| Path | Content |
|---|---|
| [`SKILL.md`](skills/senior-computer-vision-engineer/SKILL.md) | the workflow Claude follows |
| [`references/`](skills/senior-computer-vision-engineer/references) | 8 guides: segmentation, detection, classification, keypoints, encoders and licenses, losses, training, deployment |
| [`scripts/`](skills/senior-computer-vision-engineer/scripts) | dataset analyzer, decision engine, end-to-end self-test |
| [`assets/pipeline/`](skills/senior-computer-vision-engineer/assets/pipeline) | training, benchmark, export and inference code that gets copied into your project |

Pipeline features: grouped and stratified splits, AMP, EMA, separate encoder/decoder learning rates, resume, threshold and temperature calibration, tiling for large images, normalization and post-processing inside the ONNX graph, fp16/INT8 with a metric check, COCO-pretrained RF-DETR for detection.

## What is tested, and what is not

| Tested | Not tested yet |
|---|---|
| 7 end-to-end cases on synthetic data: analysis → decision → training → ONNX → inference | accuracy on real datasets with pretrained weights |
| losses, model combinations, dataset formats, split hygiene, decision rules (`pytest`) | GPU latency and VRAM, fp16 on GPU |
| RF-DETR training and ONNX export with random weights (detection, instance segmentation, keypoints) | TensorRT |

Versions: Python 3.13, torch 2.16, smp 0.6.0, timm 1.0.32, rfdetr 1.14.1. The speed tiers in the decision engine are starting points; `benchmark.py` on your hardware has the last word.

Results from real datasets and GPUs are the most useful contribution you can make. Please open an issue with your `report.json`, `decision.md` and `results.json`.

## Develop

```bash
pip install -r skills/senior-computer-vision-engineer/assets/pipeline/requirements.txt pytest ruff
ruff check . && ruff format --check .
pytest -q
python skills/senior-computer-vision-engineer/scripts/selftest.py --quiet   # ~6 min on 2 CPU cores
```

## License

[MIT](LICENSE) © Berk Gezgin. Pretrained weights and libraries have their own licenses. The skill checks and reports them, but this is not legal advice.
