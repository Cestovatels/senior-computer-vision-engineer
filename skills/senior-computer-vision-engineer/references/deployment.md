# Production: export, speed, memory, serving, monitoring

## Design (already in the pipeline)
- Normalization, activation and argmax/top-k are **inside the ONNX graph**; the input is uint8 RGB. Nobody can forget mean/std or the sigmoid, and less data moves between CPU and GPU.
- Training and production scale images with the same `io_utils.warp_image`. OpenCV reads BGR: if you use `cv2.imread`, convert to RGB or use `io_utils.read_image`.
- Threshold, temperature, class names and size live in `meta.json`, not in code.

## Order of speedups (gain vs risk)
1. Decoder channels and type (Unet → FPN), 2. input resolution (if object size allows; compute falls quadratically), 3. fp16 (GPU) / INT8 (CPU, edge), 4. TensorRT / OpenVINO, 5. a smaller encoder + distillation, 6. pruning (last: a lot of work for an uncertain gain).

| Target | Runtime | Command / note |
|---|---|---|
| NVIDIA server | TensorRT fp16 | `trtexec --onnx=model.onnx --saveEngine=model.engine --fp16`, or ONNX Runtime's `TensorrtExecutionProvider`. **Not tested here**; engines are specific to GPU architecture and version |
| NVIDIA, quick setup | `onnxruntime-gpu` + `model_fp16.onnx` | |
| Jetson | TensorRT fp16, then INT8 | an opset that fits your JetPack version; try `--opset 17` |
| x86 CPU | ONNX Runtime INT8 or OpenVINO | `--int8` |
| Mobile/NPU | LiteRT / CoreML | pick a plain-convolution encoder (MobileNetV4, RepViT) |

## INT8
Static, per channel, calibrated on val images. In our tests (synthetic data, 2-core CPU) latency fell by 25-52% and size by 66-73%; the metric drop ranged from 0 to 0.025 (largest for detection). Measure it on **your** data with `export.py --int8 --eval`. If the drop is too large: more calibration images (`--calib 300`), keep the last layers in float (`nodes_to_exclude`), then QAT. Models built on LayerNorm/GELU (ConvNeXt, ViT) lose more in INT8; if INT8 is the target, choose MobileNetV4/ResNet/HGNet.
fp16 does not speed up a CPU (it was slower in our tests).

## VRAM
- Inference memory ≈ weights (fp16: parameters x 2 bytes) + the largest intermediate tensors + the runtime/CUDA context (a few hundred MB that remain however small the model is). High-resolution decoder layers make up most of the intermediate tensors.
- `torch.inference_mode()`, batch=1, one model per process. If several models share a GPU, host them in one process.
- ONNX Runtime CUDA: `{"arena_extend_strategy": "kSameAsRequested", "gpu_mem_limit": ...}`.
- Not enough VRAM for training: batch ↓ + `accum` ↑, AMP, resolution/tiles, `model.encoder_module().model.set_grad_checkpointing()` (for classification `model.net.set_grad_checkpointing()`; works for most timm encoders).

## Measure latency properly
Discard warm-up runs, report p50 **and p95**, and `synchronize` on GPU. End-to-end time = read/decode + resize + model + post-processing. In production the bottleneck is often JPEG decoding or frame copies. `predict.py` measures end to end, `benchmark.py` only the model.

## Service skeleton
```python
from fastapi import FastAPI, UploadFile
import cv2, numpy as np
from predict import Predictor

app, p = FastAPI(), Predictor("runs/exp1", "model_fp16.onnx")  # once per process


@app.post("/predict")
def predict(file: UploadFile):  # def, not async: inference must not block the event loop
    img = cv2.imdecode(np.frombuffer(file.file.read(), np.uint8), cv2.IMREAD_COLOR)
    r = p(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    r.pop("mask", None)  # return the mask separately as RLE/PNG
    return r
```
Production dependencies: `onnxruntime(-gpu) numpy opencv-python-headless pillow`; no torch.
Video streams: keep at most 1-2 frames in the queue (drop old ones), run the model every N frames and track in between.

## Release checklist
- [ ] ONNX metric = PyTorch metric (`export.py --eval`)
- [ ] p95 within budget on the target hardware, warmed up and thermally steady
- [ ] No crash on corrupt/empty/single-color/very large images
- [ ] Threshold chosen for the production cost of errors, stored in `meta.json`
- [ ] Model + config + data manifest + versions archived together
- [ ] Shadow mode: decisions of the new model are logged but not applied, and compared with the old one
- [ ] Rollback plan

## Monitoring
Signals that need no labels: mean brightness/blur, predicted class ratios, mean confidence, share of empty outputs; alert when they drift from training. Store low-confidence and unusual samples, label them and add them to the next training round. This is the highest-yield improvement for a live system.
