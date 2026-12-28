"""Torch-free inference for the detection ONNX produced by train_rfdetr.py (onnxruntime + numpy + opencv).
        p = RFDETRPredictor("runs/exp1/rfdetr/rfdetr-small.onnx", ["red", "green"], thr=0.4)
    p(rgb_uint8)  -> {"boxes": [[x1,y1,x2,y2]], "scores": [...], "labels": [...]}
For the mask and keypoint variants use rfdetr's own predict().
"""

import cv2
import numpy as np
import onnxruntime as ort


class RFDETRPredictor:
    MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)

    def __init__(self, path, classes, thr=0.4, device="auto", topk=300):
        want = ["CPUExecutionProvider"] if device == "cpu" else ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.s = ort.InferenceSession(str(path), providers=[p for p in want if p in ort.get_available_providers()])
        i = self.s.get_inputs()[0]
        self.name, (self.H, self.W), self.classes, self.thr, self.topk = i.name, i.shape[2:], classes, thr, topk
        self(np.zeros((self.H, self.W, 3), np.uint8))

    def __call__(self, img):
        h, w = img.shape[:2]
        x = cv2.resize(img.astype(np.float32) / 255, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        x = ((x - self.MEAN) / self.STD).transpose(2, 0, 1)[None].astype(np.float32)
        d, l = self.s.run(["dets", "labels"], {self.name: x})
        p = 1 / (1 + np.exp(-l[0][:, : len(self.classes)]))  # per-class sigmoid, NOT softmax
        k = np.argsort(-p, axis=None)[: self.topk]
        k = k[p.ravel()[k] >= self.thr]
        q, c = np.unravel_index(k, p.shape)
        b = d[0][q]
        xy, wh = b[:, :2], b[:, 2:]
        box = np.concatenate([xy - wh / 2, xy + wh / 2], 1) * [w, h, w, h]
        return {
            "boxes": box.astype(float).clip(0, [w, h, w, h]).round(1).tolist(),
            "scores": p.ravel()[k].astype(float).round(4).tolist(),
            "labels": [self.classes[i] for i in c],
        }
