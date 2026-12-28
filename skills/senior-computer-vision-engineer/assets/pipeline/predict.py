"""Production inference: needs only onnxruntime + numpy + opencv (+ pillow), no torch.

Inside a service:
    from predict import Predictor
        p = Predictor("runs/exp1")            # create ONCE per process
        result = p(rgb_uint8_image)           # results in original image coordinates
Command line:
        python predict.py --run runs/exp1 --input folder_or_image --out predictions
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import io_utils as io
import numpy as np
import onnxruntime as ort

COL = [(230, 57, 70), (29, 132, 181), (255, 183, 3), (6, 167, 125), (131, 56, 236), (251, 86, 7), (58, 134, 255), (120, 120, 120)]


class Predictor:
    def __init__(self, run, model="model.onnx", device="auto", threads=0, min_area=0):
        run = Path(run)
        self.meta = m = json.load(open(run / "meta.json", encoding="utf-8"))
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        want = ["CPUExecutionProvider"] if device == "cpu" else ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.s = ort.InferenceSession(str(run / model), o, providers=[p for p in want if p in ort.get_available_providers()])
        self.H, self.W = m["size"]
        self.thr = np.array(m.get("thresholds") or [0.5] * len(m["classes"]), np.float32)
        self.min_area = min_area
        self._run(np.zeros((1, 3, self.H, self.W), np.uint8))  # warm up so the first request is not slow

    def _run(self, x):
        return dict(zip(self.meta["outputs"], self.s.run(None, {"image": x})))

    def _prep(self, img, M):
        return io.warp_image(img, M, self.W, self.H).transpose(2, 0, 1)[None]

    def __call__(self, img, boxes=None):
        return getattr(self, "_" + self.meta["task"])(img, boxes)

    # ---- tasks
    def _segmentation(self, img, _):
        h, w = img.shape[:2]
        if self.meta["resize"] == "tile":
            return self._post_seg(self._tiled(img), None)
        M = io.fit_matrix(w, h, self.W, self.H, self.meta["resize"])
        o, inv = self._run(self._prep(img, M)), np.linalg.inv(M)
        if "classmap" in o:
            return self._post_seg(None, io.warp_mask(o["classmap"][0], inv, w, h), o.get("present"))
        p = o["probs"][0].transpose(1, 2, 0)
        Mi = (io.T(-0.5, -0.5) @ inv @ io.T(0.5, 0.5))[:2]
        p = np.stack(
            [cv2.warpAffine(p[..., c], Mi, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for c in range(p.shape[2])], -1
        )
        return self._post_seg(p, None, o.get("present"))

    def _tiled(self, img):
        """Overlapping tiles are blended with Gaussian weights (no visible seams)."""
        h, w = img.shape[:2]
        g = np.outer(cv2.getGaussianKernel(self.H, self.H / 5), cv2.getGaussianKernel(self.W, self.W / 5)).astype(np.float32)
        g = np.maximum(g / g.max(), 1e-3)[..., None]
        acc = wsum = None
        for y, x in io.tile_grid(h, w, self.H, self.W):
            p = self._run(self._prep(img, io.T(-x, -y)))["probs"][0].transpose(1, 2, 0)
            if acc is None:
                acc, wsum = np.zeros((h, w, p.shape[2]), np.float32), np.zeros((h, w, 1), np.float32)
            hh, ww = min(self.H, h - y), min(self.W, w - x)
            acc[y : y + hh, x : x + ww] += (p * g)[:hh, :ww]
            wsum[y : y + hh, x : x + ww] += g[:hh, :ww]
        return acc / wsum

    def _post_seg(self, p, cm, present=None):
        n = len(self.meta["classes"])
        if cm is None and self.meta["mode"] == "multiclass":
            cm = p.argmax(-1).astype(np.uint8)
        m = np.stack([cm == c + 1 for c in range(n)], -1) if cm is not None else p > self.thr
        m = m.astype(np.uint8)
        if self.min_area:
            for c in range(n):
                k, lab, st, _ = cv2.connectedComponentsWithStats(m[..., c].copy())
                for i in range(1, k):
                    if st[i, cv2.CC_STAT_AREA] < self.min_area:
                        m[..., c][lab == i] = 0
        r = {"mask": m, "area": {c: int(m[..., i].sum()) for i, c in enumerate(self.meta["classes"])}}
        if present is not None:
            r["present"] = {c: float(present[0][i]) for i, c in enumerate(self.meta["classes"])}
        return r

    def _classification(self, img, _):
        h, w = img.shape[:2]
        p = self._run(self._prep(img, io.fit_matrix(w, h, self.W, self.H, self.meta["resize"])))["probs"][0]
        T = self.meta.get("temperature")
        if self.meta["mode"] == "multiclass":
            if T:
                z = np.log(p + 1e-12) / T
                p = np.exp(z - z.max())
                p /= p.sum()
            i = int(p.argmax())
            return {
                "label": self.meta["classes"][i],
                "score": float(p[i]),
                "probs": dict(zip(self.meta["classes"], p.astype(float).round(4).tolist())),
            }
        hit = [c for c, q, t in zip(self.meta["classes"], p, self.thr) if q >= t]
        if self.meta["mode"] == "binary" and not hit and self.meta.get("negative_class"):
            hit = [self.meta["negative_class"]]
        return {"labels": hit, "probs": dict(zip(self.meta["classes"], p.astype(float).round(4).tolist()))}

    def _detection(self, img, _):
        h, w = img.shape[:2]
        tile = self.meta["resize"] == "tile"
        Ms = (
            [io.T(-x, -y) for y, x in io.tile_grid(h, w, self.H, self.W)]
            if tile
            else [io.fit_matrix(w, h, self.W, self.H, self.meta["resize"])]
        )
        B, S, L = [], [], []
        for M in Ms:
            o = self._run(self._prep(img, M))
            b, s, l = o["boxes"][0], o["scores"][0], o["labels"][0]
            k = s >= self.thr[l]
            B.append(io.warp_boxes(b[k], np.linalg.inv(M))), S.append(s[k]), L.append(l[k])
        b, s, l = np.concatenate(B), np.concatenate(S), np.concatenate(L)
        b[:, 0::2], b[:, 1::2] = b[:, 0::2].clip(0, w), b[:, 1::2].clip(0, h)
        if tile and len(b):  # duplicate detections from neighbouring tiles
            off = l[:, None] * (max(h, w) + 1)
            xywh = np.concatenate([b[:, :2] + off, b[:, 2:] - b[:, :2]], 1)
            k = np.array(cv2.dnn.NMSBoxes(xywh.tolist(), s.tolist(), 0.0, 0.5)).reshape(-1).astype(int)
            b, s, l = b[k], s[k], l[k]
        return {
            "boxes": b.astype(float).round(1).tolist(),
            "scores": s.astype(float).round(4).tolist(),
            "labels": [self.meta["classes"][i] for i in l],
        }

    def _keypoints(self, img, boxes):
        """boxes: [[x1,y1,x2,y2],...] from a detector; without them the whole image is treated as one instance."""
        h, w = img.shape[:2]
        crop = self.meta.get("crop", True) and boxes is not None
        Ms = (
            [io.crop_matrix(b, self.W, self.H, self.meta["crop_pad"]) for b in boxes]
            if crop
            else [io.fit_matrix(w, h, self.W, self.H, self.meta["resize"])]
        )
        out = []
        for M in Ms:
            k = self._run(self._prep(img, M))["kpts"][0]
            out.append(np.concatenate([io.warp_points(k[:, :2], np.linalg.inv(M)), k[:, 2:]], 1).astype(float).round(3).tolist())
        return {"keypoints": out, "names": self.meta["keypoint_names"]}


def draw(img, r):
    v = img.copy()
    if "mask" in r:
        for c in range(r["mask"].shape[2]):
            m = r["mask"][..., c].astype(bool)
            v[m] = (v[m] * 0.5 + np.array(COL[c % len(COL)]) * 0.5).astype(np.uint8)
            cs, _ = cv2.findContours(r["mask"][..., c].copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(v, cs, -1, COL[c % len(COL)], 2)
    for b, s, l in zip(r.get("boxes", []), r.get("scores", []), r["labels"] if "boxes" in r else []):
        c = COL[sum(map(ord, l)) % len(COL)]
        cv2.rectangle(v, tuple(int(q) for q in b[:2]), tuple(int(q) for q in b[2:]), c, 2)
        cv2.putText(v, f"{l} {s:.2f}", (int(b[0]), max(12, int(b[1]) - 4)), 0, 0.5, c, 1, cv2.LINE_AA)
    for k in r.get("keypoints", []):
        for i, (x, y, s) in enumerate(k):
            cv2.circle(v, (int(x), int(y)), 4, COL[i % len(COL)], -1, cv2.LINE_AA)
    txt = f"{r['label']} {r['score']:.2f}" if "label" in r else ", ".join(r["labels"]) if "labels" in r and "boxes" not in r else ""
    if txt:
        cv2.putText(v, txt, (8, 24), 0, 0.7, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(v, txt, (8, 24), 0, 0.7, (20, 20, 20), 1, cv2.LINE_AA)
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--input", required=True, help="image, folder or worst.csv")
    ap.add_argument("--out", default="predictions")
    ap.add_argument("--model", default="model.onnx")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    p, src, out = Predictor(a.run, a.model, a.device), Path(a.input), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = (
        [Path(r["image"]) for r in csv.DictReader(open(src, encoding="utf-8"))]
        if src.suffix == ".csv"
        else io.list_images(src)
        if src.is_dir()
        else [src]
    )
    files = files[: a.limit] if a.limit else files
    with open(out / "predictions.jsonl", "w", encoding="utf-8") as f:
        t = []
        for i, fp in enumerate(files):
            img = io.read_image(fp)
            s = time.perf_counter()
            r = p(img)
            t.append((time.perf_counter() - s) * 1000)
            name = f"{i:05d}_{fp.stem}"
            if "mask" in r:
                m = r.pop("mask")
                for c, n in enumerate(p.meta["classes"]):
                    cv2.imencode(".png", m[..., c] * 255)[1].tofile(str(out / f"{name}_{c}.png"))
                vis = draw(img, {"mask": m, **r})
            else:
                vis = draw(img, r)
            cv2.imencode(".jpg", vis[..., ::-1])[1].tofile(str(out / f"{name}.jpg"))
            f.write(json.dumps({"image": str(fp), **r}, ensure_ascii=False) + "\n")
    print(
        f"{len(files)} images -> {out} | end-to-end p50 {np.percentile(t, 50):.1f} ms, p95 {np.percentile(t, 95):.1f} ms ({p.s.get_providers()[0]})"
    )


if __name__ == "__main__":
    main()
