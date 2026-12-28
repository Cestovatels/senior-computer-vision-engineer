"""best.pt -> model.onnx + meta.json, with parity, metric and latency checks.
  python export.py --run runs/exp1 --eval            # fp32 + val metric (compared with PyTorch)
python export.py --run runs/exp1 --fp16 --int8 --eval
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import io_utils as io
import numpy as np
import onnxruntime as ort
import torch
from data import CVDataset, make_loader
from metrics import PRIMARY, evaluate
from models import CVModel, Deploy, reparameterize


def session(path, device="auto"):
    prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device != "cpu" else ["CPUExecutionProvider"]
    return ort.InferenceSession(str(path), providers=[p for p in prov if p in ort.get_available_providers()])


def to_onnx(dep, x, path, opset):
    names, kw = dep.names, dict(input_names=["image"], output_names=dep.names, opset_version=opset)
    try:
        torch.onnx.export(
            dep,
            (x,),
            str(path),
            dynamo=True,
            external_data=False,
            verbose=False,
            dynamic_shapes=({0: torch.export.Dim("batch", min=1, max=64)},),
            **kw,
        )
    except Exception as e:  # if the new exporter does not support a layer, use the legacy path
        print("[onnx] dynamo exporter failed, trying the legacy exporter:", str(e).splitlines()[0][:120])
        torch.onnx.export(dep, (x,), str(path), dynamo=False, dynamic_axes={n: {0: "batch"} for n in ["image", *names]}, **kw)


def latency(sess, x, n=30):
    for _ in range(5):
        sess.run(None, {"image": x})
    t = []
    for _ in range(n):
        s = time.perf_counter()
        sess.run(None, {"image": x})
        t.append((time.perf_counter() - s) * 1000)
    return np.percentile(t, 50), np.percentile(t, 95)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--opset", type=int, default=18)
    ap.add_argument("--fp16", action="store_true", help="half precision for GPU (does not speed up CPU)")
    ap.add_argument("--int8", action="store_true", help="static quantization for CPU/edge (calibrated on val images)")
    ap.add_argument("--eval", action="store_true", help="score every variant on the val set")
    ap.add_argument("--calib", type=int, default=100)
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    run = Path(a.run)
    ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    model = CVModel(cfg, pretrained=False)
    model.load_state_dict(ck["model"])
    H, W = cfg["data"]["size"]
    tile = cfg["data"].get("resize") == "tile"
    dep = Deploy(reparameterize(model.eval()), seg_output="probs" if tile else "auto").eval()

    split = json.load(open(run / "split.json", encoding="utf-8"))
    man = Path(cfg["manifest"])
    meta_ds = json.load(open(man.parent / "dataset.json", encoding="utf-8"))
    val_set = set(split["val"])
    va = CVDataset([r for r in io.load_jsonl(man) if r["image"] in val_set], cfg, meta_ds, False)
    cfg["data"]["workers"] = 0
    x = torch.stack([va[i % len(va)]["image"] for i in range(2)])

    path = run / "model.onnx"
    to_onnx(dep, x, path, a.opset)
    with torch.inference_mode():
        ref = [o.numpy() for o in dep(x)]
    out = session(path, "cpu").run(None, {"image": x.numpy()})
    print("[parity] PyTorch vs ONNX, largest absolute difference:")
    if cfg["task"] == "detection":  # the order of low-score padding detections is meaningless: compare real candidates only
        k = (ref[1] > 0.05) & (out[1] > 0.05)
        ref, out = [r[k] for r in ref], [o[k] for o in out]
        print(f"   (over {int(k.sum())} candidate detections)")
    for n, r, o in zip(dep.names, ref, out):
        if not r.size:
            continue
        diff = (r != o).mean() if n in ("classmap", "labels") else np.abs(r.astype(np.float64) - o).max()
        print(f"   {n:9s} {diff:.2e}" + (" (fraction of differing elements)" if n in ("classmap", "labels") else ""))
    variants = {"fp32": path}
    if a.fp16:
        # Network weights in fp16; normalization and post-processing stay fp32 (safer than a graph converter)
        import copy

        d16, p = copy.deepcopy(dep), run / "model_fp16.onnx"
        for name in ("net", "kp", "fx", "fy"):
            if hasattr(d16.m, name):
                getattr(d16.m, name).half()
        to_onnx(d16, x, p, a.opset)
        variants["fp16"] = p
    if a.int8:
        from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
        from onnxruntime.quantization.shape_inference import quant_pre_process

        class Reader(CalibrationDataReader):
            def __init__(self):
                idx = np.random.default_rng(0).permutation(len(va))[: a.calib]
                self.it = iter({"image": va[int(i)]["image"][None].numpy()} for i in idx)

            def get_next(self):
                return next(self.it, None)

        pre, p = run / "_pre.onnx", run / "model_int8.onnx"
        quant_pre_process(str(path), str(pre), skip_symbolic_shape=True)
        # Conv/MatMul/Gemm only: post-processing (sigmoid, topk, softmax) stays float, which limits the accuracy drop
        quantize_static(
            str(pre),
            str(p),
            Reader(),
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["Conv", "MatMul", "Gemm"],
        )
        pre.unlink()
        variants["int8"] = p

    key, report = cfg.get("metric") or PRIMARY[cfg["task"]], {}
    thr = ck["calibration"].get("thresholds")
    print(
        f"\n{'variant':8s} {'size MB':>9s} {'p50 ms':>8s} {'p95 ms':>8s}  {key if a.eval else ''}   (batch=1, provider: {session(path).get_providers()[0]})"
    )
    if a.eval:
        print(f"{'pytorch':8s} {'':9s} {'':8s} {'':8s}  {ck['metrics'][key]:.4f}")
    for name, p in variants.items():
        try:
            s = session(p)
            p50, p95 = latency(s, x[:1].numpy())
        except Exception as e:
            print(f"{name:8s} failed: {str(e).splitlines()[0][:110]}")
            continue
        r = {"mb": round(p.stat().st_size / 2**20, 2), "p50_ms": round(p50, 2), "p95_ms": round(p95, 2)}
        if a.eval:
            m, _, _ = evaluate(lambda b: s.run(None, {"image": b.numpy()}), make_loader(va, cfg, False), cfg, fixed=thr)
            r[key] = round(m[key], 4)
        report[name] = r
        print(f"{name:8s} {r['mb']:9.2f} {r['p50_ms']:8.2f} {r['p95_ms']:8.2f}  {r.get(key, '')}")
    json.dump(
        {
            k: v
            for k, v in {
                "task": cfg["task"],
                "mode": cfg["mode"],
                "classes": cfg["classes"],
                "negative_class": cfg.get("negative_class"),
                "size": [H, W],
                "resize": cfg["data"].get("resize", "letterbox"),
                "outputs": dep.names,
                "input": "uint8 NCHW RGB 0-255 (normalization is inside the model)",
                "crop": cfg["data"].get("crop", True),
                "crop_pad": cfg["data"].get("crop_pad", 1.25),
                "keypoint_names": cfg.get("keypoint_names"),
                **ck["calibration"],
                "encoder": cfg["model"]["encoder"],
                "val_metrics": {k: v for k, v in ck["metrics"].items() if "/" not in k},
                "variants": report,
            }.items()
            if v is not None
        },
        open(run / "meta.json", "w", encoding="utf-8"),
        indent=2,
        ensure_ascii=False,
    )
    print(f"\n[written] {path}  and  {run / 'meta.json'}")


if __name__ == "__main__":
    main()
