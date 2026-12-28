"""Measure candidate models ON THE TARGET HARDWARE (downloads no weights). Decide with this, not with FLOPs.
  python benchmark.py --config config.yaml                       # candidates listed in the config
python benchmark.py --config config.yaml --target-ms 10 --max-vram 1500 --train-batch 8
  python benchmark.py --config config.yaml --ort --device cpu    # CPU deployment: measure with ONNX Runtime
"""

from __future__ import annotations

import argparse
import copy
import json
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import timm
import torch
from losses import build_loss
from models import CVModel, Deploy, reparameterize
from train import load_cfg

warnings.filterwarnings("ignore")


def fake_batch(cfg, b, dev):
    H, W = cfg["data"]["size"]
    n, k = len(cfg["classes"]), len(cfg.get("keypoint_names") or [1])
    x = {"image": torch.randint(0, 255, (b, 3, H, W), dtype=torch.uint8)}
    t = cfg["task"]
    if t == "segmentation":
        m = torch.zeros((b, n, H, W) if cfg["mode"] == "multilabel" else (b, H, W), dtype=torch.long)
        m[..., H // 4 : H // 2, W // 4 : W // 2] = 1
        x.update(
            mask=m,
            present=torch.ones(b, n),
            skeleton=torch.ones(b, n, H, W, dtype=torch.uint8),
            regions=torch.ones(b, n, H, W, dtype=torch.int32),
            sdm=torch.zeros(b, n, H, W),
        )
    elif t == "classification":
        x["label"] = torch.zeros(b, n) if cfg["mode"] == "multilabel" else torch.zeros(b, dtype=torch.long)
    elif t == "detection":
        h, w = H // 4, W // 4
        hm, bw, bt = torch.zeros(b, n, h, w), torch.zeros(b, h, w), torch.zeros(b, 4, h, w)
        hm[:, 0, h // 2, w // 2] = bw[:, h // 2, w // 2] = 1
        bt[:, :, h // 2, w // 2] = torch.tensor([W * 0.4, H * 0.4, W * 0.6, H * 0.6])
        x.update(heatmap=hm, box_w=bw, box_t=bt)
    else:
        x.update(kpts=torch.full((b, k, 2), W / 2.0), vis=torch.ones(b, k), scale=torch.full((b,), float(W)))
    return {a: v.to(dev) for a, v in x.items()}


def lic_note(l):
    l = str(l).lower()
    return (
        " (NON-COMMERCIAL)"
        if "-nc" in l or "noncommercial" in l or "amlr" in l
        else ""
        if l in ("apache-2.0", "mit", "bsd-3-clause")
        else " (read the terms)"
    )


def timed(fn, sync, n=40, warm=8):
    t = []
    for i in range(n + warm):
        sync()
        s = time.perf_counter()
        fn()
        sync()
        if i >= warm:
            t.append((time.perf_counter() - s) * 1000)
    return np.percentile(t, 50), np.percentile(t, 95)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--candidates", help='"arch:encoder,arch:encoder" (default: config.candidates)')
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--ort", action="store_true")
    ap.add_argument("--train-batch", type=int, default=0, help="if >0, also measure training VRAM at this batch size (cuda)")
    ap.add_argument("--target-ms", type=float)
    ap.add_argument("--max-vram", type=float)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg, dev = load_cfg(a.config, a.set), torch.device(a.device)
    cuda = dev.type == "cuda"
    base = {"arch": cfg["model"]["arch"], "encoder": cfg["model"]["encoder"], "decoder": cfg["model"].get("decoder")}
    cands = (
        [dict(zip(("arch", "encoder"), c.strip().split(":", 1))) for c in a.candidates.split(",")]
        if a.candidates
        else [base] + (cfg.get("candidates") or [])
    )
    H, W = cfg["data"]["size"]
    print(
        f"input {H}x{W} | {torch.cuda.get_device_name() if cuda else 'CPU'} | {'ONNX Runtime' if a.ort else 'PyTorch' + (' AMP' if cuda else '')} | batch=1\n"
    )
    print(f"{'arch':14s} {'encoder':46s} {'M par':>6s} {'GMAC':>7s} {'p50ms':>7s} {'p95ms':>7s} {'inf.MB':>7s} {'trn.MB':>7s}  license")
    res = []
    for c in cands:
        cc = copy.deepcopy(cfg)
        cc["model"].update(
            arch=c["arch"], encoder=c["encoder"], decoder=c.get("decoder") or (base["decoder"] if c["arch"] == base["arch"] else None)
        )
        if cc["task"] == "keypoints":
            cc["loss"] = [{"name": "simcc" if c["arch"] == "simcc" else "dsnt"}]
        r = dict(arch=c["arch"], encoder=c["encoder"], license=getattr(timm.get_pretrained_cfg(c["encoder"]), "license", None))
        try:
            m = CVModel(cc, pretrained=False).to(dev)
            if cuda and a.train_batch:
                torch.cuda.reset_peak_memory_stats()
                b, crit = fake_batch(cc, a.train_batch, dev), build_loss(cc, [1] * len(cc["classes"]), 10).to(dev)
                with torch.autocast("cuda", torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
                    o = m.train()(b["image"])
                crit(o, b)[0].backward()
                r["train_mb"] = torch.cuda.max_memory_allocated() / 2**20
                m.zero_grad(set_to_none=True)
                del b, o, crit
                torch.cuda.empty_cache()
            r["params_m"] = sum(p.numel() for p in m.parameters()) / 1e6
            dep = Deploy(reparameterize(m.eval())).to(dev)
            x = torch.randint(0, 255, (1, 3, H, W), dtype=torch.uint8, device=dev)
            from torch.utils.flop_counter import FlopCounterMode

            with torch.no_grad(), FlopCounterMode(display=False) as f:
                dep(x)
            r["gmac"] = f.get_total_flops() / 2e9
            if a.ort:
                from export import session, to_onnx

                with tempfile.TemporaryDirectory() as td:
                    to_onnx(dep.cpu(), x.cpu().repeat(2, 1, 1, 1), Path(td) / "m.onnx", 18)
                    s, xn = session(Path(td) / "m.onnx", a.device), x.cpu().numpy()
                    r["p50"], r["p95"] = timed(lambda: s.run(None, {"image": xn}), lambda: None)
            else:
                if cuda:
                    dep, x = dep.to(memory_format=torch.channels_last), x.to(memory_format=torch.channels_last)
                    torch.cuda.empty_cache(), torch.cuda.reset_peak_memory_stats()
                with torch.inference_mode(), torch.autocast(dev.type, torch.float16, enabled=cuda):
                    r["p50"], r["p95"] = timed(lambda: dep(x), torch.cuda.synchronize if cuda else lambda: None)
                if cuda:
                    r["infer_mb"] = torch.cuda.max_memory_allocated() / 2**20
        except Exception as e:
            r["error"] = str(e).splitlines()[0][:100] if str(e) else repr(e)
            print(f"{r['arch']:14s} {r['encoder']:46s} ERROR: {r['error']}")
            res.append(r)
            continue
        r["ok"] = (not a.target_ms or r["p95"] <= a.target_ms) and (not a.max_vram or r.get("infer_mb", 0) <= a.max_vram)
        res.append(r)
        print(
            f"{r['arch']:14s} {r['encoder']:46s} {r['params_m']:6.1f} {r['gmac']:7.1f} {r['p50']:7.1f} {r['p95']:7.1f} "
            f"{r.get('infer_mb', float('nan')):7.0f} {r.get('train_mb', float('nan')):7.0f}  {r['license']}{lic_note(r['license'])}{'' if r['ok'] else '   << over budget'}"
        )
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / "benchmark.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False, default=float)


if __name__ == "__main__":
    main()
