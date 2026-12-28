"""Training.
  python train.py --config config.yaml --smoke      # first: shapes, loss, VRAM, single-batch overfit, time estimate
  python train.py --config config.yaml              # full training
python train.py --config config.yaml --set data.fold=1 train.epochs=60 out_dir=runs/fold1
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import io_utils as io
import numpy as np
import torch
import yaml
from data import CVDataset, make_loader, make_split
from losses import EXTRAS, build_loss
from metrics import PRIMARY, evaluate
from models import CVModel, Deploy


def load_cfg(path, overrides=()):
    cfg = yaml.safe_load(open(path, encoding="utf-8"))
    for o in overrides:
        k, v = o.split("=", 1)
        d, *rest = cfg, *k.split(".")
        for r in rest[:-1]:
            d = d.setdefault(r, {})
        d[rest[-1]] = yaml.safe_load(v)
    return cfg


class EMA:
    """Exponential moving average of the weights. The decay warms up so short runs work too."""

    def __init__(self, model, decay):
        self.decay, self.n = decay, 0
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            s.lerp_(v.detach(), 1 - d) if s.dtype.is_floating_point else s.copy_(v)


def param_groups(model, lr, enc_mult, wd):
    """Low LR for the encoder (keep pretrained features), full LR for decoder/head; no weight decay on biases and norms."""
    head, g = model.head_params_ids(), {}
    for p in model.parameters():
        if p.requires_grad:
            g.setdefault((id(p) in head, p.ndim > 1), []).append(p)
    return [dict(params=ps, lr=lr * (1 if h else enc_mult), weight_decay=wd if d else 0.0) for (h, d), ps in g.items()]


def set_encoder_frozen(model, frozen):
    head = model.head_params_ids()
    for p in model.parameters():
        if id(p) not in head:
            p.requires_grad_(not frozen)


def bn_eval(model):
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    cfg = load_cfg(a.config, a.set)
    t, seed = cfg["train"], cfg.get("seed", 42)
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------- data
    man = Path(cfg["manifest"])
    meta = json.load(open(man.parent / "dataset.json", encoding="utf-8"))
    rows = io.load_jsonl(man)
    tr, va, te = make_split(rows, cfg)
    json.dump(
        {k: [r["image"] for r in v] for k, v in (("train", tr), ("val", va), ("test", te))},
        open(out_dir / "split.json", "w", encoding="utf-8"),
        ensure_ascii=False,
    )
    need = {EXTRAS[l["name"]] for l in cfg["loss"] if l["name"] in EXTRAS} if cfg["task"] == "segmentation" else set()
    ds_tr, ds_va = CVDataset(tr, cfg, meta, True, need), CVDataset(va, cfg, meta, False)
    dl_tr, dl_va = make_loader(ds_tr, cfg, True), make_loader(ds_va, cfg, False)
    print(f"[data] train={len(ds_tr)} val={len(ds_va)} test={len(te)} | device={dev}")
    counts = Counter()
    if cfg["task"] == "classification":
        for r in tr:
            counts.update(r["label"] if isinstance(r["label"], list) else [r["label"]])
    counts = [counts.get(1, 0)] if cfg["mode"] == "binary" else [counts.get(i, 0) for i in range(len(cfg["classes"]))]

    # ---------- model
    model = CVModel(cfg).to(dev)
    if dev.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    crit = build_loss(cfg, counts, len(tr)).to(dev)
    n_par = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[model] {cfg['model']['arch']} + {cfg['model']['encoder']} | {n_par:.1f}M parameters")
    opt = torch.optim.AdamW(param_groups(model, t["lr"], t.get("encoder_lr_mult", 0.2), t.get("weight_decay", 0.05)))
    accum, epochs = t.get("accum", 1), t["epochs"]
    steps = max(1, len(dl_tr) // accum)
    warm, total = max(1, int(steps * t.get("warmup_epochs", 1))), steps * epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warm if s < warm else 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1, (s - warm) / max(1, total - warm)))),
    )
    amp = t.get("amp", "auto")
    use_amp = dev.type == "cuda" and amp != "off"
    dtype = torch.bfloat16 if use_amp and (amp == "bf16" or (amp == "auto" and torch.cuda.is_bf16_supported())) else torch.float16
    scaler = torch.amp.GradScaler(dev.type, enabled=use_amp and dtype == torch.float16)
    ema = EMA(model, t.get("ema", 0.999))
    mix = None
    if cfg["task"] == "classification" and cfg["mode"] == "multiclass" and (t.get("mixup") or t.get("cutmix")):
        from timm.data import Mixup

        mix = Mixup(
            t.get("mixup", 0),
            t.get("cutmix", 0),
            prob=t.get("mix_prob", 0.5),
            num_classes=len(cfg["classes"]),
            label_smoothing=cfg["loss"][0].get("smoothing", 0.0),
        )

    def to_dev(b):
        return {k: v.to(dev, non_blocking=True) if torch.is_tensor(v) else v for k, v in b.items()}

    def step(b, micro=0):
        x = b["image"]
        if mix is not None and len(x) % 2 == 0:
            x, b["label"] = mix(x.float(), b["label"])
        if dev.type == "cuda":
            x = x.to(memory_format=torch.channels_last)
        with torch.autocast(dev.type, dtype, enabled=use_amp):
            out = model(x)
        loss, parts = crit(out, b)  # outside autocast, fp32
        scaler.scale(loss / accum).backward()
        gn = None
        if (micro + 1) % accum == 0:
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), t.get("clip", 1.0))
            scaler.step(opt), scaler.update(), opt.zero_grad(set_to_none=True)
            ema.update(model)
        return loss.detach(), parts, gn

    # ---------- smoke test
    if a.smoke:
        ds_tr.aug = {}
        b = to_dev(next(iter(dl_tr)))
        print("[smoke] input:", tuple(b["image"].shape), b["image"].dtype)
        model.train()
        first, t0 = None, time.time()
        for g in opt.param_groups:
            g["lr"] = t["lr"] * 0.5
        for i in range(30):
            loss, parts, gn = step(dict(b), accum - 1)
            assert torch.isfinite(loss), f"loss is not finite: {parts}"
            if i == 0:
                first = float(loss)
                print("[smoke] first loss:", {k: round(float(v.detach()), 4) for k, v in parts.items()}, "| grad norm", round(float(gn), 3))
        per = (time.time() - t0) / 30
        last = float(loss)
        ok = last < 0.8 * first
        print(
            f"[smoke] single-batch overfit: {first:.4f} -> {last:.4f}  {'OK' if ok else 'WARNING: loss did not drop enough, check LR/labels'}"
        )
        if dev.type == "cuda":
            print(f"[smoke] peak training VRAM: {torch.cuda.max_memory_allocated() / 2**20:.0f} MB (batch={len(b['image'])})")
        dep = Deploy(model.eval())
        with torch.inference_mode():
            o = dep(b["image"])
        print("[smoke] deploy output:", {n: tuple(v.shape) for n, v in zip(dep.names, o)})
        print(
            f"[smoke] step {per * 1000:.0f} ms -> epoch ~{per * len(dl_tr) / 60:.1f} min, total ~{per * len(dl_tr) * epochs / 3600:.1f} h (excluding data loading and validation)"
        )
        return

    # ---------- training
    key, best, bad, start = cfg.get("metric") or PRIMARY[cfg["task"]], -1e9, 0, 0
    if a.resume and (out_dir / "last.pt").exists():
        ck = torch.load(out_dir / "last.pt", map_location=dev, weights_only=False)
        (
            model.load_state_dict(ck["model"]),
            opt.load_state_dict(ck["opt"]),
            sched.load_state_dict(ck["sched"]),
            scaler.load_state_dict(ck["scaler"]),
        )
        ema.shadow, ema.n, best, start, bad = ck["ema"], ck["ema_n"], ck["best"], ck["epoch"] + 1, ck["bad"]
        print(f"[resume] epoch {start} (best {key}={best:.4f})")
    ema_model = CVModel(cfg, pretrained=False).to(dev).eval()
    dep = Deploy(ema_model)

    def predict(x):
        x = x.to(dev, non_blocking=True)
        with torch.inference_mode(), torch.autocast(dev.type, dtype, enabled=use_amp):
            return dep(x)

    log = open(out_dir / "log.jsonl", "a", encoding="utf-8")
    freeze = t.get("freeze_epochs", 0)
    for ep in range(start, epochs):
        model.train()
        if ep < freeze or ep == freeze:
            set_encoder_frozen(model, ep < freeze)
        if not cfg["model"].get("pretrained", True):
            pass  # BN statistics are meaningless from random init, so never freeze them
        elif t.get("freeze_bn"):
            bn_eval(model)
        elif ep < freeze:
            bn_eval(model.encoder_module())
        t0, run = time.time(), Counter()
        for i, b in enumerate(dl_tr):
            loss, parts, gn = step(to_dev(b), i)
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"epoch {ep} step {i}: loss is not finite { ({k: float(v) for k, v in parts.items()}) }. "
                    "Lower the LR, try amp=off, look for broken labels."
                )
            for k, v in parts.items():
                run[k] += float(v.detach())
            if (i + 1) % accum == 0:
                sched.step()
        ema_model.load_state_dict(ema.shadow)
        m, cal, per = evaluate(predict, dl_va, cfg)
        rec = dict(
            epoch=ep,
            sec=round(time.time() - t0, 1),
            lr=opt.param_groups[-1]["lr"],
            train={k: round(v / len(dl_tr), 4) for k, v in run.items()},
            val={k: round(v, 4) for k, v in m.items()},
        )
        log.write(json.dumps(rec, ensure_ascii=False) + "\n"), log.flush()
        main_m = " ".join(f"{k}={v:.4f}" for k, v in m.items() if "/" not in k)
        print(f"ep {ep:3d} {rec['sec']:6.1f}s | " + " ".join(f"{k}:{v:.3f}" for k, v in rec["train"].items()) + f" | {main_m}")
        if m[key] > best + 1e-4:
            best, bad = m[key], 0
            torch.save({"model": ema.shadow, "cfg": cfg, "metrics": m, "calibration": cal, "epoch": ep}, out_dir / "best.pt")
            with open(out_dir / "worst.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["score", "image"])
                w.writerows([round(s, 4), ds_va.row_of(i)["image"]] for i, s in sorted(per, key=lambda z: z[1])[:200])
        else:
            bad += 1
        torch.save(
            dict(
                model=model.state_dict(),
                opt=opt.state_dict(),
                sched=sched.state_dict(),
                scaler=scaler.state_dict(),
                ema=ema.shadow,
                ema_n=ema.n,
                best=best,
                epoch=ep,
                bad=bad,
            ),
            out_dir / "last.pt",
        )
        if bad >= t.get("patience", 15):
            print(f"[stop] {key} did not improve for {bad} epochs")
            break

    # ---------- final report
    ck = torch.load(out_dir / "best.pt", map_location=dev, weights_only=False)
    ema_model.load_state_dict(ck["model"])
    res = {"best_epoch": ck["epoch"], "val": ck["metrics"], "calibration": ck["calibration"]}
    if te:  # the test set is measured only here, once
        res["test"], _, _ = evaluate(
            predict, make_loader(CVDataset(te, cfg, meta, False), cfg, False), cfg, fixed=ck["calibration"].get("thresholds")
        )  # thresholds come from val, never re-tuned on test
    json.dump(res, open(out_dir / "results.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"[done] best epoch {ck['epoch']} {key}={ck['metrics'][key]:.4f} -> {out_dir / 'best.pt'}")
    if te:
        print("[test]", {k: round(v, 4) for k, v in res["test"].items() if "/" not in k})


if __name__ == "__main__":
    main()
