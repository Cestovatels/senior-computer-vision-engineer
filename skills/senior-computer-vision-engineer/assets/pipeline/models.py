"""Models: smp (encoder-decoder) + timm (encoder). Input is always uint8/0-255 RGB; normalization is inside the model."""

from __future__ import annotations

import math

import segmentation_models_pytorch as smp
import timm
import torch
import torch.nn.functional as F
from torch import nn


def _smp(arch, enc, pretrained, classes, **kw):
    """timm encoders go to smp with the 'tu-' prefix; the weight tag (e.g. .in12k_ft_in1k) stays in the name."""
    return getattr(smp, arch)(f"tu-{enc}", encoder_weights=True if pretrained else None, classes=classes, **kw)


class CVModel(nn.Module):
    def __init__(self, cfg, pretrained=None):
        super().__init__()
        m, self.task, self.mode = cfg["model"], cfg["task"], cfg["mode"]
        n, enc, arch = len(cfg["classes"]), m["encoder"], m["arch"]
        pre = m.get("pretrained", True) if pretrained is None else pretrained
        self.arch, self.size, dec = arch, tuple(cfg["data"]["size"]), dict(m.get("decoder") or {})
        pc = timm.get_pretrained_cfg(enc)
        mean, std = (pc.mean, pc.std) if pc else ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1) * 255, persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1) * 255, persistent=False)
        if self.task == "segmentation":
            if m.get("aux_cls"):
                dec["aux_params"] = {"classes": n, "pooling": "avg", "dropout": 0.2}
            self.net = _smp(arch, enc, pre, n + (self.mode == "multiclass"), **dec)
        elif self.task == "classification":
            self.net = timm.create_model(
                enc,
                pretrained=pre,
                num_classes=n,
                drop_rate=m.get("drop", 0.0),
                **({"drop_path_rate": m["drop_path"]} if m.get("drop_path") else {}),
            )
        elif self.task == "detection":  # stride-4 center heatmap + ltrb
            self.net = _smp("FPN", enc, pre, n + 4, upsampling=1, **dec)
            with torch.no_grad():
                conv = next(x for x in self.net.segmentation_head.modules() if isinstance(x, nn.Conv2d))
                conv.bias[:n] = -4.0  # start from "background everywhere": avoids a loss explosion in the first steps
        elif arch == "simcc":  # no decoder: lowest VRAM
            self.net = timm.create_model(enc, pretrained=pre, features_only=True, out_indices=(-1,))
            ch, st = self.net.feature_info.channels()[-1], self.net.feature_info.reduction()[-1]
            k, (H, W), s = len(cfg["keypoint_names"]), self.size, m.get("simcc_split", 2)
            self.kp = nn.Sequential(nn.Conv2d(ch, 4 * k, 1), nn.BatchNorm2d(4 * k), nn.GELU(), nn.Conv2d(4 * k, k, 7, padding=3))
            f = math.ceil(H / st) * math.ceil(W / st)
            self.fx, self.fy = nn.Linear(f, W * s), nn.Linear(f, H * s)
        else:
            self.net = _smp(arch, enc, pre, len(cfg["keypoint_names"]), **({"upsampling": 1} | dec if arch != "Unet" else dec))

    # ---------------- helpers
    def encoder_module(self):
        return self.net if self.task == "classification" or self.arch == "simcc" else self.net.encoder

    def head_params_ids(self):
        if self.task == "classification":
            return {id(p) for p in self.net.get_classifier().parameters()}
        enc = {id(p) for p in self.encoder_module().parameters()}
        return {id(p) for p in self.parameters() if id(p) not in enc}

    def forward(self, x):
        x = ((x.float() - self.mean) / self.std).to(next(self.net.parameters()).dtype)  # allows fp16 export through .half()
        if self.task == "segmentation":
            y = self.net(x)
            return {"logits": y[0], "aux": y[1]} if isinstance(y, tuple) else {"logits": y}
        if self.task == "classification":
            return {"logits": self.net(x)}
        if self.task == "detection":
            y = self.net(x)
            hm, d = y[:, :-4], F.softplus(y[:, -4:].float()) * 16
            h, w = hm.shape[-2:]
            cx = (torch.arange(w, device=y.device, dtype=torch.float32) + 0.5) * 4
            cy = ((torch.arange(h, device=y.device, dtype=torch.float32) + 0.5) * 4)[:, None]
            return {"heatmap": hm, "boxes": torch.stack([cx - d[:, 0], cy - d[:, 1], cx + d[:, 2], cy + d[:, 3]], 1)}
        if self.arch == "simcc":
            f = self.kp(self.net(x)[-1]).flatten(2)
            return {"x": self.fx(f), "y": self.fy(f)}
        z = self.net(x)
        h, w = z.shape[-2:]
        p = z.float().flatten(2).softmax(-1).view(*z.shape)
        gx = (torch.arange(w, device=z.device, dtype=torch.float32) + 0.5) * self.size[1] / w
        gy = (torch.arange(h, device=z.device, dtype=torch.float32) + 0.5) * self.size[0] / h
        return {"heatmap": z, "coords": torch.stack([(p.sum(-2) * gx).sum(-1), (p.sum(-1) * gy).sum(-1)], -1)}


class Deploy(nn.Module):
    """Production wrapper: uint8 NCHW RGB in, decision-ready output out (activation + decoding are part of the graph)."""

    def __init__(self, model: CVModel, topk=100, seg_output="auto"):
        super().__init__()
        self.m, self.topk = model, topk
        self.classmap = seg_output == "classmap" or (seg_output == "auto" and model.mode == "multiclass")

    @property
    def names(self):
        t = self.m.task
        if t == "segmentation":
            return (["classmap"] if self.classmap else ["probs"]) + (
                ["present"] if getattr(self.m.net, "classification_head", None) is not None else []
            )
        return {"classification": ["probs"], "detection": ["boxes", "scores", "labels"], "keypoints": ["kpts"]}[t]

    def forward(self, x):
        o, m = self.m(x), self.m
        if m.task == "segmentation":
            z = o["logits"].float()
            if m.mode == "multiclass":
                y = z.argmax(1).to(torch.uint8) if self.classmap else z.softmax(1)
            else:
                y = z.sigmoid()
            return (y, o["aux"].float().sigmoid()) if "aux" in o else (y,)
        if m.task == "classification":
            z = o["logits"].float()
            return (z.softmax(1) if m.mode == "multiclass" else z.sigmoid(),)
        if m.task == "detection":
            p = o["heatmap"].float().sigmoid()
            p = p * (F.max_pool2d(p, 3, 1, 1) == p)  # peak picking instead of NMS
            B, C, h, w = p.shape
            s, i = p.flatten(1).topk(min(self.topk, C * h * w))
            loc = i % (h * w)
            b = o["boxes"].flatten(2).gather(2, loc[:, None].expand(-1, 4, -1)).transpose(1, 2)
            return b, s, i // (h * w)
        if m.arch == "simcc":
            xy, conf = [], []
            for z, L in ((o["x"], m.size[1]), (o["y"], m.size[0])):
                n = z.shape[-1]
                v, i = z.float().softmax(-1).max(-1)
                xy.append((i.float() + 0.5) * L / n)
                conf.append((v * math.sqrt(2 * math.pi * n / 16)).clamp(0, 1))
            return (torch.stack([*xy, torch.minimum(*conf)], -1),)
        z = o["heatmap"].float()
        peak = z.flatten(2).softmax(-1).amax(-1) * 2 * math.pi * 4.0
        return (torch.cat([o["coords"], peak.clamp(0, 1)[..., None]], -1),)


def reparameterize(model):
    """Fold multi-branch training blocks (RepViT / FastViT / MobileOne) into single convolutions: same output, faster."""
    try:
        from timm.models import reparameterize_model
    except ImportError:  # timm < 1.0.31
        from timm.utils.model import reparameterize_model
    model.net = reparameterize_model(model.net, inplace=True)
    return model
