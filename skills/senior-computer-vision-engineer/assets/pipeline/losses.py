"""Loss library. The losses listed in the config are summed:  loss: [{name: dice, weight: 1}, {name: bce, weight: 1}]

Rules:
- Every loss takes LOGITS and runs in float32 OUTSIDE autocast (Dice sums overflow in fp16).
- binary/multilabel -> sigmoid, multiclass -> softmax. Loss and inference always share the same activation.
"""

from __future__ import annotations

import math

import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from timm.loss import create_classification_loss
from torch import nn

IGNORE = 255
EXTRAS = {"skeleton_recall": "skeleton", "cc_dice": "regions", "boundary": "sdm"}  # maps requested from the data layer


# ================================================================ segmentation
def _fg(logits, target, mode):
    """(probability, target, validity), each B,C,H,W and foreground classes only."""
    if mode == "multiclass":
        p = logits.softmax(1)[:, 1:]
        t = torch.stack([target == c + 1 for c in range(p.shape[1])], 1).float()
        return p, t, (target != IGNORE)[:, None].float()
    if mode == "binary":
        return logits.sigmoid(), (target == 1)[:, None].float(), (target != IGNORE)[:, None].float()
    return logits.sigmoid(), target.float(), torch.ones_like(logits[:, :1])


class SegCE(nn.Module):
    """BCE (binary/multilabel) or softmax CE (multiclass). topk<1: mean of the hardest pixels (OHEM)."""

    def __init__(self, mode, n, class_weights=None, pos_weight=None, smoothing=0.0, topk=1.0):
        super().__init__()
        self.mode, self.smoothing, self.topk = mode, smoothing, topk
        self.register_buffer("cw", None if class_weights is None else torch.tensor(class_weights, dtype=torch.float32))
        self.register_buffer("pw", None if pos_weight is None else torch.tensor(pos_weight, dtype=torch.float32).view(-1, 1, 1))

    def forward(self, logits, target, batch):
        if self.mode == "multiclass":
            l = F.cross_entropy(logits, target, self.cw, ignore_index=IGNORE, label_smoothing=self.smoothing, reduction="none")
            valid = target != IGNORE
        else:
            t = target[:, None] if self.mode == "binary" else target
            valid = t != IGNORE
            tt = torch.where(valid, t, 0).float() * (1 - self.smoothing) + 0.5 * self.smoothing
            l = F.binary_cross_entropy_with_logits(logits, tt, pos_weight=self.pw, reduction="none")
        l = l[valid]
        if self.topk < 1 and l.numel():
            l = l.topk(max(1, int(l.numel() * self.topk))).values
        return l.mean() if l.numel() else logits.sum() * 0


class SegFocal(nn.Module):
    """A true SOFTMAX focal loss for multiclass. smp.losses.FocalLoss in multiclass mode applies a per-class SIGMOID,
    which does not match softmax inference, hence this separate implementation."""

    def __init__(self, mode, n, gamma=2.0, alpha=None):
        super().__init__()
        self.mode, self.gamma = mode, gamma
        self.bin = smp.losses.FocalLoss(
            "multilabel" if mode == "multilabel" else "binary",
            alpha=alpha,
            gamma=gamma,
            ignore_index=None if mode == "multilabel" else IGNORE,
        )

    def forward(self, logits, target, batch):
        if self.mode != "multiclass":
            return self.bin(logits, target if self.mode == "multilabel" else target[:, None])
        ce = F.cross_entropy(logits, target, ignore_index=IGNORE, reduction="none")
        return ((1 - torch.exp(-ce)) ** self.gamma * ce).sum() / (target != IGNORE).sum().clamp_min(1)


class SmpRegion(nn.Module):
    """smp Dice / Jaccard / Tversky / Lovasz. Sums run over the batch, so an empty mask does not blow up as it does with
    per-image Dice. smp Dice returns 0 when a batch has no positives -> the CE/BCE term is what teaches negatives."""

    def __init__(self, kind, mode, n, **kw):
        super().__init__()
        cls = {
            "dice": smp.losses.DiceLoss,
            "jaccard": smp.losses.JaccardLoss,
            "tversky": smp.losses.TverskyLoss,
            "lovasz": smp.losses.LovaszLoss,
        }[kind]
        if kind != "lovasz" and mode == "multiclass":
            kw.setdefault("classes", list(range(1, n + 1)))  # exclude background
        if mode != "multilabel":
            kw["ignore_index"] = IGNORE
        self.mode, self.fn = mode, cls(mode, **kw)

    def forward(self, logits, target, batch):
        return self.fn(logits, target if self.mode != "binary" else target[:, None])


class SkeletonRecall(nn.Module):
    """Skeleton Recall Loss (Kirchhoff, ECCV 2024): how much of the GT skeleton was found? For thin/tubular structures."""

    def __init__(self, mode, n):
        super().__init__()
        self.mode = mode

    def forward(self, logits, target, batch):
        p, _, v = _fg(logits, target, self.mode)
        sk = batch["skeleton"].float() * v
        tot = sk.sum((0, 2, 3))
        rec = (p * sk).sum((0, 2, 3)) / tot.clamp_min(1)
        has = (tot > 0).float()
        return ((1 - rec) * has).sum() / has.sum().clamp_min(1)


class CCDice(nn.Module):
    """CC-Dice (CC-DiceCE, 2025): Dice computed separately inside the Voronoi region of each connected component.
    A small object weighs as much as a large one -> small-object recall goes up."""

    def __init__(self, mode, n):
        super().__init__()
        self.mode = mode

    def forward(self, logits, target, batch):
        p, t, v = _fg(logits, target, self.mode)
        reg = batch["regions"].long()  # B,C,H,W ; 0 = no object in this channel
        B, C = reg.shape[:2]
        R = int(reg.max()) + 1
        if R == 1:
            return logits.sum() * 0
        idx = (reg + (torch.arange(B * C, device=reg.device).view(B, C, 1, 1) * R)).flatten()

        def agg(x):
            return torch.zeros(B * C * R, device=p.device).index_add_(0, idx, x.flatten())

        inter, den, has = agg(p * t * v), agg((p + t) * v), agg(t * v)
        ok = (torch.arange(B * C * R, device=p.device) % R > 0) & (has > 0)
        return (1 - 2 * inter[ok] / den[ok].clamp_min(1e-6)).mean() if ok.any() else logits.sum() * 0


class Boundary(nn.Module):
    """Boundary loss (Kervadec): probability x signed distance. Never use it alone; add it to a region loss with a small weight."""

    def __init__(self, mode, n):
        super().__init__()
        self.mode = mode

    def forward(self, logits, target, batch):
        p, _, v = _fg(logits, target, self.mode)
        return (p * batch["sdm"].float() * v).mean()


SEG = {"bce": SegCE, "ce": SegCE, "focal": SegFocal, "skeleton_recall": SkeletonRecall, "cc_dice": CCDice, "boundary": Boundary}


class SegLoss(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        mode, n = cfg["mode"], len(cfg["classes"])
        self.parts, self.w = nn.ModuleDict(), {}
        for spec in cfg["loss"]:
            s = dict(spec)
            name, w = s.pop("name"), s.pop("weight", 1.0)
            self.parts[name] = SEG[name](mode, n, **s) if name in SEG else SmpRegion(name, mode, n, **s)
            self.w[name] = w
        self.aux_w = cfg["model"].get("aux_weight", 0.2) if cfg["model"].get("aux_cls") else 0

    def forward(self, out, batch):
        logits = out["logits"].float()
        d = {k: self.w[k] * f(logits, batch["mask"], batch) for k, f in self.parts.items()}
        if self.aux_w:
            d["aux"] = self.aux_w * F.binary_cross_entropy_with_logits(out["aux"].float(), batch["present"])
        return sum(d.values()), d


# ================================================================ classification
class ClsLoss(nn.Module):
    """ce (label smoothing + logit adjustment + soft targets), focal, and the timm factory: bce, asl, poly, twoway, zlpr, db."""

    def __init__(self, cfg, counts, n_samples):
        super().__init__()
        s = dict(cfg["loss"][0])
        self.name, self.mode = s.pop("name"), cfg["mode"]
        s.pop("weight", None)
        c = torch.tensor(counts, dtype=torch.float32).clamp_min(1)
        if self.mode == "multiclass":
            self.smoothing, self.gamma = s.pop("smoothing", 0.0), s.pop("gamma", 2.0)
            # Logit adjustment (Menon 2021): the log-prior is added in training and NOT at inference -> minimizes balanced error
            self.register_buffer("adj", s.pop("logit_adjust_tau", 0.0) * (c / c.sum()).log())
        elif self.name == "focal":
            self.fn = smp.losses.FocalLoss("multilabel", alpha=s.get("alpha"), gamma=s.get("gamma", 2.0))
        else:
            if self.name == "db":
                s.update(class_counts=counts, num_samples=n_samples)
            self.fn = create_classification_loss(self.name, multi_label=True, **s)

    def forward(self, out, batch):
        z, y = out["logits"].float(), batch["label"]
        if self.mode == "multiclass":
            if self.training:
                z = z + self.adj
            if self.name == "focal":
                ce = F.cross_entropy(z, y, reduction="none")
                l = ((1 - torch.exp(-ce)) ** self.gamma * ce).mean()
            else:
                l = F.cross_entropy(z, y, label_smoothing=0.0 if y.ndim == 2 else self.smoothing)
        else:
            l = self.fn(z, (y[:, None] if y.ndim == 1 else y).float())
        return l, {self.name: l}


# ================================================================ detection (compact, NMS-free)
def nwd(a, b, c=12.8):
    """Normalized Wasserstein Distance: on boxes a few pixels wide IoU collapses with a 1 px shift, NWD stays smooth."""
    ca, cb, wa, wb = (a[:, :2] + a[:, 2:]) / 2, (b[:, :2] + b[:, 2:]) / 2, a[:, 2:] - a[:, :2], b[:, 2:] - b[:, :2]
    return torch.exp(-torch.sqrt(((ca - cb) ** 2).sum(1) + ((wa - wb) ** 2).sum(1) / 4 + 1e-7) / c)


class DetLoss(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        s = {l["name"]: l for l in cfg["loss"]}
        self.w_hm, self.w_box = s.get("heatmap_focal", {}).get("weight", 1.0), s.get("giou", {}).get("weight", 5.0)
        self.w_nwd = s.get("nwd", {}).get("weight", 0.0)

    def forward(self, out, batch):
        from torchvision.ops import generalized_box_iou_loss

        z, t, w = out["heatmap"].float(), batch["heatmap"], batch["box_w"]
        logp, logn = F.logsigmoid(z), F.logsigmoid(-z)
        p, pos = z.sigmoid(), t.eq(1)
        n = pos.sum().clamp_min(1)
        hm = -(((1 - p) ** 2 * logp)[pos].sum() + ((1 - t) ** 4 * p**2 * logn)[~pos].sum()) / n
        m = w > 0
        pred, gt, ww = out["boxes"].float().permute(0, 2, 3, 1)[m], batch["box_t"].permute(0, 2, 3, 1)[m], w[m]
        g = (generalized_box_iou_loss(pred, gt) * ww).sum() / ww.sum().clamp_min(1e-6) if m.any() else z.sum() * 0
        d = {"heatmap": self.w_hm * hm, "giou": self.w_box * g}
        if self.w_nwd:
            d["nwd"] = self.w_nwd * (((1 - nwd(pred, gt)) * ww).sum() / ww.sum().clamp_min(1e-6) if m.any() else z.sum() * 0)
        return sum(d.values()), d


# ================================================================ keypoints
class KptLoss(nn.Module):
    """dsnt: heatmap + differentiable coordinates (softmax). simcc: 1D classification for x and for y (softmax, KL)."""

    def __init__(self, cfg):
        super().__init__()
        self.name, self.size = cfg["loss"][0]["name"], cfg["data"]["size"]
        self.js = cfg["loss"][0].get("js_weight", 1.0)
        self.sigma = cfg["loss"][0].get("sigma", 2.0)

    @staticmethod
    def _gauss(mu, n, sigma, dev):
        x = torch.arange(n, device=dev, dtype=torch.float32) + 0.5
        g = torch.exp(-((x - mu[..., None]) ** 2) / (2 * sigma**2))
        return g / g.sum(-1, keepdim=True).clamp_min(1e-9)

    def forward(self, out, batch):
        k, v, (H, W) = batch["kpts"], batch["vis"], self.size
        nv = v.sum().clamp_min(1)
        if self.name == "simcc":
            tot = 0
            for z, mu, L in ((out["x"], k[..., 0], W), (out["y"], k[..., 1], H)):
                n = z.shape[-1]
                t = self._gauss(mu * n / L, n, math.sqrt(n / 16), z.device)
                tot = tot + ((t * (t.clamp_min(1e-9).log() - z.float().log_softmax(-1))).sum(-1) * v).sum() / nv
            return tot, {"simcc_kl": tot}
        z = out["heatmap"].float()
        h, w = z.shape[-2:]
        p = z.flatten(2).softmax(-1).view_as(z)
        t = (
            self._gauss(k[..., 1] * h / H, h, self.sigma, z.device)[..., None]
            * self._gauss(k[..., 0] * w / W, w, self.sigma, z.device)[..., None, :]
        )
        coord = (((out["coords"].float() - k) / torch.tensor([W, H], device=z.device) * 2).norm(dim=-1) * v).sum() / nv
        m = (p + t) / 2

        def kl(a, b):
            return (a * ((a + 1e-9).log() - (b + 1e-9).log())).sum((-2, -1))

        js = ((kl(p, m) + kl(t, m)) / 2 * v).sum() / nv
        return coord + self.js * js, {"coord": coord, "js": self.js * js}


def build_loss(cfg, counts=None, n_samples=0):
    return {
        "segmentation": lambda: SegLoss(cfg),
        "classification": lambda: ClsLoss(cfg, counts, n_samples),
        "detection": lambda: DetLoss(cfg),
        "keypoints": lambda: KptLoss(cfg),
    }[cfg["task"]]()
