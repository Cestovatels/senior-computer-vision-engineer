"""Metrics. They all consume Deploy outputs, so the same code scores the PyTorch model and the ONNX model."""

from __future__ import annotations

import contextlib
import io as _io

import numpy as np
import torch

IGNORE = 255
EPS = 1e-9


class SegMeter:
    """binary/multilabel: 200-bin histogram -> exact global Dice/IoU at every threshold. multiclass: confusion matrix."""

    BINS = 200

    def __init__(self, cfg, fixed=None):
        self.fixed = fixed
        self.mode, self.classes, self.beta = cfg["mode"], cfg["classes"], cfg.get("threshold_beta", 1.0)
        n = len(self.classes)
        self.hist = np.zeros((2, n, self.BINS), np.int64)
        self.cm = np.zeros((n + 1, n + 1), np.int64)
        self.per_image = []

    def update(self, out, batch):
        y, t = torch.as_tensor(out[0]), batch["mask"]
        n = len(self.classes)
        y, t = y.cpu(), t.cpu()
        if self.mode == "multiclass":
            y = (y if y.ndim == 3 else y.argmax(1)).long()
            ok = t != IGNORE
            self.cm += torch.bincount(t[ok] * (n + 1) + y[ok], minlength=(n + 1) ** 2).view(n + 1, n + 1).numpy()
            pred = torch.stack([y == c + 1 for c in range(n)], 1)
            tt = torch.stack([t == c + 1 for c in range(n)], 1)
            ok = ok[:, None]
        else:
            tt = t[:, None] if t.ndim == 3 else t
            ok = tt != IGNORE
            tt = tt == 1
            q = (y * self.BINS).long().clamp(0, self.BINS - 1)
            for c in range(n):
                m = ok[:, c]
                for k in (0, 1):
                    self.hist[k, c] += torch.bincount(q[:, c][m & (tt[:, c] == bool(k))], minlength=self.BINS).numpy()
            pred = y > 0.5
        pred, tt = pred & ok, tt & ok
        i, s = (pred & tt).sum((2, 3)).double(), (pred.sum((2, 3)) + tt.sum((2, 3))).double()
        d = torch.where(s > 0, 2 * i / s.clamp_min(1), 1.0)  # both empty: a true negative scores 1
        self.per_image += list(zip(batch["id"], d.mean(1).tolist()))

    def compute(self):
        m, cal = {}, {}
        if self.mode == "multiclass":
            tp = np.diag(self.cm)[1:].astype(float)
            fp, fn = self.cm.sum(0)[1:] - tp, self.cm.sum(1)[1:] - tp
            has = (tp + fn) > 0
            dice, iou = 2 * tp / (2 * tp + fp + fn + EPS), tp / (tp + fp + fn + EPS)
            prec, rec = tp / (tp + fp + EPS), tp / (tp + fn + EPS)
        else:
            tp_all = self.hist[1][:, ::-1].cumsum(1)[:, ::-1].astype(float)
            fp_all = self.hist[0][:, ::-1].cumsum(1)[:, ::-1].astype(float)
            fn_all = self.hist[1].sum(1, keepdims=True) - tp_all
            b2 = self.beta**2
            f = (1 + b2) * tp_all / ((1 + b2) * tp_all + b2 * fn_all + fp_all + EPS)
            lo, hi = int(0.05 * self.BINS), int(0.95 * self.BINS)
            has = self.hist[1].sum(1) > 0
            best = np.where(has, lo + f[:, lo:hi].argmax(1), self.BINS // 2)
            if self.fixed:
                best = np.clip(np.round(np.array(self.fixed) * self.BINS).astype(int), 0, self.BINS - 1)
            r = np.arange(len(best))
            tp, fp, fn = tp_all[r, best], fp_all[r, best], fn_all[r, best]
            h = self.BINS // 2
            d05 = 2 * tp_all[:, h] / (2 * tp_all[:, h] + fp_all[:, h] + fn_all[:, h] + EPS)
            m["dice@0.5"] = float(d05[has].mean()) if has.any() else 0.0
            dice, iou = 2 * tp / (2 * tp + fp + fn + EPS), tp / (tp + fp + fn + EPS)
            prec, rec = tp / (tp + fp + EPS), tp / (tp + fn + EPS)
            cal["thresholds"] = [round(float(x) / self.BINS, 3) for x in best]
        pick = has if has.any() else np.ones_like(has)
        m.update(
            dice=float(dice[pick].mean()),
            iou=float(iou[pick].mean()),
            precision=float(prec[pick].mean()),
            recall=float(rec[pick].mean()),
            dice_per_image=float(np.mean([d for _, d in self.per_image] or [0])),
        )
        for c, name in enumerate(self.classes):
            m[f"dice/{name}"] = float(dice[c]) if has[c] else float("nan")
        return m, cal, self.per_image


class ClsMeter:
    def __init__(self, cfg, fixed=None):
        self.fixed = fixed
        self.mode, self.classes, self.beta = cfg["mode"], cfg["classes"], cfg.get("threshold_beta", 1.0)
        self.p, self.y, self.ids = [], [], []

    def update(self, out, batch):
        self.p.append(torch.as_tensor(out[0]).float().cpu().numpy())
        self.y.append(batch["label"].cpu().numpy())
        self.ids += batch["id"]

    @staticmethod
    def _ece(conf, ok, bins=15):
        e, edges = 0.0, np.linspace(0, 1, bins + 1)
        for a, b in zip(edges[:-1], edges[1:]):
            m = (conf > a) & (conf <= b)
            if m.any():
                e += m.mean() * abs(conf[m].mean() - ok[m].mean())
        return float(e)

    def compute(self):
        from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, precision_recall_curve, roc_auc_score

        p, y, m, cal = np.concatenate(self.p), np.concatenate(self.y), {}, {}
        if self.mode == "multiclass":
            pred, lp = p.argmax(1), np.log(p + 1e-12)

            def temp(T):
                z = lp / T
                z = np.exp(z - z.max(1, keepdims=True))
                return z / z.sum(1, keepdims=True)

            Ts = np.exp(np.linspace(np.log(0.25), np.log(5), 60))
            nll = [-np.log(temp(T)[np.arange(len(y)), y] + 1e-12).mean() for T in Ts]
            T = float(Ts[int(np.argmin(nll))])
            q = temp(T)
            m.update(
                macro_f1=f1_score(y, pred, average="macro", zero_division=0),
                balanced_acc=balanced_accuracy_score(y, pred),
                acc=float((pred == y).mean()),
                ece=self._ece(p.max(1), pred == y),
                ece_calibrated=self._ece(q.max(1), pred == y),
            )
            for c, f in enumerate(f1_score(y, pred, average=None, labels=range(len(self.classes)), zero_division=0)):
                m[f"f1/{self.classes[c]}"] = float(f)
            cal["temperature"] = round(T, 4)
            per = list(zip(self.ids, p[np.arange(len(y)), y].tolist()))
        else:
            Y = (y[:, None] if y.ndim == 1 else y) > 0.5
            thr, f1s, aps, aucs = [], [], [], []
            b2 = self.beta**2
            for c in range(Y.shape[1]):
                if Y[:, c].all() or not Y[:, c].any():
                    thr.append(0.5)
                    continue
                pr, rc, t = precision_recall_curve(Y[:, c], p[:, c])
                f = (1 + b2) * pr * rc / (b2 * pr + rc + EPS)
                thr.append(self.fixed[c] if self.fixed else float(np.clip(t[min(int(f[:-1].argmax()), len(t) - 1)], 0.02, 0.98)))
                f1s.append(f1_score(Y[:, c], p[:, c] >= thr[-1]))
                aps.append(average_precision_score(Y[:, c], p[:, c]))
                aucs.append(roc_auc_score(Y[:, c], p[:, c]))
                m[f"f1/{self.classes[c]}"] = float(f1s[-1])
            m = dict(macro_f1=float(np.mean(f1s or [0])), map=float(np.mean(aps or [0])), auroc=float(np.mean(aucs or [0])), **m)
            cal["thresholds"] = [round(t, 4) for t in thr]
            per = list(zip(self.ids, (1 - np.abs(p - Y).max(1)).tolist()))
        return {k: float(v) for k, v in m.items()}, cal, per


class DetMeter:
    """COCO mAP (pycocotools) + the per-class score threshold that maximizes F1. Boxes are in model-input pixels."""

    def __init__(self, cfg, fixed=None):
        self.classes = cfg["classes"]
        self.gt, self.dt, self.ids = [], [], []

    def update(self, out, batch):
        b, s, l = (torch.as_tensor(o).cpu().numpy() for o in out)
        for i, iid in enumerate(batch["id"]):
            self.ids.append(iid)
            for box, lab in zip(batch["gt_boxes"][i].numpy(), batch["gt_labels"][i].numpy()):
                w, h = float(box[2] - box[0]), float(box[3] - box[1])
                self.gt.append(
                    dict(
                        id=len(self.gt) + 1,
                        image_id=iid,
                        category_id=int(lab) + 1,
                        iscrowd=0,
                        area=w * h,
                        bbox=[float(box[0]), float(box[1]), w, h],
                    )
                )
            for box, sc, lab in zip(b[i], s[i], l[i]):
                if sc > 0.01:
                    self.dt.append(
                        dict(
                            image_id=iid,
                            category_id=int(lab) + 1,
                            score=float(sc),
                            bbox=[float(box[0]), float(box[1]), float(box[2] - box[0]), float(box[3] - box[1])],
                        )
                    )

    def compute(self):
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        m, cal = dict(map=0.0, ap50=0.0, ap75=0.0, ap_small=float("nan"), recall100=0.0), {"thresholds": [0.3] * len(self.classes)}
        if self.gt and self.dt:
            with contextlib.redirect_stdout(_io.StringIO()):
                g = COCO()
                g.dataset = dict(
                    info={},
                    images=[dict(id=i) for i in self.ids],
                    annotations=self.gt,
                    categories=[dict(id=i + 1, name=c) for i, c in enumerate(self.classes)],
                )
                g.createIndex()
                e = COCOeval(g, g.loadRes(self.dt), "bbox")
                e.evaluate(), e.accumulate(), e.summarize()
            m = dict(
                map=e.stats[0],
                ap50=e.stats[1],
                ap75=e.stats[2],
                ap_small=e.stats[3] if e.stats[3] >= 0 else float("nan"),
                recall100=e.stats[8],
            )
            pr, sc, rc = e.eval["precision"][0, :, :, 0, 2], e.eval["scores"][0, :, :, 0, 2], e.params.recThrs
            thr, f1s = [], []
            for j, name in enumerate(self.classes):
                if pr[0, j] < 0:
                    thr.append(0.3)
                    continue
                f = 2 * pr[:, j] * rc / (pr[:, j] + rc + EPS)
                k = int(f.argmax())
                thr.append(float(np.clip(sc[k, j], 0.05, 0.95)))
                f1s.append(f[k])
                m[f"ap50/{name}"] = float(pr[:, j].mean())
            m["f1@best"], cal["thresholds"] = float(np.mean(f1s or [0])), [round(t, 3) for t in thr]
        n_gt, n_dt = {}, {}
        for a in self.gt:
            n_gt[a["image_id"]] = n_gt.get(a["image_id"], 0) + 1
        for a in self.dt:
            if a["score"] >= cal["thresholds"][a["category_id"] - 1]:
                n_dt[a["image_id"]] = n_dt.get(a["image_id"], 0) + 1
        per = [(i, -abs(n_gt.get(i, 0) - n_dt.get(i, 0))) for i in self.ids]  # counting error: a quick way to surface bad images
        return {k: float(v) for k, v in m.items()}, cal, per


class KptMeter:
    """PCK (error < ratio x object scale) and NME. scale = sqrt(box area)."""

    def __init__(self, cfg, fixed=None):
        self.names, self.e, self.v, self.ids = cfg["keypoint_names"], [], [], []

    def update(self, out, batch):
        k = torch.as_tensor(out[0]).float().cpu()
        self.e.append(((k[..., :2] - batch["kpts"].cpu()).norm(dim=-1) / batch["scale"].cpu()[:, None]).numpy())
        self.v.append(batch["vis"].cpu().numpy() > 0)
        self.ids += batch["id"]

    def compute(self):
        e, v = np.concatenate(self.e), np.concatenate(self.v)
        m = (
            {"pck@0.05": float((e[v] < 0.05).mean()), "pck@0.1": float((e[v] < 0.1).mean()), "nme": float(e[v].mean())}
            if v.any()
            else {"pck@0.05": 0.0, "pck@0.1": 0.0, "nme": 9.0}
        )
        for j, n in enumerate(self.names):
            m[f"nme/{n}"] = float(e[:, j][v[:, j]].mean()) if v[:, j].any() else float("nan")
        per = [(i, -float(e[r][v[r]].mean()) if v[r].any() else 0.0) for r, i in enumerate(self.ids)]
        return m, {}, per


METERS = {"segmentation": SegMeter, "classification": ClsMeter, "detection": DetMeter, "keypoints": KptMeter}
PRIMARY = {"segmentation": "dice", "classification": "macro_f1", "detection": "map", "keypoints": "pck@0.05"}


def evaluate(predict, loader, cfg, fixed=None):
    """predict(uint8 NCHW tensor) -> Deploy output. fixed: thresholds chosen on val (never re-tuned on test)."""
    meter = METERS[cfg["task"]](cfg, fixed)
    for batch in loader:
        meter.update(predict(batch["image"]), batch)
    return meter.compute()
