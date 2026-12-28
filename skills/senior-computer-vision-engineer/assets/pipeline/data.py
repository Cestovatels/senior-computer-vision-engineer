"""manifest.jsonl -> tensors. Images leave as uint8 RGB; normalization lives INSIDE the model (on GPU, baked into the export)."""

from __future__ import annotations

import math
import random
from collections import Counter

import cv2
import io_utils as io
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

cv2.setNumThreads(0)  # do not fight the DataLoader workers
LIST_KEYS = {"gt_boxes", "gt_labels", "id"}


# ---------------------------------------------------------------- split
def _strat_label(row, task, freq):
    """Reduce a row to one label: the RAREST class in the image, so rare classes reach every fold."""
    if task == "classification":
        labs = row["label"] if isinstance(row["label"], list) else [row["label"]]
    elif task == "detection":
        labs = row.get("box_labels", [])
    elif task == "segmentation":
        labs = row.get("present", [])
    else:
        labs = [0]
    return min(set(labs), key=lambda c: (freq[c], c)) if labs else -1


def make_split(rows, cfg):
    """Return (train, val, test) rows. Honors an existing split, otherwise grouped + stratified k-fold."""
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

    d, task = cfg["data"], cfg["task"]
    keep = d.get("use_existing_split", True)
    test = [r for r in rows if keep and r.get("split") == "test"]
    rest = [r for r in rows if not (keep and r.get("split") == "test")]
    if keep and any(r.get("split") == "val" for r in rest):
        return [r for r in rest if r["split"] != "val"], [r for r in rest if r["split"] == "val"], test
    freq = Counter()
    for r in rest:
        l = r.get("label", r.get("box_labels", r.get("present", [])))
        freq.update(set(l) if isinstance(l, list) else [l])
    y = np.array([_strat_label(r, task, freq) for r in rest])
    groups = np.array([str(r.get("group", i)) for i, r in enumerate(rest)])
    k = min(d.get("n_folds", 5), len(set(groups)))
    if k < 2:
        raise ValueError("Only one group found: a grouped split is impossible. Check --group-regex.")
    grouped = len(set(groups)) < len(rest)
    cls = StratifiedGroupKFold if grouped else StratifiedKFold
    if not grouped:  # StratifiedKFold fails on classes with fewer than n_splits samples -> merge the rare ones
        cnt = Counter(y.tolist())
        y = np.array([v if cnt[v] >= k else -2 for v in y])
        if Counter(y.tolist())[-2] < k:
            y[y == -2] = max(cnt, key=cnt.get)
    folds = list(cls(k, shuffle=True, random_state=cfg.get("seed", 42)).split(np.zeros(len(rest)), y, groups if grouped else None))
    val_i, hold = set(folds[d.get("fold", 0) % k][1].tolist()), set()
    if d.get("test_fold") is not None and not test and k > 2:
        hold = set(folds[d["test_fold"] % k][1].tolist())
        if d["test_fold"] % k == d.get("fold", 0) % k:
            raise ValueError("fold and test_fold must differ")
        test = [rest[i] for i in sorted(hold)]
    train = [r for i, r in enumerate(rest) if i not in val_i and i not in hold]
    val = [rest[i] for i in sorted(val_i)]
    leak = {str(r.get("group")) for r in train if "group" in r} & {str(r.get("group")) for r in val + test if "group" in r}
    assert not leak, f"Leakage: {len(leak)} groups appear in more than one split"
    return train, val, test


# ---------------------------------------------------------------- augmentation
def aug_matrix(W, H, a, rng):
    """Scale/rotate/shift/flip around the output center. One warp = one interpolation loss."""
    s = math.exp(rng.uniform(math.log(a.get("scale", [1, 1])[0]), math.log(a.get("scale", [1, 1])[1])))
    rot = rng.uniform(-1, 1) * a.get("rotate", 0) + (90 * rng.randrange(4) if a.get("rot90") else 0)
    fx = -1 if a.get("hflip") and rng.random() < 0.5 else 1
    fy = -1 if a.get("vflip") and rng.random() < 0.5 else 1
    t = a.get("translate", 0)
    tx, ty = rng.uniform(-t, t) * W, rng.uniform(-t, t) * H
    M = io.T(W / 2 + tx, H / 2 + ty) @ io.R(rot) @ io.S(s * fx, s * fy) @ io.T(-W / 2, -H / 2)
    return M, fx * fy < 0


def photometric(img, a, rng):
    c = a.get("color", 0)
    if c:
        gain, bias, gamma = 1 + rng.uniform(-c, c), rng.uniform(-c, c) * 128, math.exp(rng.uniform(-c, c))
        x = np.arange(256, dtype=np.float32) / 255
        lut = np.clip((x**gamma * 255 - 127.5) * gain + 127.5 + bias, 0, 255).astype(np.uint8)
        img = cv2.LUT(img, lut)
        if rng.random() < 0.5:  # saturation
            g = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
            k = 1 + rng.uniform(-c, c)
            img = cv2.addWeighted(img, k, g, 1 - k, 0)
    if rng.random() < a.get("blur", 0):
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.4, 1.6))
    if rng.random() < a.get("noise", 0):
        n = np.random.default_rng(rng.randrange(2**31)).normal(0, rng.uniform(2, 12), img.shape).astype(np.float32)
        img = np.clip(img + n, 0, 255).astype(np.uint8)
    if rng.random() < a.get("jpeg", 0):
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(40, 90)])[1], 1)
    if rng.random() < a.get("cutout", 0):
        h, w = img.shape[:2]
        ch, cw = rng.randint(h // 16, h // 5), rng.randint(w // 16, w // 5)
        y, x = rng.randint(0, h - ch), rng.randint(0, w - cw)
        img[y : y + ch, x : x + cw] = 114
    return img


# ---------------------------------------------------------------- extra loss targets (computed on CPU, cheap)
def seg_extras(mask, n, need):
    """mask: HxWxC {0,1} foreground layers. Builds only the maps that the configured losses need."""
    out = {}
    if "skeleton" in need:  # Skeleton Recall: skeleton dilated to 3 px
        from skimage.morphology import skeletonize

        sk = np.stack(
            [cv2.dilate(skeletonize(mask[..., c] > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) * mask[..., c] for c in range(n)]
        )
        out["skeleton"] = torch.from_numpy(sk)
    if "regions" in need:  # CC-Dice: every pixel belongs to its nearest component (Voronoi)
        reg = np.zeros((n, *mask.shape[:2]), np.int32)
        for c in range(n):
            fg = (mask[..., c] > 0).astype(np.uint8)
            if fg.any():
                _, reg[c] = cv2.distanceTransformWithLabels(1 - fg, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_CCOMP)
        out["regions"] = torch.from_numpy(reg)
    if "sdm" in need:  # Boundary loss: signed distance map (outside +, inside -) in [-1, 1]
        sdm = np.zeros((n, *mask.shape[:2]), np.float32)
        for c in range(n):
            fg = (mask[..., c] > 0).astype(np.uint8)
            if fg.any() and not fg.all():
                d_out, d_in = cv2.distanceTransform(1 - fg, cv2.DIST_L2, 5), cv2.distanceTransform(fg, cv2.DIST_L2, 5)
                sdm[c] = d_out / max(d_out.max(), 1) - d_in / max(d_in.max(), 1)
        out["sdm"] = torch.from_numpy(sdm)
    return out


def det_targets(boxes, labels, C, H, W, stride):
    """TTFNet style: elliptical Gaussian center map + region-weighted box target. Every object has total weight 1."""
    h, w = H // stride, W // stride
    hm = np.zeros((C, h, w), np.float32)
    bt, bw, best = np.zeros((4, h, w), np.float32), np.zeros((h, w), np.float32), np.full((h, w), 1e12, np.float32)
    ys, xs = np.mgrid[:h, :w].astype(np.float32)
    order = np.argsort([-(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]) if len(boxes) else []
    for i in order:
        x1, y1, x2, y2 = boxes[i] / stride
        cx, cy = min(int((x1 + x2) / 2), w - 1), min(int((y1 + y2) / 2), h - 1)
        sx, sy = max((x2 - x1) * 0.54 / 6, 0.35), max((y2 - y1) * 0.54 / 6, 0.35)
        rx, ry = int(3 * sx) + 1, int(3 * sy) + 1
        sl = np.s_[max(cy - ry, 0) : cy + ry + 1, max(cx - rx, 0) : cx + rx + 1]
        g = np.exp(-((xs[sl] - cx) ** 2 / (2 * sx * sx) + (ys[sl] - cy) ** 2 / (2 * sy * sy)))
        hm[labels[i]][sl] = np.maximum(hm[labels[i]][sl], g)
        area = (x2 - x1) * (y2 - y1)
        inside = (xs[sl] + 0.5 > x1) & (xs[sl] + 0.5 < x2) & (ys[sl] + 0.5 > y1) & (ys[sl] + 0.5 < y2)
        inside |= (xs[sl] == cx) & (ys[sl] == cy)
        m = inside & (g > 0.1) & (area < best[sl])
        best[sl][m] = area
        bt[(slice(None), *sl)][:, m] = boxes[i][:, None]
        bw[sl][m] = (g / max((g * (inside & (g > 0.1))).sum(), 1e-6))[m]
    return hm, bt, bw


class CVDataset(Dataset):
    def __init__(self, rows, cfg, meta, train: bool, need=()):
        self.cfg, self.meta, self.train, self.need = cfg, meta, train, set(need)
        self.task, self.mode, self.n = cfg["task"], cfg["mode"], len(cfg["classes"])
        d = cfg["data"]
        self.H, self.W = d["size"]
        self.resize = d.get("resize", "letterbox")
        self.aug = d.get("aug", {}) if train else {}
        self.items = []
        for i, r in enumerate(rows):
            if self.task == "keypoints" and d.get("crop", True) and r.get("boxes"):
                self.items += [(i, j) for j in range(len(r["keypoints"]))]  # one crop per instance
            elif self.resize == "tile" and not train:
                self.items += [(i, t) for t in io.tile_grid(r["h"], r["w"], self.H, self.W, 0.0)]
            else:
                self.items.append((i, None))
        self.rows = rows
        self.epoch_seed = 0

    def __len__(self):
        return len(self.items)

    def row_of(self, idx):
        return self.rows[self.items[idx][0]]

    def __getitem__(self, idx):
        ri, sub = self.items[idx]
        row, W, H = self.rows[ri], self.W, self.H
        rng = random.Random(random.getrandbits(48)) if self.train else random.Random(idx)
        img = io.read_image(row["image"])
        h, w = img.shape[:2]
        mask = io.load_mask({**row, "h": h, "w": w}, self.meta) if self.task == "segmentation" else None
        # 1) base matrix
        if self.task == "keypoints" and sub is not None:
            M = io.crop_matrix(row["boxes"][sub], W, H, self.cfg["data"].get("crop_pad", 1.25))
        elif self.resize == "tile":
            y, x = sub if sub is not None else self._pick_tile(mask, row, h, w, rng)
            M = io.T(-x, -y)
        else:
            M = io.fit_matrix(w, h, W, H, self.resize)
        # 2) augmentation
        mirrored = False
        if self.train and self.aug:
            A, mirrored = aug_matrix(W, H, self.aug, rng)
            M = A @ M
        img = io.warp_image(img, M, W, H)
        if self.train and self.aug:
            img = photometric(img, self.aug, rng)
        out = {"image": torch.from_numpy(img.transpose(2, 0, 1).copy()), "id": idx}
        return getattr(self, "_" + self.task)(out, row, sub, mask, M, mirrored)

    def _pick_tile(self, mask, row, h, w, rng):
        """With some probability pick a tile that contains foreground, so rare classes show up in batches."""
        H, W = self.H, self.W
        cy, cx = rng.uniform(0, h), rng.uniform(0, w)
        if rng.random() < self.cfg["data"].get("tile_fg_prob", 0.5):
            if mask is not None:
                fg = mask.any(-1) if mask.ndim == 3 else (mask > 0) & (mask != io.IGNORE)
                pts = np.flatnonzero(fg)
                if len(pts):
                    cy, cx = divmod(int(pts[rng.randrange(len(pts))]), w)
            elif row.get("boxes"):
                b = row["boxes"][rng.randrange(len(row["boxes"]))]
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        y = min(max(cy - H * rng.uniform(0.25, 0.75), min(0, h - H)), max(0, h - H))
        x = min(max(cx - W * rng.uniform(0.25, 0.75), min(0, w - W)), max(0, w - W))
        return round(y), round(x)

    def _segmentation(self, out, row, sub, mask, M, mirrored):
        m = io.warp_mask(mask, M, self.W, self.H)
        layers = m if m.ndim == 3 else np.stack([m == c + 1 for c in range(self.n)], -1).astype(np.uint8)
        out["mask"] = torch.from_numpy(m.transpose(2, 0, 1).copy() if m.ndim == 3 else m.astype(np.int64))
        out["present"] = torch.from_numpy(layers.any((0, 1)).astype(np.float32))
        out.update(seg_extras(layers, self.n, self.need))
        return out

    def _classification(self, out, row, sub, mask, M, mirrored):
        if self.mode == "multilabel":
            y = torch.zeros(self.n)
            y[row["label"]] = 1
        else:
            y = torch.tensor(row["label"])
        out["label"] = y
        return out

    def _detection(self, out, row, sub, mask, M, mirrored):
        b0, lab = np.asarray(row["boxes"], np.float32).reshape(-1, 4), np.asarray(row["box_labels"], np.int64)
        b = io.warp_boxes(b0, M)
        full = np.maximum((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), 1e-6)
        b[:, 0::2], b[:, 1::2] = b[:, 0::2].clip(0, self.W), b[:, 1::2].clip(0, self.H)
        wh = b[:, 2:] - b[:, :2]
        keep = (wh.prod(1) / full > 0.25) & (wh.min(1) >= 1.5)
        b, lab = b[keep], lab[keep]
        hm, bt, bw = det_targets(b, lab, self.n, self.H, self.W, 4)
        out.update(
            heatmap=torch.from_numpy(hm),
            box_t=torch.from_numpy(bt),
            box_w=torch.from_numpy(bw),
            gt_boxes=torch.from_numpy(b),
            gt_labels=torch.from_numpy(lab),
        )
        return out

    def _keypoints(self, out, row, sub, mask, M, mirrored):
        k = np.asarray(row["keypoints"][sub or 0], np.float32).reshape(-1, 3)
        pts, v = io.warp_points(k[:, :2], M), k[:, 2].copy()
        if mirrored:
            for a, b in self.cfg.get("flip_pairs", []):  # mirroring swaps the left <-> right channels
                pts[[a, b]], v[[a, b]] = pts[[b, a]], v[[b, a]]
        v[(pts < 0).any(1) | (pts[:, 0] >= self.W) | (pts[:, 1] >= self.H)] = 0
        box = io.warp_boxes([row["boxes"][sub or 0]], M)[0] if row.get("boxes") else [0, 0, self.W, self.H]
        out.update(
            kpts=torch.from_numpy(pts),
            vis=torch.from_numpy((v > 0).astype(np.float32)),
            scale=torch.tensor(math.sqrt(max((box[2] - box[0]) * (box[3] - box[1]), 1.0)), dtype=torch.float32),
        )
        return out


def collate(batch):
    out = {}
    for k in batch[0]:
        v = [b[k] for b in batch]
        out[k] = v if k in LIST_KEYS else torch.stack(v)
    return out


def _seed_worker(_):
    s = torch.initial_seed() % 2**32
    random.seed(s)
    np.random.seed(s)


def make_loader(ds, cfg, train):
    t, workers = cfg["train"], cfg["data"].get("workers", 4)
    sampler = None
    if train and cfg["data"].get("oversample") and cfg["task"] in ("segmentation", "classification", "detection"):
        freq, labs = Counter(), []
        for i, _ in ds.items:
            r = ds.rows[i]
            l = r.get("label", r.get("box_labels", r.get("present", [])))
            l = sorted(set(l)) if isinstance(l, list) else [l]
            labs.append(l)
            freq.update(l or [-1])
        w = [max((1 / freq[c]) ** 0.5 for c in (l or [-1])) for l in labs]  # square root: full balancing causes memorization
        sampler = WeightedRandomSampler(w, len(w))
    return DataLoader(
        ds,
        t["batch_size"] if train else t.get("val_batch_size", t["batch_size"]),
        shuffle=train and sampler is None,
        sampler=sampler,
        num_workers=workers,
        collate_fn=collate,
        pin_memory=torch.cuda.is_available(),
        drop_last=train and len(ds) > t["batch_size"],
        worker_init_fn=_seed_worker,
        persistent_workers=workers > 0,
    )
