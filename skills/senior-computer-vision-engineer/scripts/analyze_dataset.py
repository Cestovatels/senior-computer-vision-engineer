#!/usr/bin/env python3
"""Scan a dataset, detect its format, convert it to one manifest and extract the statistics that drive model choice.

    python analyze_dataset.py DATA_DIR --out runs/analysis
          [--task segmentation|classification|detection|keypoints|instance]   when the format is ambiguous
          [--group-regex '(patient\\d+)']   keep frames of one patient/scene/camera/video together
     [--class-names a,b,c] [--max-pixel-images 2000]

Recognized formats: COCO JSON, YOLO txt (det/seg/pose), mask folders (index, binary, color, one folder per class),
Pascal VOC XML, CSV labels, class folders.
Output: manifest.jsonl, dataset.json, report.json, report.md, overview.jpg
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "assets" / "pipeline"))
import io_utils as io  # noqa: E402

warnings.filterwarnings("ignore")
Image.MAX_IMAGE_PIXELS = None
# Folder and column names are matched in English and Turkish.
SPLITS = {
    "train": "train",
    "training": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "dev": "val",
    "test": "test",
    "testing": "test",
}
MASK_DIR = re.compile(r"^(masks?|labels?|annotations?|gt|ground_?truths?|segmentations?|seg|targets?|maskeler?|etiketler?)(_?png)?$", re.I)
IMG_DIR = re.compile(r"^(images?|imgs?|inputs?|jpegimages|rgb|photos?|goruntuler?|x)$", re.I)
SUFFIX = re.compile(r"[_\-. ]?(masks?|seg(mentation)?|gt|labels?|annotation|labelids)$", re.I)


def split_of(p: Path, root: Path):
    for part in p.relative_to(root).parts[:-1]:
        key = re.sub(r"[^a-z]", "", part.lower())
        for k, v in SPLITS.items():
            if key == k or (key.startswith(k) and key[len(k) :] in ("images", "image", "img", "set", "data", "masks", "labels")):
                return v
    return None


# ================================================================ readers -> (rows, meta)
def load_coco(root, files):
    cats, rows = {}, []
    docs = [(f, json.load(open(f, encoding="utf-8"))) for f in files]
    for _, d in docs:
        for c in d["categories"]:
            cats[c["id"]] = c
    used = {a["category_id"] for _, d in docs for a in d["annotations"]}
    ids = [i for i in sorted(cats) if i in used] or sorted(cats)
    idx = {c: i for i, c in enumerate(ids)}
    by_name = defaultdict(list)
    for p in io.list_images(root):
        by_name[p.name].append(p)
    kp, missing = None, 0
    for f, d in docs:
        fs = split_of(f, root) or next((v for k, v in SPLITS.items() if re.search(rf"(^|[^a-z]){k}", f.stem.lower())), None)
        anns = defaultdict(list)
        for an in d["annotations"]:
            anns[an["image_id"]].append(an)
        for im in d["images"]:
            fn = im["file_name"]
            c = [q for q in (f.parent / fn, root / fn, f.parent / "images" / fn, f.parent.parent / "images" / fn) if q.is_file()]
            same = by_name.get(Path(fn).name, [])
            p = c[0] if c else next((q for q in same if fs and split_of(q, root) == fs), same[0] if same else None)
            if p is None:
                missing += 1
                continue
            r = dict(image=str(p), split=fs or split_of(p, root), boxes=[], box_labels=[], segments=[], keypoints=[])
            for an in anns[im["id"]]:
                if an.get("iscrowd") or an["category_id"] not in idx:
                    continue
                cls = idx[an["category_id"]]
                x, y, w, h = an.get("bbox") or [0, 0, 0, 0]
                r["boxes"].append([x, y, x + w, y + h]), r["box_labels"].append(cls)
                s = an.get("segmentation")
                seg = {"cls": cls, "area": an.get("area", w * h)}
                seg.update({"rle": s} if isinstance(s, dict) else {"poly": s or []})
                r["segments"].append(seg)
                if an.get("keypoints"):
                    k = np.array(an["keypoints"], float).reshape(-1, 3)
                    r["keypoints"].append(k.tolist())
                    kp = kp or cats[an["category_id"]].get("keypoints") or [f"kp{i}" for i in range(len(k))]
            rows.append(r)
    has_seg = sum(bool(s.get("rle") or s.get("poly")) for r in rows for s in r["segments"]) > 0.5 * max(
        1, sum(len(r["boxes"]) for r in rows)
    )
    task = "keypoints" if kp else "segmentation" if has_seg else "detection"
    return rows, dict(
        format="coco", task=task, classes=[cats[i]["name"] for i in ids], keypoint_names=kp, missing=missing, has_polygons=has_seg
    )


def load_yolo(root, txts, yamls):
    import yaml

    names, kshape, flip = None, None, None
    for y in yamls:
        d = yaml.safe_load(open(y, encoding="utf-8"))
        if isinstance(d, dict) and "names" in d:
            names = [v for _, v in sorted(d["names"].items())] if isinstance(d["names"], dict) else d["names"]
            kshape, flip = d.get("kpt_shape"), d.get("flip_idx")
    tx = {}
    for t in txts:
        tx[(t.stem, split_of(t, root))] = t
    rows, mx, poly = [], -1, 0
    for p in io.list_images(root):
        t = tx.get((p.stem, split_of(p, root))) or tx.get((p.stem, None))
        r = dict(image=str(p), split=split_of(p, root), boxes=[], box_labels=[], segments=[], keypoints=[], _norm=True)
        r["unlabeled"] = t is None
        for line in open(t, encoding="utf-8").read().splitlines() if t else []:
            v = [float(q) for q in line.split()]
            if len(v) < 5:
                continue
            c = int(v[0])
            mx = max(mx, c)
            if kshape and len(v) == 5 + kshape[0] * kshape[1]:
                k = np.array(v[5:]).reshape(kshape)
                k = np.concatenate([k, np.full((len(k), 1), 2.0)], 1) if kshape[1] == 2 else k
                r["keypoints"].append(k.tolist())
                b = v[1:5]
            elif len(v) == 5:
                b = v[1:5]
            else:
                q = np.array(v[1:]).reshape(-1, 2)
                poly += 1
                lo, hi = q.min(0), q.max(0)
                b = [*(lo + hi) / 2, *(hi - lo)]
                r["segments"].append({"cls": c, "poly": [q.flatten().tolist()]})
            r["boxes"].append([b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2]), r["box_labels"].append(c)
        rows.append(r)
    names = names or [f"class{i}" for i in range(mx + 1)]
    task = "keypoints" if kshape else "segmentation" if poly else "detection"
    m = dict(
        format="yolo", task=task, classes=[str(n) for n in names], keypoint_names=[f"kp{i}" for i in range(kshape[0])] if kshape else None
    )
    if flip:
        m["flip_pairs"] = [[i, j] for i, j in enumerate(flip) if i < j]
    return rows, m


def load_voc(root, xmls):
    import xml.etree.ElementTree as ET

    by, rows, names = {p.stem: p for p in io.list_images(root)}, [], []
    for x in xmls:
        t = ET.parse(x).getroot()
        p = by.get(x.stem) or by.get(Path(t.findtext("filename") or "").stem)
        if p is None:
            continue
        r = dict(image=str(p), split=split_of(p, root), boxes=[], box_labels=[])
        for o in t.iter("object"):
            n, b = o.findtext("name"), o.find("bndbox")
            if n not in names:
                names.append(n)
            r["boxes"].append([float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]), r["box_labels"].append(n)
        rows.append(r)
    names.sort()
    for r in rows:
        r["box_labels"] = [names.index(n) for n in r["box_labels"]]
    return rows, dict(format="voc", task="detection", classes=names)


def load_masks(root, imgs, class_names):
    """Mask folder or files with a '_mask' suffix. The value encoding is inferred from a sample."""

    def is_mask(p):
        parts = p.relative_to(root).parts[:-1]
        return any(MASK_DIR.match(x) for x in parts) or bool(SUFFIX.search(p.stem))

    masks, images = [p for p in imgs if is_mask(p)], [p for p in imgs if not is_mask(p)]
    if not masks or not images:
        return None
    key = lambda p: SUFFIX.sub("", p.stem).lower()  # noqa: E731
    # masks/<class>/x.png
    sub = defaultdict(set)
    for p in masks:
        parts = p.relative_to(root).parts[:-1]
        i = max((i for i, x in enumerate(parts) if MASK_DIR.match(x)), default=None)
        if i is not None and i + 1 < len(parts) and parts[i + 1].lower() not in SPLITS:
            sub[parts[i + 1]].add(key(p))
    stems = [k for v in sub.values() for k in v]
    if len(sub) > 1 and len(stems) > len(set(stems)):
        names = sorted(sub)
        by = defaultdict(dict)
        for p in masks:
            c = next((x for x in p.relative_to(root).parts[:-1] if x in sub), None)
            if c:
                by[(key(p), split_of(p, root))][names.index(c)] = str(p)
        rows = [dict(image=str(p), split=split_of(p, root), masks=by.get((key(p), split_of(p, root)), {})) for p in images]
        return rows, dict(format="mask_per_class", task="segmentation", classes=names, mask_encoding={"type": "per_class"})
    by = {(key(p), split_of(p, root)): p for p in masks}
    rows = [
        dict(image=str(p), split=split_of(p, root), mask=str(q) if (q := by.get((key(p), split_of(p, root)))) else None) for p in images
    ]
    n_missing = sum(r["mask"] is None for r in rows)
    if n_missing == len(rows):
        return None
    vals, color, scan = Counter(), False, [r["mask"] for r in rows if r["mask"]]
    for f in random.Random(0).sample(scan, min(400, len(scan))):
        a = io.read_mask_raw(f)
        color |= a.ndim == 3
        u, c = np.unique(io.color_key(a) if a.ndim == 3 else a, return_counts=True)
        vals.update(dict(zip(u.tolist(), c.tolist())))
    keys, note = sorted(vals), None
    lossy = any(str(f).lower().endswith((".jpg", ".jpeg")) for f in scan[:20])
    if color:
        if len(keys) > 64:
            return rows, dict(
                format="mask_color",
                task="segmentation",
                classes=[],
                error=f"Masks contain {len(keys)} different colors; they may be lossy JPEGs or photos. Ask for the color table.",
            )
        bg = 0 if 0 in vals else max(vals, key=vals.get)
        fg = [k for k in keys if k != bg]
        enc = {"type": "color", "values": {str(bg): 0, **{str(k): i + 1 for i, k in enumerate(fg)}}}
        default = [f"rgb_{k >> 16}_{k >> 8 & 255}_{k & 255}" for k in fg]
    elif len(keys) > 2 and (lossy or (len(keys) > 40 and vals[keys[0]] + vals[keys[-1]] > 0.9 * sum(vals.values()))):
        enc, default = {"type": "index", "threshold": 127 if keys[-1] > 127 else keys[-1] / 2}, ["foreground"]
        note = "Binary masks contain intermediate grey values (JPEG/resize artefacts); thresholded."
    else:
        ign = [255] if 255 in keys and len(keys) > 2 and keys[-2] < 200 else []
        fg = [k for k in keys if k not in ign and k != 0]
        enc = {
            "type": "index",
            "values": {**({"0": 0} if 0 in keys else {}), **{str(k): i + 1 for i, k in enumerate(fg)}, **{str(k): 255 for k in ign}},
        }
        default = ["foreground"] if len(fg) == 1 else [f"class{k}" for k in fg]
        if 0 not in keys and fg:
            note = "Masks contain no 0 value: there may be no background class, verify the label definition."
    names = class_names or default
    return rows, dict(
        format="mask", task="segmentation", classes=names, mask_encoding=enc, missing_masks=n_missing, note=note, mask_lossy=lossy
    )


def load_csv(root, files):
    by = {}
    for p in io.list_images(root):
        by.setdefault(p.name, p), by.setdefault(p.stem, p), by.setdefault(p.relative_to(root).as_posix(), p)
    for f in files:
        with open(f, encoding="utf-8-sig", newline="") as h:
            head = h.read(4096)
            h.seek(0)
            try:
                dia = csv.Sniffer().sniff(head, ",;\t|")
            except csv.Error:
                dia = csv.excel
            recs = list(csv.DictReader(h, dialect=dia))
        if not recs:
            continue
        cols = list(recs[0])
        find = lambda pat: next((c for c in cols if c and re.fullmatch(pat, c.strip(), re.I)), None)  # noqa: E731
        ic = find(r"image|images|file|filename|file_?name|path|image_?(id|path|name)|img|id|dosya|goruntu") or next(
            (c for c in cols if sum(str(r[c]) in by or Path(str(r[c])).name in by for r in recs[:50]) > 25 * min(1, len(recs) / 50)), None
        )
        lc = find(r"label|labels|class|category|target|y|diagnosis|dx|etiket|sinif|tur")
        gc = find(r"group|patient(_?id)?|subject(_?id)?|scene|camera|site|video|hasta(_?id)?|lesion_?id|series(_?id)?")
        sc = find(r"split|set|fold_?name|subset")
        if ic is None:
            continue
        num = [c for c in cols if c not in (ic, lc, gc, sc) and {str(r[c]).strip() for r in recs} <= {"0", "1", "0.0", "1.0"}]
        rows = []
        if lc:
            multi = any("|" in str(r[lc]) or ";" in str(r[lc]) for r in recs)
            sp = lambda s: [x.strip() for x in re.split(r"[|;,]", str(s)) if x.strip()] if multi else [str(s).strip()]  # noqa: E731
            names = sorted({x for r in recs for x in sp(r[lc])}, key=lambda s: (not s.isdigit(), int(s) if s.isdigit() else 0, s))
        elif len(num) >= 2:
            names, multi = num, any(sum(float(r[c]) for c in num) != 1 for r in recs)
        else:
            continue
        for r in recs:
            v = str(r[ic]).strip()
            p = by.get(v) or by.get(Path(v).name) or by.get(Path(v).stem)
            if p is None:
                continue
            l = [names.index(x) for x in sp(r[lc])] if lc else [i for i, c in enumerate(num) if float(r[c]) == 1]
            row = dict(image=str(p), label=l if multi else l[0], split=SPLITS.get(str(r.get(sc)).lower()) if sc else split_of(p, root))
            if gc:
                row["group"] = str(r[gc])
            rows.append(row)
        if rows:
            return rows, dict(format="csv", task="classification", classes=names, multilabel=multi, group_source=gc)
    return None


def load_folders(root, imgs):
    by = defaultdict(list)
    for p in imgs:
        parts = [x for x in p.relative_to(root).parts[:-1] if x.lower() not in SPLITS and not IMG_DIR.match(x)]
        if parts:
            by[parts[-1]].append(p)
    if len(by) < 2:
        return None
    names = sorted(by)
    return [dict(image=str(p), label=i, split=split_of(p, root)) for i, n in enumerate(names) for p in by[n]], dict(
        format="folders", task="classification", classes=names
    )


def detect(root, class_names):
    js = [f for f in root.rglob("*.json") if f.stat().st_size < 2e9]
    coco = []
    for f in js:
        try:
            d = json.load(open(f, encoding="utf-8"))
            if isinstance(d, dict) and {"images", "annotations", "categories"} <= set(d):
                coco.append(f)
        except (ValueError, OSError):
            pass
    if coco:
        return load_coco(root, coco)
    imgs = io.list_images(root)
    if not imgs:
        sys.exit(f"ERROR: no images found under {root}")
    stems = {p.stem for p in imgs}
    txts = [t for t in root.rglob("*.txt") if t.stem in stems]
    if txts:
        return load_yolo(root, txts, [*root.rglob("*.yaml"), *root.rglob("*.yml")])
    xmls = [x for x in root.rglob("*.xml") if x.stem in stems]
    if xmls:
        return load_voc(root, xmls)
    csvs = sorted(root.rglob("*.csv"))
    return (
        load_masks(root, imgs, class_names)
        or (load_csv(root, csvs) if csvs else None)
        or load_folders(root, imgs)
        or sys.exit("ERROR: label format not recognized. Ask the user about the folder layout or write manifest.jsonl by hand.")
    )


# ================================================================ analysis
def pct(a, *q):
    return [round(float(x), 4) for x in np.percentile(a, q)] if len(a) else [None] * len(q)


def dhash(img, n=16):
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (n + 1, n), interpolation=cv2.INTER_AREA)
    return np.packbits((g[:, 1:] > g[:, :-1]).flatten())


def near_duplicates(H, thr=12):
    """256-bit dHash, Hamming<=thr -> union-find clusters."""
    n, par = len(H), list(range(len(H)))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    for s in range(0, n, 512):
        d = np.bitwise_count(H[s : s + 512, None] ^ H[None]).sum(-1)
        for i, j in zip(*np.nonzero(d <= thr)):
            if s + i < j:
                par[find(s + i)] = find(j)
    cl = defaultdict(list)
    for i in range(n):
        cl[find(i)].append(i)
    return [v for v in cl.values() if len(v) > 1]


def seg_stats(rows, meta, warn):
    n, px, tot, empty, ign, overlap, fgpx = len(meta["classes"]), None, 0, 0, 0, 0, 0
    px, present = np.zeros(n), np.zeros(n, int)
    comp, ratios, cnt, areas_var = [], [], [], []
    for r in rows:
        m = io.load_mask(r, meta)
        L = m if m.ndim == 3 else np.stack([m == c + 1 for c in range(n)], -1).astype(np.uint8)
        ign += int((m == 255).sum()) if m.ndim == 2 else 0
        s = L.sum((0, 1))
        px += s
        present += s > 0
        tot += r["h"] * r["w"]
        u = L.any(-1).sum()
        ratios.append(u / (r["h"] * r["w"]))
        empty += u == 0
        overlap += int((L.sum(-1) > 1).sum())
        fgpx += int(u)
        k_img, ar_img = 0, []
        for c in np.flatnonzero(s):
            k, lab, st, _ = cv2.connectedComponentsWithStats(L[..., c].copy(), connectivity=8)
            dt = cv2.distanceTransform(L[..., c].copy(), cv2.DIST_L2, 5)
            k_img += k - 1
            for i in range(1, min(k, 200)):
                x, y, w, h, a = st[i]
                width = 2 * dt[y : y + h, x : x + w][lab[y : y + h, x : x + w] == i].max()
                comp.append((c, a, max(r["h"], r["w"]), width, a / max(width, 1) ** 2, max(w, h)))
                ar_img.append(a)
        cnt.append(k_img)
        if len(ar_img) > 1:
            areas_var.append(max(ar_img) / max(min(ar_img), 1))
    N = len(rows)
    C = np.array(comp, float).reshape(-1, 6)
    d = dict(
        n_images=N,
        fg_ratio=round(float(np.mean(ratios)), 5),
        class_pixel_ratio={c: round(float(p / tot), 6) for c, p in zip(meta["classes"], px)},
        class_image_freq={c: round(float(p / N), 4) for c, p in zip(meta["classes"], present)},
        empty_ratio=round(empty / N, 4),
        overlap_ratio=round(overlap / max(fgpx, 1), 5),
        ignore_ratio=round(ign / tot, 5),
    )
    if len(C):
        w = C[:, 1] / C[:, 1].sum()
        d.update(
            components_per_image_p50_p95=pct(cnt, 50, 95),
            equiv_diam_px_p10_p50_p90=pct(np.sqrt(C[:, 1]) * 1.128, 10, 50, 90),
            rel_diam_p10_p50_p90=pct(np.sqrt(C[:, 1]) * 1.128 / C[:, 2], 10, 50, 90),
            rel_width_p10_p50=pct(C[:, 3] / C[:, 2], 10, 50),
            width_px_p10_p50=pct(C[:, 3], 10, 50),
            thin_area_fraction=round(float(w[C[:, 4] > 8].sum()), 4),
            tiny_component_fraction=round(float((C[:, 1] < 16).mean()), 4),
            size_variation_p50=pct(areas_var, 50)[0],
        )
        if d["tiny_component_fraction"] > 0.2:
            warn.append(
                f"{100 * d['tiny_component_fraction']:.0f}% of components are smaller than 16 pixels: label noise or real objects? Check overview.jpg."
            )
    return d


def det_stats(rows, meta, warn):
    n = len(meta["classes"])
    rel, ar, cnt, cls, crowd, dup = [], [], [], Counter(), 0, 0
    freq = Counter()
    for r in rows:
        b = np.array(r["boxes"], float).reshape(-1, 4)
        cnt.append(len(b))
        cls.update(r["box_labels"]), freq.update(set(r["box_labels"]))
        if not len(b):
            continue
        wh = b[:, 2:] - b[:, :2]
        L = max(r["h"], r["w"])
        rel += (np.sqrt(np.maximum(wh.prod(1), 1e-9)) / L).tolist()
        ar += np.maximum(wh[:, 0] / wh[:, 1], wh[:, 1] / wh[:, 0]).tolist()
        if 1 < len(b) <= 500:
            tl, br = np.maximum(b[:, None, :2], b[None, :, :2]), np.minimum(b[:, None, 2:], b[None, :, 2:])
            i = (br - tl).clip(0).prod(-1)
            a = wh.prod(1)
            iou = i / (a[:, None] + a[None] - i)
            np.fill_diagonal(iou, 0)
            crowd += int((iou.max(1) > 0.5).sum())
            dup += int((np.triu(iou) > 0.95).sum())
    rel = np.array(rel)
    d = dict(
        n_images=len(rows),
        boxes=len(rel),
        boxes_per_image_p50_p95_max=pct(cnt, 50, 95, 100),
        empty_ratio=round(float(np.mean(np.array(cnt) == 0)), 4),
        class_boxes={meta["classes"][i]: cls.get(i, 0) for i in range(n)},
        class_image_freq={meta["classes"][i]: round(freq.get(i, 0) / len(rows), 4) for i in range(n)},
        rel_size_p10_p50_p90=pct(rel, 10, 50, 90),
        aspect_p50_p95=pct(ar, 50, 95),
        small_at_640=round(float((rel * 640 < 32).mean()), 4) if len(rel) else 0,
        tiny_at_640=round(float((rel * 640 < 16).mean()), 4) if len(rel) else 0,
        crowded_ratio=round(crowd / max(len(rel), 1), 4),
    )
    if dup:
        warn.append(f"{dup} box pairs are nearly identical (IoU>0.95): duplicate labels.")
    return d


def overview(rows, meta, path, k=16):
    """Samples with label overlays. LOOK at this before deciding anything."""
    col = [(230, 57, 70), (29, 132, 181), (255, 183, 3), (6, 167, 125), (131, 56, 236), (251, 86, 7), (58, 134, 255), (150, 150, 150)]
    rng, tiles = random.Random(1), []
    lab = [r for r in rows if r.get("boxes") or r.get("present") or "label" in r]
    pick = rng.sample(lab, min(k - 2, len(lab))) + rng.sample(rows, min(2, len(rows)))
    for r in pick[:k]:
        img = io.read_image(r["image"])
        h, w = img.shape[:2]
        M = io.fit_matrix(w, h, 320, 320)
        v = io.warp_image(img, M, 320, 320, (30, 30, 30))
        if meta["task"] == "segmentation":
            m = io.load_mask({**r, "h": h, "w": w}, meta)
            L = m if m.ndim == 3 else np.stack([m == c + 1 for c in range(len(meta["classes"]))], -1).astype(np.uint8)
            for c in range(L.shape[2]):
                q = io.warp_image(np.repeat(L[..., c : c + 1] * 255, 3, 2), M, 320, 320, (0, 0, 0))[..., 0] > 20
                v[q] = (v[q] * 0.55 + np.array(col[c % 8]) * 0.45).astype(np.uint8)
        if r.get("boxes") and meta["task"] != "segmentation":
            for b, l in zip(io.warp_boxes(r["boxes"], M), r["box_labels"]):
                cv2.rectangle(v, tuple(int(x) for x in b[:2]), tuple(int(x) for x in b[2:]), col[l % 8], 1)
        for kp in r.get("keypoints") or []:
            kp = np.array(kp)
            for i, (x, y) in enumerate(io.warp_points(kp[:, :2], M)):
                if kp[i, 2] > 0:
                    cv2.circle(v, (int(x), int(y)), 3, col[i % 8], -1, cv2.LINE_AA)
        if "label" in r:
            nm = [meta["negative_class"], *meta["classes"]] if "negative_class" in meta else meta["classes"]
            t = ",".join(nm[i] for i in (r["label"] if isinstance(r["label"], list) else [r["label"]]))[:34]
            t = t.encode("ascii", "replace").decode()
            cv2.rectangle(v, (0, 0), (320, 20), (0, 0, 0), -1)
            cv2.putText(v, t, (4, 14), 0, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(cv2.copyMakeBorder(v, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    if tiles:
        while len(tiles) % 4:
            tiles.append(np.full_like(tiles[0], 255))
        g = np.concatenate([np.concatenate(tiles[i : i + 4], 1) for i in range(0, len(tiles), 4)])
        cv2.imencode(".jpg", g[..., ::-1])[1].tofile(str(path))


# English and Turkish names
FLIP = [("left", "right"), ("sol", "sag"), ("sol", "sağ"), ("l_", "r_"), ("_l", "_r")]


def flip_pairs(names):
    low, out = [n.lower() for n in names], []
    for i, n in enumerate(low):
        for a, b in FLIP:
            if a in n and n.replace(a, b) in low and low.index(n.replace(a, b)) != i:
                out.append([i, low.index(n.replace(a, b))])
                break
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data")
    ap.add_argument("--out", default="runs/analysis")
    ap.add_argument("--task", choices=["segmentation", "classification", "detection", "keypoints", "instance"])
    ap.add_argument("--group-regex")
    ap.add_argument("--class-names")
    ap.add_argument("--max-pixel-images", type=int, default=2000)
    ap.add_argument("--max-hash-images", type=int, default=20000)
    a = ap.parse_args()
    root, out = Path(a.data).resolve(), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, meta = detect(root, a.class_names.split(",") if a.class_names else None)
    warn = [w for w in (meta.pop("note", None), meta.pop("error", None)) if w]
    task = a.task or meta["task"]
    meta["task"] = "segmentation" if task == "segmentation" else task
    if task in ("segmentation", "instance") and "mask_encoding" not in meta:
        if not any(r.get("segments") for r in rows):
            sys.exit("ERROR: no polygons/masks found, segmentation is not possible")
        meta["mask_encoding"] = {"type": "segments"}

    # ---- image headers
    good, sizes, modes, exif, corrupt = [], [], Counter(), 0, []
    for r in rows:
        try:
            with Image.open(r["image"]) as im:
                w, h = im.size
                modes[im.mode] += 1
                if im.getexif().get(274) in (5, 6, 7, 8):
                    w, h = h, w
                    exif += 1
        except Exception:
            corrupt.append(r["image"])
            continue
        r["w"], r["h"] = w, h
        if r.pop("_norm", False):  # YOLO normalized -> pixels
            r["boxes"] = [[b[0] * w, b[1] * h, b[2] * w, b[3] * h] for b in r["boxes"]]
            r["keypoints"] = [[[x * w, y * h, v] for x, y, v in k] for k in r["keypoints"]]
            for s in r["segments"]:
                s["poly"] = [(np.array(q).reshape(-1, 2) * [w, h]).flatten().round(2).tolist() for q in s["poly"]]
                s["area"] = float(cv2.contourArea(np.array(s["poly"][0], np.float32).reshape(-1, 2)))
        good.append(r)
        sizes.append((w, h))
    rows = good
    if not rows:
        sys.exit("ERROR: no readable images")
    if corrupt:
        warn.append(f"{len(corrupt)} images could not be opened and were left out of the manifest (e.g. {corrupt[0]}).")
    if exif:
        warn.append(f"{exif} images carry an EXIF rotation: check in overview.jpg that labels match the rotated image.")
    if any(m.startswith("I") or m == "F" for m in modes):
        warn.append(
            "16-bit/float images: a per-image 0.5-99.5 percentile window is applied; use domain knowledge (e.g. an HU window) if you have it."
        )

    # ---- box clean-up
    bad = 0
    for r in rows:
        if r.get("boxes"):
            keep = []
            for i, b in enumerate(r["boxes"]):
                q = [min(max(b[0], 0), r["w"]), min(max(b[1], 0), r["h"]), min(max(b[2], 0), r["w"]), min(max(b[3], 0), r["h"])]
                if q[2] - q[0] >= 1 and q[3] - q[1] >= 1:
                    r["boxes"][i] = [round(float(v), 2) for v in q]
                    keep.append(i)
                else:
                    bad += 1
            for k in ("boxes", "box_labels", "segments", "keypoints"):
                if r.get(k) and len(r[k]) > 0 and len(r[k]) >= len(r["boxes"]):
                    r[k] = [r[k][i] for i in keep]
    if bad:
        warn.append(f"{bad} invalid boxes (zero area / outside the image) were dropped.")
    un = sum(r.pop("unlabeled", False) for r in rows)
    if un:
        warn.append(f"{un} images have no label file: truly empty or just unlabelled? Remove them from training if unlabelled.")
    if meta.get("missing_masks"):
        warn.append(f"{meta['missing_masks']} images have no mask and count as empty: remove them if they are unlabelled.")

    # ---- pixel sample + hash
    rng = random.Random(0)
    idx = sorted(rng.sample(range(len(rows)), min(a.max_hash_images, len(rows))))
    px_set = set(rng.sample(idx, min(a.max_pixel_images, len(idx))))
    H, means, stds, gray, blur = [], [], [], 0, []
    for i in idx:
        try:
            img = io.read_image(rows[i]["image"])
        except OSError:
            H.append(np.zeros(32, np.uint8))
            warn.append(f"Corrupt pixel data: {rows[i]['image']}")
            continue
        H.append(dhash(img))
        if i in px_set:
            s = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA)
            f = s.reshape(-1, 3) / 255.0
            means.append(f.mean(0)), stds.append(f.std(0))
            gray += bool(
                (np.abs(s[..., 0].astype(int) - s[..., 1]) <= 3).mean() > 0.98
                and (np.abs(s[..., 1].astype(int) - s[..., 2]) <= 3).mean() > 0.98
            )
            blur.append(cv2.Laplacian(cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (512, 512)), cv2.CV_64F).var())

    # ---- groups
    gsrc = meta.pop("group_source", None)
    if a.group_regex:
        rx, hit = re.compile(a.group_regex), 0
        for r in rows:
            m = rx.search(Path(r["image"]).relative_to(root).as_posix())
            r["group"] = (m.group(1) if m.groups() else m.group(0)) if m else Path(r["image"]).stem
            hit += bool(m)
        gsrc = f"regex {a.group_regex} ({hit}/{len(rows)} matched)"
    hint = None
    if not gsrc:
        pre = Counter(
            re.sub(r"[_\-. ]*(frame|kare|img|slice|kesit|crop|patch|tile|page)?[_\-. ]*\d+$", "", Path(r["image"]).stem, flags=re.I)
            for r in rows
        )
        multi = {k: v for k, v in pre.items() if v > 1 and k}
        if (
            len(pre) > 1
            and sum(multi.values()) > 0.5 * len(rows)
            and len(pre) < 0.8 * len(rows)
            and not (meta["task"] == "classification" and len(pre) <= 2 * len(meta["classes"]))
        ):
            hint = {"n_groups": len(pre), "examples": dict(Counter(multi).most_common(5))}
            warn.append(
                f"LEAKAGE RISK: file names share {len(pre)} common prefixes (e.g. {', '.join(list(multi)[:3])}). If these are the same patient/scene/video, group them with --group-regex."
            )
    clusters = near_duplicates(np.stack(H)) if len(H) > 1 else []
    big = [c for c in clusters if len(c) > max(20, 0.1 * len(rows))]
    cross = sum(len({rows[idx[i]].get("split") for i in c}) > 1 for c in clusters)
    if clusters:
        nd = sum(len(c) for c in clusters)
        warn.append(
            f"{nd} images fall into {len(clusters)} near-duplicate clusters"
            + (f"; {cross} clusters are SPREAD ACROSS THE EXISTING SPLITS (leakage)" if cross else "")
            + "."
        )
        gid = {}
        for n, c in enumerate(clusters):
            if c in big:
                continue
            gs = sorted({str(rows[idx[i]].get("group")) for i in c if rows[idx[i]].get("group")})
            for i in c:
                if gs:
                    gid.update({g: gs[0] for g in gs[1:]})
                else:
                    rows[idx[i]]["group"] = f"dup{n}"
        for r in rows:
            seen = set()
            while r.get("group") in gid and r["group"] not in seen:
                seen.add(r["group"])
                r["group"] = gid[r["group"]]
        if big:
            warn.append(
                f"{len(big)} very large clusters of similar images (largest: {max(map(len, big))}): possibly a fixed camera; not grouped automatically, pass --group-regex per camera/session."
            )
    for i, r in enumerate(rows):
        r.setdefault("group", f"img{i}")
    groups = Counter(r["group"] for r in rows)
    sp, split_leak = Counter(r["split"] for r in rows if r.get("split")), False
    if sp:
        gs = defaultdict(set)
        for r in rows:
            gs[r["group"]].add(r.get("split"))
        lk = sum(len(v) > 1 for v in gs.values())
        if lk:
            split_leak = True
            warn.append(
                f"Existing split leaks: {lk} groups appear in more than one split, so val/test scores will be inflated. Re-split with data.use_existing_split: false."
            )

    # ---- task specific
    rep = {"format": meta["format"], "task": meta["task"], "n_images": len(rows), "classes": meta["classes"]}
    S = np.array(sizes)
    rep["image"] = dict(
        width_min_p50_p95=pct(S[:, 0], 0, 50, 95),
        height_min_p50_p95=pct(S[:, 1], 0, 50, 95),
        long_side_p5_p50_p95=pct(S.max(1), 5, 50, 95),
        aspect_p5_p50_p95=pct(S[:, 0] / S[:, 1], 5, 50, 95),
        modes=dict(modes),
        grayscale_ratio=round(gray / max(len(means), 1), 3),
        mean=np.mean(means, 0).round(4).tolist(),
        std=np.mean(stds, 0).round(4).tolist(),
        blur_var_p5_p50=pct(blur, 5, 50),
    )
    rep["groups"] = dict(
        source=gsrc or ("near-duplicates" if clusters else None),
        n_groups=len(groups),
        largest=max(groups.values()),
        hint=hint,
        near_dup_clusters=len(clusters),
        near_dup_cross_split=cross,
        existing_split=dict(sp),
        existing_split_leaks=split_leak,
    )
    meta["mode"] = "multiclass"
    sample = [rows[i] for i in sorted(px_set)]
    if meta["task"] == "segmentation":
        meta["mode"] = (
            "multilabel"
            if meta["mask_encoding"]["type"] in ("per_class", "segments") and len(meta["classes"]) > 1
            else "binary"
            if len(meta["classes"]) == 1
            else "multiclass"
        )
        if len(meta["classes"]):
            st = seg_stats(sample, meta, warn)
            if meta["mode"] == "multilabel" and st["overlap_ratio"] < 0.002:
                meta["mode"] = "multiclass"  # the classes are mutually exclusive in practice
            rep["segmentation"] = st
            for r in rows:
                m = io.load_mask(r, meta) if len(rows) <= 5000 or r in sample else None
                r["present"] = (
                    []
                    if m is None
                    else sorted(int(c) for c in (np.flatnonzero(m.any((0, 1))) if m.ndim == 3 else np.unique(m[(m > 0) & (m < 255)]) - 1))
                )
    elif meta["task"] == "classification":
        multi = meta.get("multilabel", False)
        meta["mode"] = "multilabel" if multi else "binary" if len(meta["classes"]) == 2 else "multiclass"
        c = Counter(l for r in rows for l in (r["label"] if multi else [r["label"]]))
        v = [c.get(i, 0) for i in range(len(meta["classes"]))]
        if meta["mode"] == "binary":  # single logit: positive = the second (usually rare / interesting) class
            pos = (
                1
                if re.search(r"^(0|neg|normal|no|ok|good|healthy|saglam|benign|background)", meta["classes"][0], re.I) or v[1] <= v[0]
                else 0
            )
            if pos == 0:
                for r in rows:
                    r["label"] = 1 - r["label"]
            meta["negative_class"], meta["classes"] = meta["classes"][1 - pos], [meta["classes"][pos]]
            rep["classification"] = dict(
                positive=meta["classes"][0],
                negative=meta["negative_class"],
                positive_ratio=round(v[pos] / sum(v), 4),
                counts=dict(zip(rep["classes"], v)),
                imbalance=round(max(v) / max(min(v), 1), 2),
            )
        else:
            rep["classification"] = dict(
                counts=dict(zip(meta["classes"], v)),
                imbalance=round(max(v) / max(min(v), 1), 2),
                min_count=min(v),
                labels_per_image=round(float(np.mean([len(r["label"]) for r in rows])), 3) if multi else 1,
                no_label_ratio=round(float(np.mean([not r["label"] for r in rows])), 4) if multi else 0,
            )
        few = [n for n, k in zip(rep["classes"], v) if k < 20]
        if few:
            warn.append(
                f"{len(few)} classes have fewer than 20 samples ({', '.join(map(str, few[:5]))}): their metrics are unreliable; merge them, collect more data or use an 'other' class."
            )
    if meta["task"] in ("detection", "instance", "keypoints"):
        rep["detection"] = det_stats(rows, meta, warn)
    if meta["task"] == "keypoints":
        meta["flip_pairs"] = meta.get("flip_pairs") or flip_pairs(meta["keypoint_names"])
        for r in rows:  # objects without keypoints are not training samples
            k = [i for i, q in enumerate(r["keypoints"]) if any(p[2] > 0 for p in q)]
            if len(r["keypoints"]) == len(r["boxes"]):
                r["boxes"], r["box_labels"] = [r["boxes"][i] for i in k], [r["box_labels"][i] for i in k]
            r["keypoints"] = [r["keypoints"][i] for i in k]
        rows = [r for r in rows if r["keypoints"]]
        V = np.array([[p[2] for p in k] for r in rows for k in r["keypoints"]])
        nk = [len(r["keypoints"]) for r in rows]
        rep["keypoints"] = dict(
            names=meta["keypoint_names"],
            instances=int(sum(nk)),
            instances_per_image_p50_p95=pct(nk, 50, 95),
            labeled_ratio=round(float((V > 0).mean()), 4),
            occluded_ratio=round(float((V == 1).mean()), 4),
            flip_pairs=meta["flip_pairs"],
        )
        if not meta["flip_pairs"]:
            warn.append(
                "No left/right keypoint pairs found by name: if symmetric points exist, fill in flip_pairs by hand, otherwise horizontal flips corrupt the labels."
            )
    fq = (rep.get("segmentation") or rep.get("detection") or {}).get("class_image_freq", {})
    rare = [c for c, f in fq.items() if f * len(rows) < 20]
    if rare:
        warn.append(f"{len(rare)} classes appear in fewer than 20 images: {', '.join(rare[:6])}.")
    rep["warnings"] = warn

    with open(out / "manifest.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(
                json.dumps(
                    {k: v for k, v in r.items() if v not in (None, [], {}) or k in ("boxes", "box_labels", "label", "present")},
                    ensure_ascii=False,
                )
                + "\n"
            )
    json.dump(
        {k: v for k, v in meta.items() if v is not None}, open(out / "dataset.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False
    )
    json.dump(rep, open(out / "report.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    overview(rows, meta, out / "overview.jpg")
    md = [
        f"# Dataset analysis: {root.name}",
        f"- Format: {meta['format']} | Task: {meta['task']} | Mode: {meta['mode']} | Images: {len(rows)} | Classes: {len(rep['classes'])}",
    ]
    for sec in ("image", "groups", "segmentation", "classification", "detection", "keypoints"):
        if rep.get(sec):
            md += [f"\n## {sec}"] + [f"- {k}: {json.dumps(v, ensure_ascii=False)}" for k, v in rep[sec].items() if v is not None]
    md += ["\n## Warnings"] + ([f"- {w}" for w in warn] or ["- none"])
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"\n[written] {out}/manifest.jsonl, dataset.json, report.json, report.md, overview.jpg")


if __name__ == "__main__":
    main()
