"""Image/mask reading and geometry. Depends only on numpy + OpenCV + Pillow.

Training (data.py) and serving (predict.py) call the SAME functions, so there is no
preprocessing skew between the two.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
IGNORE = 255


# ---------------------------------------------------------------- reading
def read_image(path) -> np.ndarray:
    """RGB uint8 HxWx3. np.fromfile + imdecode also handles non-ASCII paths on Windows."""
    buf = np.fromfile(str(path), np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR | cv2.IMREAD_ANYDEPTH) if buf.size else None
    if img is None:
        raise OSError(f"Cannot read image: {path}")
    if img.dtype != np.uint8:  # 16-bit / float: per-image percentile window
        lo, hi = np.percentile(img, (0.5, 99.5))
        img = np.clip((img.astype(np.float32) - lo) * (255.0 / max(hi - lo, 1e-6)), 0, 255).astype(np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_mask_raw(path) -> np.ndarray:
    """Read raw mask values. Uses PIL because it keeps palette indices (OpenCV expands them to colors)."""
    with Image.open(path) as im:
        if im.mode in ("LA", "PA"):
            im = im.convert("L")
        arr = np.array(im)
    if arr.dtype == bool:
        arr = arr.astype(np.uint8)
    if arr.ndim == 3:
        arr = arr[..., :3]
        if (arr[..., 0] == arr[..., 1]).all() and (arr[..., 1] == arr[..., 2]).all():
            arr = arr[..., 0]
    return arr


def color_key(arr: np.ndarray) -> np.ndarray:
    a = arr.astype(np.int64)
    return (a[..., 0] << 16) | (a[..., 1] << 8) | a[..., 2]


def _poly_decode(polys, h, w) -> np.ndarray:
    """COCO-exact polygon rasterization. cv2.fillPoly also paints the outline and grows objects by 1 px."""
    from pycocotools import mask as mu

    polys = [np.asarray(p, np.float64).flatten().tolist() for p in polys if np.size(p) >= 6]
    if not polys:
        return np.zeros((h, w), np.uint8)
    return mu.decode(mu.merge(mu.frPyObjects(polys, h, w)))


def _rle_decode(rle: dict) -> np.ndarray:
    h, w = rle["size"]
    counts = rle["counts"]
    if isinstance(counts, list):
        flat = np.zeros(h * w, np.uint8)
        pos, val = 0, 0
        for c in counts:
            flat[pos : pos + c] = val
            pos += c
            val ^= 1
        return flat.reshape((w, h)).T
    from pycocotools import mask as mu

    return mu.decode({"size": [h, w], "counts": counts.encode() if isinstance(counts, str) else counts})


def load_mask(row: dict, meta: dict) -> np.ndarray:
    """binary/multiclass -> HxW uint8 (0=background, 1..C, 255=ignore); multilabel -> HxWxC uint8 {0,1}."""
    enc, h, w, n = meta["mask_encoding"], row["h"], row["w"], len(meta["classes"])
    multilabel = meta["mode"] == "multilabel"
    kind = enc["type"]
    if kind in ("index", "color"):
        raw = read_mask_raw(row["mask"]) if row.get("mask") else np.zeros((h, w), np.uint8)
        if kind == "color":
            raw = color_key(raw if raw.ndim == 3 else np.repeat(raw[..., None], 3, 2))
        if enc.get("threshold") is not None:
            out = (raw > enc["threshold"]).astype(np.uint8)
        else:
            out = np.zeros(raw.shape[:2], np.uint8)
            for k, v in enc["values"].items():
                if v:
                    out[raw == int(k)] = v
        if out.shape != (h, w):
            out = cv2.resize(out, (w, h), interpolation=cv2.INTER_NEAREST)
        return np.stack([(out == c + 1) for c in range(n)], -1).astype(np.uint8) if multilabel else out
    layers = np.zeros((h, w, n), np.uint8)
    if kind == "per_class":
        for c, p in row.get("masks", {}).items():
            m = read_mask_raw(p)
            m = m.max(-1) if m.ndim == 3 else m
            if m.shape != (h, w):
                m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
            layers[..., int(c)] |= (m > 0).astype(np.uint8)
    elif kind == "segments":  # COCO / YOLO polygons
        for s in sorted(row.get("segments", []), key=lambda s: -s.get("area", 0)):
            tmp = _rle_decode(s["rle"]) if "rle" in s else _poly_decode(s["poly"], h, w)
            layers[..., s["cls"]] |= tmp
            if not multilabel:  # keep the smaller object on top
                for c in range(n):
                    if c != s["cls"]:
                        layers[..., c][tmp > 0] = 0
    if multilabel:
        return layers
    out = np.zeros((h, w), np.uint8)
    for c in range(n):
        out[layers[..., c] > 0] = c + 1
    return out


def load_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------- geometry
# Matrices live in continuous (pixel-edge) coordinates and are shifted by 0.5 when handed to OpenCV.
def T(x, y):
    return np.array([[1, 0, x], [0, 1, y], [0, 0, 1]], np.float64)


def S(x, y):
    return np.diag([x, y, 1.0])


def R(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]], np.float64)


def fit_matrix(w, h, W, H, mode="letterbox") -> np.ndarray:
    if mode == "stretch":
        return S(W / w, H / h)
    s = min(W / w, H / h)
    return T((W - w * s) / 2, (H - h * s) / 2) @ S(s, s)


def _warp(img, M, size, interp, border):
    Mi = T(-0.5, -0.5) @ M @ T(0.5, 0.5)
    return cv2.warpAffine(img, Mi[:2], size, flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def warp_image(img, M, W, H, border=(114, 114, 114)):
    """One-step warp. Strong downscales go through INTER_AREA first so thin structures are not lost to aliasing."""
    scale = math.sqrt(abs(np.linalg.det(M[:2, :2])))
    if scale < 0.6:
        h, w = img.shape[:2]
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        M = M @ S(w / nw, h / nh)
    return _warp(img, M, (W, H), cv2.INTER_LINEAR, border)


def warp_mask(mask, M, W, H):
    if mask.ndim == 3 and mask.shape[2] > 4:
        return np.concatenate([warp_mask(mask[..., i : i + 4], M, W, H) for i in range(0, mask.shape[2], 4)], -1)
    out = _warp(mask, M, (W, H), cv2.INTER_NEAREST, (0, 0, 0, 0))
    return out[..., None] if mask.ndim == 3 and out.ndim == 2 else out


def warp_points(pts, M):
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    return (pts @ M[:2, :2].T + M[:2, 2]).astype(np.float32)


def warp_boxes(boxes, M):
    b = np.asarray(boxes, np.float32).reshape(-1, 4)
    if not len(b):
        return b
    corners = b[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 2)
    p = warp_points(corners, M).reshape(-1, 4, 2)
    return np.concatenate([p.min(1), p.max(1)], 1)


def crop_matrix(box, W, H, pad=1.25):
    """Top-down keypoints: fit the box into a WxH input while keeping its aspect ratio."""
    x1, y1, x2, y2 = box
    bw, bh = max(x2 - x1, 1) * pad, max(y2 - y1, 1) * pad
    s = min(W / bw, H / bh)
    return T(W / 2, H / 2) @ S(s, s) @ T(-(x1 + x2) / 2, -(y1 + y2) / 2)


def tile_grid(h, w, H, W, overlap=0.25):
    """(y, x) origins of the tiles that cover a large image."""

    def starts(L, t):
        if L <= t:
            return [0]
        n = math.ceil((L - t) / (t * (1 - overlap))) + 1
        return [round(i * (L - t) / (n - 1)) for i in range(n)]

    return [(y, x) for y in starts(h, H) for x in starts(w, W)]


def list_images(root: Path) -> list[Path]:
    return sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in IMG_EXT and not p.name.startswith("."))
