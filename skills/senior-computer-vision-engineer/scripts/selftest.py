#!/usr/bin/env python3
"""Run the whole pipeline on synthetic data (analysis -> decision -> smoke -> short training -> ONNX -> inference). No internet/GPU needed.
Scores are NOT meaningful (random weights, a few epochs; 0 is normal for det/kpt): this only proves that the code runs end to end.
~6 min on a 2-core CPU. Run it when library versions change or after adapting the code:  python selftest.py [--only seg_binary,...] [--keep DIR]
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
PIPE = HERE.parent / "assets" / "pipeline"
R = np.random.default_rng(0)


def bg(h, w):
    g = cv2.resize(R.integers(60, 150, (6, 6, 3), np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(g + R.normal(0, 6, g.shape), 0, 255).astype(np.uint8)


def save(p, a):
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), a)


def seg_binary(d, n=60):  # thin lines, binary masks, patient groups
    for i in range(n):
        im, m = bg(200, 260), np.zeros((200, 260), np.uint8)
        for _ in range(R.integers(1, 3) if i % 5 else 0):
            pts = np.cumsum(np.c_[R.integers(20, 40, 7), R.integers(-25, 26, 7)], 0) + [0, 100]
            cv2.polylines(m, [pts.astype(np.int32)], False, 255, 4)
        im[m > 0] = (30, 30, 220)
        save(d / "images" / f"patient{i // 4:02d}_{i % 4}.png", im), save(d / "masks" / f"patient{i // 4:02d}_{i % 4}.png", m)
    return ["--group-regex", r"(patient\d+)"], ["--target", "gpu", "--latency-ms", "4", "--cost", "fn"]


def seg_multi(d, n=60):  # 3 classes, index masks + 255 = ignore
    for i in range(n):
        im, m = bg(240, 240), np.zeros((240, 240), np.uint8)
        for c in range(1, 4):
            x, y, r = R.integers(40, 200), R.integers(40, 200), R.integers(18, 40)
            cv2.circle(m, (int(x), int(y)), int(r), c, -1)
            cv2.circle(im, (int(x), int(y)), int(r), [(40, 40, 220), (40, 200, 40), (220, 60, 40)][c - 1], -1)
        m[:4] = 255
        save(d / "train" / "images" / f"i{i}.jpg", im), save(d / "train" / "masks" / f"i{i}.png", m)
    return [], ["--target", "edge"]


def cls_multi(d, n=90):
    for i in range(n):
        c = [0, 0, 0, 0, 0, 0, 1, 1, 2][i % 9]
        im = bg(160, 200)
        f = [
            lambda: cv2.circle(im, (100, 80), 40, (40, 40, 230), -1),
            lambda: cv2.rectangle(im, (60, 40), (140, 120), (40, 220, 40), -1),
            lambda: cv2.line(im, (20, 20), (180, 140), (230, 60, 40), 14),
        ][c]
        f()
        save(d / ["circle", "square", "line"][c] / f"{i}.jpg", im)
    return [], ["--target", "cpu"]


def cls_multilabel(d, n=80):
    lines = ["image,label"]
    for i in range(n):
        im, l = bg(160, 160), []
        if R.random() < 0.5:
            cv2.circle(im, (45, 80), 30, (40, 40, 230), -1), l.append("circle")
        if R.random() < 0.5 or not l:
            cv2.rectangle(im, (90, 50), (150, 110), (40, 220, 40), -1), l.append("square")
        save(d / "img" / f"{i}.jpg", im), lines.append(f"{i}.jpg,{'|'.join(l)}")
    (d / "labels.csv").write_text("\n".join(lines))
    return [], ["--target", "edge", "--no-dino"]


def det(d, n=60):  # YOLO format
    for i in range(n):
        im, t = bg(300, 400), []
        for _ in range(R.integers(1, 5)):
            c, w, h = int(R.integers(0, 2)), int(R.integers(24, 70)), int(R.integers(24, 70))
            x, y = int(R.integers(0, 400 - w)), int(R.integers(0, 300 - h))
            cv2.rectangle(im, (x, y), (x + w, y + h), [(40, 40, 230), (40, 220, 40)][c], -1)
            t.append(f"{c} {(x + w / 2) / 400:.5f} {(y + h / 2) / 300:.5f} {w / 400:.5f} {h / 300:.5f}")
        save(d / "images" / "train" / f"{i}.jpg", im)
        (d / "labels" / "train").mkdir(parents=True, exist_ok=True)
        (d / "labels" / "train" / f"{i}.txt").write_text("\n".join(t))
    (d / "data.yaml").write_text("names: [red, green]\nnc: 2\n")
    return [], ["--target", "cpu", "--route", "compact"]


def kpt(d, n=60):  # COCO format, left/right pair
    im_, an = [], []
    for i in range(n):
        im, (cx, cy) = bg(220, 220), R.integers(70, 150, 2)
        P = np.array([[cx - 35, cy], [cx + 35, cy], [cx, cy - 40]])
        for p, c in zip(P, [(40, 40, 230), (40, 220, 40), (230, 80, 40)]):
            cv2.circle(im, tuple(int(v) for v in p), 8, c, -1)
        save(d / "images" / f"{i}.jpg", im)
        im_.append(dict(id=i, file_name=f"{i}.jpg", width=220, height=220))
        an.append(
            dict(
                id=i + 1,
                image_id=i,
                category_id=1,
                iscrowd=0,
                area=6000,
                bbox=[int(cx) - 45, int(cy) - 50, 90, 65],
                num_keypoints=3,
                keypoints=[int(v) for p in P for v in (*p, 2)],
            )
        )
    (d / "annotations.json").write_text(
        json.dumps(
            dict(images=im_, annotations=an, categories=[dict(id=1, name="face", keypoints=["left_eye", "right_eye", "top"], skeleton=[])])
        )
    )
    return [], ["--target", "gpu"]


def kpt_simcc(d):
    return kpt(d)[0], ["--target", "cpu", "--budget", "tight"]


CASES = {f.__name__: f for f in (seg_binary, seg_multi, cls_multi, cls_multilabel, det, kpt, kpt_simcc)}


def run(args, cwd):
    r = subprocess.run([sys.executable, *map(str, args)], cwd=cwd, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-2500:], r.stderr[-2500:])
        raise SystemExit(f"FAILED: {' '.join(map(str, args))}")
    return r.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--keep")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    root = Path(a.keep or tempfile.mkdtemp())
    for name in a.only.split(",") if a.only else CASES:
        t, w = time.time(), root / name
        shutil.rmtree(w, ignore_errors=True)
        shutil.copytree(PIPE, w, ignore=shutil.ignore_patterns("__pycache__"))
        an, rc = CASES[name](w / "data")
        o1 = run([HERE / "analyze_dataset.py", w / "data", "--out", "analysis", *an], w)
        o2 = run([HERE / "recommend.py", "analysis", *rc], w)
        size = "[96,96]" if "cls" in name else "[128,128]"
        s = [
            "--config",
            "config.yaml",
            "--set",
            "model.pretrained=false",
            f"data.size={size}",
            "data.workers=0",
            "data.resize=letterbox",
            f"train.epochs={a.epochs}",
            "train.batch_size=8",
            "train.warmup_epochs=1",
            "train.encoder_lr_mult=1",
            "train.lr=0.002",
            "train.ema=0.9",
            "out_dir=run",
            "train.patience=99",
        ]
        o3 = run(["train.py", *s, "--smoke"], w)
        o4 = run(["train.py", *s], w)
        o5 = run(["export.py", "--run", "run", "--int8", "--eval"], w)
        o6 = run(["predict.py", "--run", "run", "--input", "run/worst.csv", "--limit", "6"], w)
        if not a.quiet:
            print("=" * 20, name, "\n", o1, "\n", o2, "\n", o3, o4, o5, o6)
        print(f"OK {name} ({time.time() - t:.0f} s) | {o4.strip().splitlines()[-1]} | {o6.strip()}", flush=True)


if __name__ == "__main__":
    main()
