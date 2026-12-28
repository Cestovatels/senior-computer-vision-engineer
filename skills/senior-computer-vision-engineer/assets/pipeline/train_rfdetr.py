"""Detection / instance segmentation / multi-instance keypoints with COCO-pretrained RF-DETR (Apache-2.0 sizes only).
Converts manifest.jsonl to the COCO layout RF-DETR expects, trains, and exports to ONNX.
  python train_rfdetr.py --config config.yaml --size small
  python train_rfdetr.py --config config.yaml --prepare-only
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import io_utils as io
from data import make_split
from train import load_cfg

# XL/2XL and Atto/Femto/Pico ship under a different license (PML 1.0) and are left out on purpose.
SIZES = {
    "detection": {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium", "large": "RFDETRLarge"},
    "instance": {"nano": "RFDETRSegNano", "small": "RFDETRSegSmall", "medium": "RFDETRSegMedium", "large": "RFDETRSegLarge"},
    "keypoints": {"preview": "RFDETRKeypointPreview"},
}


def to_coco(rows, cfg, root: Path, name: str):
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    kn, inst = cfg.get("keypoint_names"), cfg["task"] == "instance"
    cats = [
        {"id": i + 1, "name": c, "supercategory": "obj", **({"keypoints": kn, "skeleton": []} if kn else {})}
        for i, c in enumerate(cfg["classes"])
    ]
    images, anns = [], []
    for i, r in enumerate(rows):
        fn = f"{i:06d}{Path(r['image']).suffix.lower()}"
        if not (d / fn).exists():
            try:
                os.symlink(Path(r["image"]).resolve(), d / fn)
            except OSError:  # symlinks need privileges on Windows
                shutil.copy2(r["image"], d / fn)
        images.append({"id": i, "file_name": fn, "width": r["w"], "height": r["h"]})
        for j, (b, l) in enumerate(zip(r.get("boxes", []), r.get("box_labels", []))):
            w, h = b[2] - b[0], b[3] - b[1]
            a = {"id": len(anns) + 1, "image_id": i, "category_id": l + 1, "iscrowd": 0, "bbox": [b[0], b[1], w, h], "area": w * h}
            if inst:
                s = r["segments"][j]
                a["segmentation"], a["area"] = s.get("poly") or s["rle"], s.get("area") or w * h
            if kn:
                k = r["keypoints"][j]
                a["keypoints"], a["num_keypoints"] = [q for p in k for q in p], sum(p[2] > 0 for p in k)
            anns.append(a)
    json.dump(
        {"info": {}, "licenses": [], "images": images, "annotations": anns, "categories": cats},
        open(d / "_annotations.coco.json", "w", encoding="utf-8"),
        ensure_ascii=False,
    )
    print(f"[coco] {name}: {len(images)} images, {len(anns)} objects")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--size")
    ap.add_argument("--resolution", type=int, help="must be a multiple of patch*window (rfdetr raises otherwise)")
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true", help="only for testing the pipeline")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_cfg(a.config, a.set)
    t, out = cfg["train"], Path(cfg["out_dir"]) / "rfdetr"
    split_cfg = {**cfg, "task": "keypoints" if cfg["task"] == "keypoints" else "detection"}
    tr, va, te = make_split(io.load_jsonl(cfg["manifest"]), split_cfg)
    for n, r in (("train", tr), ("valid", va), ("test", te or va)):
        to_coco(r, cfg, out / "coco", n)
    if a.prepare_only:
        return
    import rfdetr

    size = a.size or cfg.get("rfdetr", {}).get("size") or ("preview" if cfg["task"] == "keypoints" else "small")
    kw = {"pretrain_weights": None} if a.no_pretrained else {}
    model = getattr(rfdetr, SIZES[cfg["task"]][size])(**kw)
    res = a.resolution or cfg.get("rfdetr", {}).get("resolution")
    # lr / encoder lr / loss weights: keep the library defaults, which were tuned together with COCO pretraining.
    model.train(
        dataset_dir=str(out / "coco"),
        dataset_file="roboflow",
        output_dir=str(out),
        epochs=t["epochs"],
        batch_size=t["batch_size"],
        grad_accum_steps=t.get("accum", max(1, 16 // t["batch_size"])),
        early_stopping=True,
        early_stopping_patience=t.get("patience", 15),
        num_workers=cfg["data"].get("workers", 4),
        seed=cfg.get("seed", 42),
        run_test=bool(te),
        **({"resolution": res} if res else {}),
    )
    p = model.export(output_dir=str(out), format="onnx", verbose=False)
    print("[onnx]", p)


if __name__ == "__main__":
    main()
