"""Dataset formats, split hygiene and awkward inputs."""

import json

import cv2
import numpy as np
import pytest
import yaml
from conftest import SCRIPTS, run
from data import make_split
from io_utils import load_jsonl, load_mask

R = np.random.default_rng(0)


def noise(h=160, w=160):
    small = R.integers(60, 150, (6, 6, 3), np.uint8)
    return np.clip(cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC) + R.normal(0, 6, (h, w, 3)), 0, 255).astype(np.uint8)


def save(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(path.suffix, img)[1].tofile(str(path))


def analyze(root, *args):
    run(SCRIPTS / "analyze_dataset.py", root / "data", "--out", root / "an", *args)
    meta, report = (json.loads((root / "an" / f).read_text(encoding="utf-8")) for f in ("dataset.json", "report.json"))
    return load_jsonl(root / "an" / "manifest.jsonl"), meta, report


def test_overlapping_class_folders_and_non_ascii_paths(tmp_path):
    root = tmp_path / "çatlak_ş"
    for i in range(6):
        a, b = np.zeros((160, 160), np.uint8), np.zeros((160, 160), np.uint8)
        cv2.circle(a, (60, 60), 20, 255, -1), cv2.circle(b, (70, 60), 20, 255, -1)
        save(root / "data/images" / f"ö{i}.jpg", noise())
        save(root / "data/masks/crack" / f"ö{i}.png", a), save(root / "data/masks/rust" / f"ö{i}.png", b)
    rows, meta, report = analyze(root)
    assert meta["mode"] == "multilabel" and meta["classes"] == ["crack", "rust"] and report["segmentation"]["overlap_ratio"] > 0.3
    assert load_mask(rows[0], meta).shape == (160, 160, 2)


def test_coco_polygons_rle_and_leaking_split(tmp_path):
    first = noise()
    for split, n in (("train", 10), ("valid", 4)):
        images, anns = [], []
        for i in range(n):
            save(tmp_path / "data" / split / f"a{i}.png", first if i == 0 else noise())  # same image in both splits
            images.append(dict(id=i, file_name=f"a{i}.png", width=160, height=160))
            m = np.zeros((160, 160), np.uint8)
            m[40:70, 20:60] = 1
            flat = np.r_[0, m.T.flatten(), 0]
            edges = np.flatnonzero(np.diff(flat))
            rle = dict(size=[160, 160], counts=np.diff(np.r_[0, edges, 160 * 160]).tolist())
            seg = rle if i % 2 else [[20, 40, 60, 40, 60, 70, 20, 70]]
            anns.append(dict(id=i + 1, image_id=i, category_id=7, iscrowd=0, area=1200, bbox=[20, 40, 40, 30], segmentation=seg))
        doc = dict(images=images, annotations=anns, categories=[dict(id=0, name="super"), dict(id=7, name="box")])
        (tmp_path / "data" / split / "_annotations.coco.json").write_text(json.dumps(doc))
    rows, meta, report = analyze(tmp_path)
    assert meta["classes"] == ["box"] and meta["mode"] == "binary"
    assert load_mask(rows[0], meta).sum() == load_mask(rows[1], meta).sum() == 1200  # polygon == RLE
    assert report["groups"]["existing_split_leaks"]
    run(SCRIPTS / "recommend.py", tmp_path / "an", "--out", tmp_path / "c.yaml")
    assert yaml.safe_load((tmp_path / "c.yaml").read_text())["data"]["use_existing_split"] is False


def test_color_masks(tmp_path):
    for i in range(6):
        m = np.zeros((160, 160, 3), np.uint8)
        cv2.circle(m, (50, 50), 25, (0, 0, 255), -1), cv2.circle(m, (110, 100), 20, (0, 255, 0), -1)
        save(tmp_path / "data/imgs" / f"{i}.png", noise()), save(tmp_path / "data/labels" / f"{i}_mask.png", m)
    rows, meta, _ = analyze(tmp_path)
    assert meta["mode"] == "multiclass" and sorted(np.unique(load_mask(rows[0], meta))) == [0, 1, 2]


def test_jpeg_masks_and_corrupt_file(tmp_path):
    for i in range(6):
        m = np.zeros((160, 160), np.uint8)
        cv2.circle(m, (80, 80), 25 + i, 255, -1)
        save(tmp_path / "data/images" / f"{i}.jpg", noise()), save(tmp_path / "data/masks" / f"{i}.jpg", m)
    (tmp_path / "data/images/broken.jpg").write_bytes(b"xxxx")
    rows, meta, report = analyze(tmp_path)
    assert meta["mode"] == "binary" and len(rows) == 6 and any("could not be opened" in w for w in report["warnings"])


def test_voc_xml(tmp_path):
    (tmp_path / "data/Annotations").mkdir(parents=True)
    for i in range(6):
        save(tmp_path / "data/JPEGImages" / f"{i}.jpg", noise())
        box = "<bndbox><xmin>10</xmin><ymin>20</ymin><xmax>60</xmax><ymax>90</ymax></bndbox>"
        xml = f"<annotation><object><name>{'cat' if i % 2 else 'dog'}</name>{box}</object></annotation>"
        (tmp_path / "data/Annotations" / f"{i}.xml").write_text(xml)
    rows, meta, _ = analyze(tmp_path)
    assert meta["task"] == "detection" and meta["classes"] == ["cat", "dog"] and rows[0]["boxes"] == [[10, 20, 60, 90]]


def test_yolo_pose(tmp_path):
    (tmp_path / "data/labels").mkdir(parents=True)
    for i in range(6):
        save(tmp_path / "data/images" / f"{i}.jpg", noise())
        (tmp_path / "data/labels" / f"{i}.txt").write_text("0 0.5 0.5 0.4 0.4 0.4 0.4 2 0.6 0.4 2")
    (tmp_path / "data/data.yaml").write_text("names: {0: person}\nkpt_shape: [2, 3]\nflip_idx: [1, 0]\n")
    rows, meta, _ = analyze(tmp_path)
    assert meta["task"] == "keypoints" and meta["flip_pairs"] == [[0, 1]] and rows[0]["keypoints"][0][0][:2] == [64, 64]


@pytest.mark.parametrize("fold", range(4))
def test_groups_never_cross_splits(fold):
    rows = [dict(image=f"{g}_{i}", group=f"g{g}", label=g % 3) for g in range(20) for i in range(1 + g % 4)]
    cfg = dict(task="classification", seed=0, data=dict(n_folds=5, fold=fold, test_fold=4))
    parts = make_split(rows, cfg)
    groups = [{r["group"] for r in p} for p in parts]
    assert sum(map(len, parts)) == len(rows) and not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
