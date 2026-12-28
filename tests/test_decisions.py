"""The decision engine: valid output for every constraint combination, and the rules it promises to follow."""

import itertools
import json

import pytest
import yaml
from conftest import SCRIPTS, run

IMAGE = dict(long_side_p5_p50_p95=[800, 1000, 1000], grayscale_ratio=0.0)
GROUPS = dict(source=None, n_groups=1000, largest=1, hint=None, existing_split={}, existing_split_leaks=False)
SEG = dict(
    fg_ratio=0.1,
    thin_area_fraction=0.0,
    rel_width_p10_p50=[0.1, 0.2],
    rel_diam_p10_p50_p90=[0.1, 0.2, 0.3],
    overlap_ratio=0.0,
    empty_ratio=0.0,
    class_image_freq={"a": 1.0},
    components_per_image_p50_p95=[1, 2],
    size_variation_p50=2,
)
DET = dict(rel_size_p10_p50_p90=[0.05, 0.1, 0.3], boxes_per_image_p50_p95_max=[3, 9, 20], crowded_ratio=0.0, boxes=3000)
KPT = dict(names=["left_eye", "right_eye"], instances=1000, instances_per_image_p50_p95=[1, 1], flip_pairs=[[0, 1]])
SECTIONS = {
    "segmentation": dict(segmentation=SEG),
    "classification": dict(classification=dict(imbalance=2.0, positive="a", negative="b", positive_ratio=0.4, labels_per_image=1.5)),
    "detection": dict(detection=DET),
    "instance": dict(detection=DET),
    "keypoints": dict(keypoints=KPT, detection=DET),
}


def decide(tmp_path, task, mode="binary", args=(), **override):
    sections = json.loads(json.dumps(SECTIONS[task]))
    sections[next(iter(sections))].update(override)
    report = dict(n_images=1000, classes=["a"], image=IMAGE, groups=GROUPS, warnings=[], **sections)
    meta = dict(
        task=task, mode=mode, classes=["a"], keypoint_names=KPT["names"] if task == "keypoints" else None, flip_pairs=KPT["flip_pairs"]
    )
    (tmp_path / "report.json").write_text(json.dumps(report))
    (tmp_path / "dataset.json").write_text(json.dumps(meta))
    run(SCRIPTS / "recommend.py", tmp_path, "--out", tmp_path / "c.yaml", *args)
    return yaml.safe_load((tmp_path / "c.yaml").read_text())


@pytest.mark.parametrize("task", SECTIONS)
def test_every_combination_is_valid(tmp_path, task):
    for target, budget, route in itertools.product(("cpu", "edge", "gpu", "offline"), ("tight", "relaxed"), ("auto", "compact", "rfdetr")):
        cfg = decide(tmp_path, task, args=("--target", target, "--budget", budget, "--route", route))
        assert cfg["model"]["encoder"] and cfg["loss"] and cfg["train"]["epochs"] >= 12


def names(cfg):
    return [x["name"] for x in cfg["loss"]]


def test_thin_structures_get_stride2_unet_and_skeleton_loss(tmp_path):
    cfg = decide(tmp_path, "segmentation", thin_area_fraction=0.8, rel_width_p10_p50=[0.005, 0.006], args=("--budget", "tight"))
    assert cfg["model"]["arch"] == "Unet" and "mobilenetv4" in cfg["model"]["encoder"] and "skeleton_recall" in names(cfg)


def test_large_objects_get_a_light_decoder_and_no_extra_losses(tmp_path):
    cfg = decide(tmp_path, "segmentation")
    assert cfg["model"]["arch"] == "FPN" and names(cfg) == ["bce", "dice"]


def test_rare_foreground_and_expensive_misses(tmp_path):
    cfg = decide(tmp_path, "segmentation", fg_ratio=0.005, args=("--cost", "fn"))
    tversky = next(x for x in cfg["loss"] if x["name"] == "tversky")
    assert "focal" in names(cfg) and tversky["beta"] > tversky["alpha"] and cfg["threshold_beta"] == 2.0


def test_mostly_empty_masks_enable_presence_head(tmp_path):
    cfg = decide(tmp_path, "segmentation", empty_ratio=0.5)
    assert cfg["model"]["aux_cls"] and cfg["data"]["oversample"]


def test_detection_never_uses_free_rotation(tmp_path):
    assert decide(tmp_path, "detection", args=("--target", "cpu"))["data"]["aug"]["rotate"] == 0


def test_no_dino_flag(tmp_path):
    cfg = decide(tmp_path, "classification", args=("--budget", "relaxed", "--no-dino"))
    assert "dinov3" not in json.dumps(cfg)
