#!/usr/bin/env python3
"""report.json + constraints -> a justified decision (decision.md) + a runnable config.yaml.

  python recommend.py runs/analysis --target gpu --latency-ms 15 --cost fn --out config.yaml

The rules give a starting point. If a number sits near a boundary, or domain knowledge says otherwise,
change the decision and write down why.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import yaml

# key: (timm name, M params, first feature stride, weight license)
# First stride 2 means real features exist at 1/2 resolution, which thin edges and small objects need.
ENCODERS = {
    "mnv4_s": ("mobilenetv4_conv_small.e2400_r224_in1k", 2.5, 2, "apache-2.0"),
    "mnv4_m": ("mobilenetv4_conv_medium.e500_r256_in1k", 8.4, 2, "apache-2.0"),
    "effv2_s": ("tf_efficientnetv2_s.in21k_ft_in1k", 20.2, 2, "apache-2.0"),
    "hg_b2": ("hgnetv2_b2.ssld_stage2_ft_in1k", 9.2, 4, "apache-2.0"),
    "hg_b4": ("hgnetv2_b4.ssld_stage2_ft_in1k", 17.7, 4, "apache-2.0"),
    "cnx_t": ("convnext_tiny.in12k_ft_in1k", 27.8, 4, "apache-2.0"),
    "cnx_s": ("convnext_small.in12k_ft_in1k", 49.5, 4, "apache-2.0"),
    "dino_t": ("convnext_tiny.dinov3_lvd1689m", 27.8, 4, "dinov3-license"),
    "dino_s": ("convnext_small.dinov3_lvd1689m", 49.5, 4, "dinov3-license"),
}
# target -> (fast, balanced, accurate). "fine" is used when the data needs fine detail.
TIERS = {
    "cpu": {"fine": ("mnv4_s", "mnv4_s", "mnv4_m"), "coarse": ("mnv4_s", "mnv4_m", "hg_b2")},
    "edge": {"fine": ("mnv4_s", "mnv4_m", "effv2_s"), "coarse": ("mnv4_s", "hg_b2", "hg_b4")},
    "gpu": {"fine": ("mnv4_m", "effv2_s", "dino_t"), "coarse": ("hg_b2", "hg_b4", "dino_t")},
    "offline": {"fine": ("effv2_s", "dino_t", "dino_s"), "coarse": ("cnx_t", "dino_t", "dino_s")},
}
BUDGETS = ("tight", "mid", "relaxed")
# target -> latency limits in ms for (tight, mid); anything above is relaxed
LATENCY_LIMITS = {"cpu": (30, 120), "edge": (10, 35), "gpu": (4, 15), "offline": (20, 60)}
SLIM_UNET = {"decoder_channels": [128, 64, 48, 32, 16]}
SLIM_FPN = {"decoder_pyramid_channels": 128, "decoder_segmentation_channels": 64}


class Decision:
    """Decision log. Every row is (component, choice, evidence in the data, reason)."""

    def __init__(self):
        self.rows, self.notes, self.rejected = [], [], []
        self.encoder_row, self.tier = None, None

    def add(self, component, choice, evidence, reason):
        self.rows.append((component, choice, evidence, reason))

    def reject(self, option, reason):
        self.rejected.append((option, reason))


def round_up(x, base=32):
    return int(max(base, math.ceil(x / base) * base))


def pick_encoder(a, d, fine, small_data):
    d.tier = BUDGETS.index(a.budget)
    row = list(TIERS[a.target]["fine" if fine else "coarse"])
    if a.no_dino:
        row = [{"dino_t": "cnx_t", "dino_s": "cnx_s"}.get(k, k) for k in row]
    d.encoder_row = row
    name, params, stride, license_ = ENCODERS[row[d.tier]]
    why = []
    if fine and stride == 2:
        why.append("its first features are at 1/2 resolution, so thin edges and small objects reach the decoder with real detail")
    elif fine:
        why.append(
            "its first features are at 1/4 resolution: there is NO skip at 1/2. If the strong pretraining does not "
            "make up for that, switch to the stride-2 candidate"
        )
    why.append(f"{params}M parameters, the {('fastest', 'balanced', 'accuracy-first')[d.tier]} tier for target '{a.target}'")
    d.add("Encoder", name, f"target={a.target}, budget={a.budget}" + (", little data" if small_data else ""), "; ".join(why))
    if "dinov3" in name:
        why = "DINOv3 (self-supervised, distilled from LVD-1689M): reported to transfer better than ImageNet for dense tasks, but only with FULL fine-tuning; do not freeze it"
    elif any(t in name for t in ("in12k", "in21k", "in22k")):
        why = "ImageNet-12k/21k/22k: has seen more classes, generalizes better than ImageNet-1k on little data"
    else:
        why = "ImageNet-1k (supervised/distilled): strong weights with a permissive license at this size"
    d.add("Pretraining", name.split(".", 1)[1], f"license: {license_}", why)
    if license_ != "apache-2.0":
        d.notes.append(
            f"{name} weights use the '{license_}': commercial use is allowed but has conditions (military/export limits, "
            "ship the license text). Re-run with --no-dino if that is not acceptable."
        )
    return name


# ---------------------------------------------------------------- segmentation
def segmentation(rep, a, d):
    s, n, mode, n_cls = rep["segmentation"], rep["n_images"], a.meta["mode"], len(rep["classes"])
    long50, long95 = rep["image"]["long_side_p5_p50_p95"][1:]
    fg, thin = s["fg_ratio"], s.get("thin_area_fraction", 0)
    rel_w, rel_d = s.get("rel_width_p10_p50", [0.05, 0.1]), s.get("rel_diam_p10_p50_p90", [0.05, 0.1, 0.3])

    if mode == "binary":
        d.add(
            "Activation",
            "sigmoid, 1 channel",
            "a single foreground class",
            "a 2-channel softmax makes the same decision but adds a channel and hides the threshold; with one logit the threshold can follow the cost of errors",
        )
    elif mode == "multilabel":
        d.add(
            "Activation",
            f"sigmoid, {n_cls} channels",
            f"classes overlap ({100 * s['overlap_ratio']:.1f}% of foreground)",
            "softmax gives each pixel one class and would punish correct labels where classes overlap",
        )
    else:
        d.add(
            "Activation",
            f"softmax, {n_cls}+1 channels",
            f"overlap {100 * s['overlap_ratio']:.2f}%: classes are mutually exclusive",
            "classes must compete per pixel; sigmoid would leave gaps and conflicts",
        )

    # Resolution: the 10th-percentile object must keep ~3 px width and ~12 px diameter at the input
    need = max(3 / max(rel_w[0], 1e-4), 12 / max(rel_d[0], 1e-4))
    caps = (
        {"cpu": 384, "edge": 512, "gpu": 640, "offline": 1024}
        if a.budget == "tight"
        else {"cpu": 512, "edge": 640, "gpu": 1024, "offline": 1280}
    )
    cap = caps[a.target]
    size = round_up(min(max(need, 256), long95))
    tile = size > cap and long50 > 1.3 * cap
    evidence = f"p10 object width is {100 * rel_w[0]:.2f}% of the long side, median long side {long50:.0f} px"
    if tile:
        size = min(cap, 640)
        d.add(
            "Input",
            f"{size}x{size} tiles",
            evidence,
            f"small objects need a ~{round_up(need)} px input but the budget caps at {cap}; crop at native resolution instead of downscaling",
        )
        d.notes.append("Tiled inference runs several forward passes per image: multiply latency by the tile count.")
    else:
        size = min(size, cap)
        d.add(
            "Input",
            f"{size}x{size} letterbox",
            evidence,
            "keeps the p10 object at ~3 px width / 12 px diameter or more"
            + (f" (ideal {round_up(need)} px, budget cap {cap} px: expect losses on the smallest objects)" if need > 1.15 * size else ""),
        )

    fine = thin > 0.3 or rel_w[1] * size < 12 or a.boundary
    evidence = f"thin structures are {100 * thin:.0f}% of the area, median object width is {rel_w[1] * size:.0f} px at the input"
    encoder = pick_encoder(a, d, fine, n < 500)
    small_target = a.budget == "tight" or a.target in ("cpu", "edge")
    if fine:
        arch = "UnetPlusPlus" if a.budget == "relaxed" and a.target in ("gpu", "offline") and thin > 0.3 else "Unet"
        decoder = SLIM_UNET if small_target else {"decoder_channels": [256, 128, 64, 32, 16]}
        extra = (
            "; dense skips help thin structures at the price of latency"
            if arch == "UnetPlusPlus"
            else f". Channels {decoder['decoder_channels']}: high-resolution layers eat most of the latency and VRAM"
        )
        d.add("Decoder", arch, evidence, "a skip at every scale and a full-resolution output keep thin edges" + extra)
        d.reject("FPN / Segformer decoder", "predicts at 1/4 resolution and upsamples x4, while the objects here are thin")
    else:
        arch = "UPerNet" if a.budget == "relaxed" and (n_cls >= 5 or rel_d[2] > 0.5) else "FPN"
        decoder = {"decoder_channels": 128} if arch == "UPerNet" else SLIM_FPN if small_target else {}
        d.add(
            "Decoder",
            arch,
            evidence,
            "objects are well represented at 1/4 resolution; the 1/2 and 1/1 layers of a Unet would only cost latency and VRAM"
            if arch == "FPN"
            else "many classes / a wide scale range: pyramid pooling gathers scene context",
        )
        d.reject(
            "Unet / Unet++",
            "at this object size a full-resolution decoder is slower without a clear gain; the first thing to try if boundaries are not good enough",
        )

    # Loss
    loss = [{"name": "ce", "weight": 1.0, "smoothing": 0.0 if fine else 0.05}] if mode == "multiclass" else [{"name": "bce", "weight": 1.0}]
    if fg < 0.02:
        loss[0] = {"name": "focal", "weight": 1.0 if mode == "multiclass" else 5.0, "gamma": 2.0}
        alpha, beta = {"fn": (0.3, 0.7), "fp": (0.7, 0.3), "balanced": (0.5, 0.5)}[a.cost]
        loss.append(
            {"name": "dice", "weight": 1.0} if a.cost == "balanced" else {"name": "tversky", "weight": 1.0, "alpha": alpha, "beta": beta}
        )
        d.add(
            "Loss (main)",
            f"focal + {loss[1]['name']}",
            f"foreground is {100 * fg:.2f}% of pixels",
            "background dominates: focal silences easy pixels, the region loss measures overlap directly"
            + (
                ""
                if a.cost == "balanced"
                else f". alpha weighs FP, beta weighs FN: {'misses' if a.cost == 'fn' else 'false alarms'} were declared more expensive"
            ),
        )
    else:
        loss.append({"name": "dice", "weight": 1.0})
        d.add(
            "Loss (main)",
            f"{loss[0]['name']} + dice",
            f"foreground is {100 * fg:.1f}% of pixels",
            "CE/BCE gives calibrated, stable gradients and Dice optimizes what the metric measures",
        )
        d.reject("Focal", "foreground is frequent enough; focal would hurt calibration and make threshold selection harder")
    if thin > 0.3:
        loss.append({"name": "skeleton_recall", "weight": 1.0})
        d.add(
            "Loss (topology)",
            "+ skeleton_recall",
            f"{100 * thin:.0f}% of the foreground is thin/elongated",
            "Dice barely punishes a broken line; skeleton recall protects continuity. Unlike clDice the skeleton is computed on the CPU, so it costs no VRAM",
        )
    elif s.get("components_per_image_p50_p95", [0, 0])[1] >= 3 and (s.get("size_variation_p50") or 0) > 8:
        loss.append({"name": "cc_dice", "weight": 0.5})
        d.add(
            "Loss (instances)",
            "+ cc_dice",
            f"the largest object in an image is {s['size_variation_p50']:.0f}x the smallest (median)",
            "global Dice is dominated by large objects; per-component Dice gives small ones an equal say",
        )
    if a.boundary:
        loss.append({"name": "boundary", "weight": 0.05})
        d.add(
            "Loss (boundary)",
            "+ boundary (0.05)",
            "boundary accuracy was declared critical",
            "penalizes by distance to the contour; used as a small extra term",
        )

    aux = s["empty_ratio"] > 0.3
    if aux:
        d.add(
            "Auxiliary head",
            "image-level presence (aux_cls)",
            f"{100 * s['empty_ratio']:.0f}% of masks are empty",
            "false positives on empty images are the most expensive production error; a presence probability is a cheap gate",
        )
    freqs = [f for f in s["class_image_freq"].values() if f > 0]
    oversample = bool(freqs) and (max(freqs) / min(freqs) > 5 or aux)
    if oversample:
        d.add(
            "Sampling",
            "square-root inverse frequency",
            f"class frequency ratio {max(freqs) / min(freqs):.0f}x, empty {100 * s['empty_ratio']:.0f}%",
            "rare classes show up in batches; full balancing would memorize the same few images",
        )
    alternative = ("FPN", SLIM_FPN) if arch.startswith("Unet") else ("Unet", SLIM_UNET)
    return dict(
        model=dict(arch=arch, encoder=encoder, pretrained=True, decoder=dict(decoder), aux_cls=aux),
        loss=loss,
        size=[size, size],
        resize="tile" if tile else "letterbox",
        oversample=oversample,
        batch=16 if size <= 384 else 8 if size <= 768 else 4,
        metric="dice",
        pairs=[(arch, decoder), alternative],
    )


# ---------------------------------------------------------------- classification
def classification(rep, a, d):
    c, n, mode, k = rep["classification"], rep["n_images"], a.meta["mode"], len(rep["classes"])
    imbalance, long50 = c["imbalance"], rep["image"]["long_side_p5_p50_p95"][1]
    size = {"tight": 224, "mid": 256, "relaxed": 384}[a.budget]
    if long50 < size:
        size = min(size, round_up(long50))
    d.add(
        "Input",
        f"{size}x{size} letterbox",
        f"median long side {long50:.0f} px",
        "keeps the aspect ratio. If the deciding detail is small (e.g. a micro crack), resolution helps more than a bigger encoder: also try 1.5x",
    )
    encoder = pick_encoder(a, d, False, n < 1000)
    if mode == "binary":
        ratio = c["positive_ratio"]
        d.add(
            "Activation",
            "sigmoid, 1 logit",
            f"2 classes (positive: {c['positive']}, {100 * ratio:.1f}%)",
            "the threshold can follow the FP/FN cost; a 2-way softmax locks it to argmax",
        )
        if ratio < 0.2:
            weight = round(min(10.0, math.sqrt((1 - ratio) / max(ratio, 1e-4))), 1)
            loss = [{"name": "bce", "pos_weight": weight}]
            d.add(
                "Loss",
                f"BCE (pos_weight={weight})",
                f"positives are {100 * ratio:.1f}%",
                "square-root weighting: full inverse frequency distorts probabilities and floods you with false alarms; threshold tuning does the rest",
            )
        else:
            loss = [{"name": "bce", "smoothing": 0.05}]
            d.add(
                "Loss",
                "BCE + label smoothing 0.05",
                f"imbalance {imbalance}x",
                "balanced enough; focal or weighting would only hurt calibration",
            )
    elif mode == "multilabel":
        d.add(
            "Activation",
            f"sigmoid, {k} logits",
            f"{c['labels_per_image']} labels per image",
            "labels are independent events; softmax would force them to sum to 1",
        )
        loss = [{"name": "asl", "asl_gamma_neg": 4.0, "asl_gamma_pos": 0.0, "asl_clip": 0.05}]
        d.add(
            "Loss",
            "Asymmetric Loss (timm)",
            f"negatives per positive ~{k / max(c['labels_per_image'], 0.1):.0f}, class imbalance {imbalance}x",
            "suppresses easy negatives harder than positives; with BCE they take over the gradient",
        )
        d.reject("BCE", "still run it as the first baseline: with few, balanced classes it matches ASL and is better calibrated")
    else:
        d.add("Activation", f"softmax, {k} logits", "one label per image", "classes are mutually exclusive")
        if imbalance > 5:
            loss = [{"name": "ce", "logit_adjust_tau": 1.0, "smoothing": 0.05}]
            d.add(
                "Loss",
                "CE + logit adjustment (tau=1)",
                f"most/least frequent class: {imbalance}x",
                "the log-prior is added in training only: it targets mean per-class accuracy without the memorization of weighted CE",
            )
            d.reject("Inverse-frequency weighted CE", "unstable under strong imbalance; memorizes a few heavily weighted samples")
            d.notes.append(
                "If production has the same class distribution as training and overall accuracy matters, also try tau=0: logit adjustment was chosen for balanced accuracy."
            )
        else:
            loss = [{"name": "ce", "smoothing": 0.1}]
            d.add("Loss", "CE + label smoothing 0.1", f"imbalance {imbalance}x", "well balanced; anything more complex is unnecessary")
    drop_path = 0.1 if any(x in encoder for x in ("convnext", "efficientnetv2")) else 0.0
    return dict(
        model=dict(arch="timm", encoder=encoder, pretrained=True, drop=0.2 if n < 2000 else 0.1, drop_path=drop_path),
        loss=loss,
        size=[size, size],
        resize="letterbox",
        oversample=imbalance > 20 and mode != "multiclass",
        batch=32 if size <= 256 else 16,
        metric="macro_f1",
        pairs=[("timm", {})],
    )


# ---------------------------------------------------------------- detection / instance segmentation
def detection(rep, a, d):
    s, n, instance = rep["detection"], rep["n_images"], a.meta["task"] == "instance"
    long50 = rep["image"]["long_side_p5_p50_p95"][1]
    p10, p50 = max(s["rel_size_p10_p50_p90"][0] or 0.05, 1e-4), s["rel_size_p10_p50_p90"][1] or 0.1
    many = s["boxes_per_image_p50_p95_max"][1]
    need, cap = 10 / p10, {"cpu": 512, "edge": 640, "gpu": 960, "offline": 1280}[a.target]
    size = round_up(min(max(need, 320), long50 * 1.1), 64)
    tile = size > cap and long50 > 1.5 * cap
    size = 640 if tile else min(size, cap)
    p10_px = p10 * (long50 if tile else size)
    tiny = p10_px < 16
    d.add(
        "Activation",
        "sigmoid (independent per class)",
        f"{len(rep['classes'])} classes",
        "background is not a class: no score above the threshold means no object. Softmax would need a background channel and worsen the imbalance",
    )
    evidence = f"p10/p50 box size is {100 * p10:.1f}%/{100 * p50:.1f}% of the long side, p95 {many:.0f} objects per image, {100 * s['crowded_ratio']:.0f}% crowded"
    wants_compact = a.target == "cpu" or (a.max_params and a.max_params < 25) or (tiny and many > 100)
    compact = not instance and (a.route == "compact" or (a.route == "auto" and wants_compact))
    out = dict(
        oversample=False, batch=8, metric="map", size=[size, size], resize="tile" if tile else "letterbox", pairs=[("centernet", SLIM_FPN)]
    )
    if compact:
        encoder = pick_encoder(a, d, True, n < 1000)
        d.add(
            "Architecture",
            "timm encoder + smp FPN, stride-4 center heatmap (NMS-free)",
            evidence,
            "a single 1/4-resolution output separates small and dense objects; a few million parameters and only standard ONNX operators"
            + (". DETR decoders are expensive on CPU" if a.target == "cpu" else ""),
        )
        loss = [{"name": "heatmap_focal", "weight": 1.0}, {"name": "giou", "weight": 5.0}] + (
            [{"name": "nwd", "weight": 2.0}] if tiny else []
        )
        d.add(
            "Loss",
            "center focal + GIoU" + (" + NWD" if tiny else ""),
            f"p10 box is ~{p10_px:.0f} px at the input",
            "focal: positive pixels are very rare; GIoU optimizes the box as a whole"
            + ("; NWD: below 16 px a 1-2 px shift zeroes IoU, NWD keeps a gradient" if tiny else ""),
        )
        d.reject(
            "RF-DETR (COCO-pretrained)",
            "not chosen because of the budget/target; with a GPU it usually reaches a higher mAP, so do compare",
        )
        out.update(model=dict(arch="centernet", encoder=encoder, pretrained=True, decoder=dict(SLIM_FPN)), loss=loss)
    else:
        size_name = {"tight": "nano", "mid": "small", "relaxed": "medium"}[a.budget]
        d.add(
            "Architecture",
            f"RF-DETR{'-Seg' if instance else ''} {size_name}",
            evidence,
            "the whole model is COCO-pretrained, not just the encoder: the strongest start on little data. NMS-free, so latency does not depend on object count. N/S/M/L are Apache-2.0",
        )
        d.add(
            "Pretraining",
            "DINOv2 backbone + COCO",
            "downloaded by the rfdetr library",
            "the detection head is pretrained too, so it converges faster than an ImageNet encoder with a fresh head",
        )
        d.add(
            "Loss",
            "built in: IoU-aware BCE + L1 + GIoU" + (" + mask losses" if instance else ""),
            "Hungarian matching",
            "one-to-one matching was tuned with these losses; adding external ones breaks the matching",
        )
        if tiny:
            d.notes.append(
                "The p10 box is below 16 px at the input and RF-DETR N-L use a single 1/16 scale: raise the resolution, tile, or compare with D-FINE (starts at stride 8) or --route compact."
            )
        d.reject(
            "Compact timm+smp",
            "only the encoder is pretrained; mAP is usually lower on diverse scenes, but it uses the least VRAM (--route compact)",
        )
        d.reject("Ultralytics YOLO", "AGPL-3.0: closed-source products need a paid license")
        out.update(
            model=dict(arch="centernet", encoder=ENCODERS["mnv4_m"][0], pretrained=True, decoder={}),
            loss=[{"name": "heatmap_focal"}, {"name": "giou"}],
            rfdetr=dict(size=size_name),
            route="rfdetr",
        )
    choice = (
        (f"{size}x{size}" + (" tiles" if tile else ""))
        if compact
        else "model default" + (f"; try ~{round_up(need, 64)} px for the small objects" if tiny else "")
    )
    d.add("Input", choice, f"p10 box {100 * p10:.1f}%", "keeps the side of the p10 box at ~10 px or more")
    return out


# ---------------------------------------------------------------- keypoints
def keypoints(rep, a, d):
    k = rep["keypoints"]
    n, names, per_image = k["instances"], k["names"], k["instances_per_image_p50_p95"][1]
    multi = per_image > 1
    if (multi and a.route != "compact") or a.route == "rfdetr":
        d.add(
            "Architecture",
            "RF-DETR Keypoint (Preview), single pass",
            f"p95 {per_image:.0f} objects per image",
            "detection and keypoints together; latency does not grow with object count; learns per-keypoint uncertainty from the data, so no hand-set OKS sigmas. Apache-2.0, labeled 'preview'",
        )
        d.add(
            "Activation / Loss",
            "built in: coordinate regression + NLL",
            "custom skeleton",
            "no heatmap and no softmax; leave the loss weights alone",
        )
        d.reject(
            "Detector + cropped SimCC (--route compact)",
            "can be lighter and more precise with few objects, but its cost grows with every object",
        )
        return dict(
            route="rfdetr",
            rfdetr={"size": "preview"},
            metric="pck@0.05",
            size=[256, 256],
            resize="letterbox",
            oversample=False,
            batch=8,
            model=dict(arch="simcc", encoder=ENCODERS["mnv4_m"][0], pretrained=True),
            loss=[{"name": "simcc"}],
            pairs=[("simcc", {})],
        )
    simcc = a.budget == "tight" or a.target == "cpu" or n > 5000
    encoder = pick_encoder(a, d, False, n < 1000)
    if simcc:
        d.add(
            "Head",
            "SimCC (separate 1D classification for x and y)",
            f"{n} instances, budget={a.budget}",
            "no decoder and no heatmap: least VRAM and latency, half-pixel bins",
        )
        d.add(
            "Activation / Loss",
            "softmax per axis + KL (Gaussian soft labels)",
            f"{len(names)} keypoints",
            "each axis has one correct position: positions compete, keypoints are independent",
        )
        d.reject("Heatmap + DSNT", "keeps spatial structure, so it may generalize better on very little data (under ~1000 instances)")
    else:
        d.add(
            "Head",
            "smp FPN heatmap (1/4) + DSNT soft-argmax",
            f"only {n} instances",
            "a convolutional head does not memorize positions, so it generalizes from little data; the coordinate loss teaches sub-pixel precision",
        )
        d.add(
            "Activation / Loss",
            "spatial softmax + coordinate L2 + JS",
            f"{len(names)} keypoints",
            "each keypoint has one location: probability sums over positions, not over keypoints",
        )
        d.reject("SimCC", "faster; the first alternative once there is more data or a tighter budget")
    pairs = ", ".join(f"{names[i]}<->{names[j]}" for i, j in k["flip_pairs"][:3])
    d.add(
        "Mirroring",
        f"{len(k['flip_pairs'])} left/right pairs are swapped",
        pairs or "no pairs found",
        "without the swap, mirrored images carry wrong labels" if pairs else "pairs unknown: horizontal flip disabled",
    )
    size = [384, 384] if a.budget == "relaxed" else [256, 256]
    model = dict(arch="simcc" if simcc else "FPN", encoder=encoder, pretrained=True)
    if not simcc:
        model["decoder"] = dict(SLIM_FPN)
    return dict(
        model=model,
        loss=[{"name": "simcc"}] if simcc else [{"name": "dsnt", "sigma": 2.0}],
        size=size,
        resize="letterbox",
        oversample=False,
        batch=32,
        metric="pck@0.05",
        crop=bool(rep.get("detection", {}).get("boxes")) and multi,
        pairs=[("simcc", {})] if simcc else [("FPN", SLIM_FPN), ("simcc", {})],
    )


TASKS = {
    "segmentation": segmentation,
    "classification": classification,
    "detection": detection,
    "instance": detection,
    "keypoints": keypoints,
}


# ---------------------------------------------------------------- shared decisions
def shared(rep, a, d, r):
    """Split, augmentation, threshold and optimization. Returns the config dict."""
    task, n, g, mode = a.meta["task"], rep["n_images"], rep["groups"], a.meta["mode"]
    split, leaks = g["existing_split"], g["existing_split_leaks"]
    if leaks:
        d.notes.insert(
            0,
            "The existing split LEAKS and is ignored (use_existing_split: false). Do not compare with earlier scores; they were inflated.",
        )
        split = {}
    if split.get("val"):
        d.add(
            "Split",
            "existing train/val" + ("/test" if split.get("test") else ""),
            str(split),
            "your split is kept; no leakage between groups was found",
        )
    else:
        kind = "StratifiedGroupKFold" if g["n_groups"] < n else "StratifiedKFold"
        d.add(
            "Split",
            f"{kind}(5)",
            f"{g['n_groups']} groups / {n} images (source: {g['source']})",
            "frames of one source in both train and val inflate the score; stratified by the rarest class in each image",
        )
    if g["hint"] and not g["source"]:
        d.notes.append("Grouping is NOT VERIFIED: see the leakage-risk warning.")
    if n < 500:
        d.notes.append(f"Only {n} images: a single-fold score is mostly luck. Run all 5 folds and report mean ± std.")

    native, box_task = r.get("route") != "rfdetr", task in ("detection", "instance")
    no_pairs = task == "keypoints" and not a.meta.get("flip_pairs")
    aug = dict(
        hflip=not (a.no_hflip or no_pairs),
        vflip=a.orientation_free,
        rot90=a.orientation_free,
        rotate=0 if box_task else 45 if a.orientation_free else 10,
        scale=[0.85, 1.3] if task == "classification" else [0.8, 1.25],
        translate=0.06,
        color=0.2 if rep["image"]["grayscale_ratio"] < 0.9 else 0.15,
        blur=0.1,
        noise=0.1,
        jpeg=0.15,
        cutout=0.2 if task == "classification" else 0.0,
    )
    if native:
        d.add(
            "Augmentation",
            ", ".join(f"{k}={v}" for k, v in aug.items() if v),
            f"{100 * rep['image']['grayscale_ratio']:.0f}% grayscale images",
            "mimics what can happen in production; anything that breaks meaning (mirrored text, vertical flips of oriented anatomy) stays off"
            + ("; free rotation is OFF: axis-aligned boxes inflate when rotated, which lowers mAP at high IoU" if box_task else ""),
        )
    if mode != "multiclass" and task in ("segmentation", "classification"):
        beta = {"fn": 2, "fp": 0.5, "balanced": 1}[a.cost]
        d.add(
            "Decision threshold",
            f"maximizes F{beta:g} on val, per class",
            f"expensive error: {a.cost}",
            "0.5 is rarely right on imbalanced data; the value is stored in meta.json and read from there in production",
        )

    steps = 4000 if n < 1000 else 8000 if n < 5000 else 15000
    epochs = int(min(150, max(12, round(steps * r["batch"] / max(n * 0.7, 1)))))
    lr, mult = (4e-4, 0.2) if any(x in r["model"]["encoder"] for x in ("convnext", "vit")) else (1e-3, 0.3)
    if native:
        d.add(
            "Optimization",
            f"AdamW lr={lr}, encoder x{mult}, warmup+cosine, EMA, AMP",
            f"{n} images -> {epochs} epochs (~{steps} steps)",
            "a pretrained encoder wants a small LR, a fresh decoder a large one; EMA damps score noise on small val sets",
        )
    else:
        epochs = min(epochs, 60)
        d.add(
            "Augmentation / Optimization",
            f"rfdetr defaults, {epochs} epochs, EMA, early stopping",
            f"{n} images",
            "the library's LR, multi-scale and augmentation settings were tuned together with COCO pretraining; get a baseline with them first",
        )

    test_fold = 4 if not split.get("test") and n >= 500 and g["n_groups"] >= 5 else None
    data = dict(
        size=r["size"],
        resize=r["resize"],
        workers=4,
        fold=0,
        n_folds=5,
        test_fold=test_fold,
        use_existing_split=not leaks,
        oversample=r["oversample"],
        aug=aug,
    )
    if task == "keypoints":
        data.update(crop=r.get("crop", False), crop_pad=1.25)
    if r["resize"] == "tile":
        data["tile_fg_prob"] = 0.6
    train = dict(
        epochs=epochs,
        batch_size=min(r["batch"], max(2, n // 10)),
        accum=1 if r["batch"] >= 8 else 2,
        lr=lr,
        encoder_lr_mult=mult,
        weight_decay=0.05,
        warmup_epochs=1 if n > 2000 else 3,
        ema=0.999,
        clip=1.0,
        amp="auto",
        patience=max(10, epochs // 5),
        freeze_epochs=0,
    )
    if task == "classification" and mode == "multiclass" and n > 2000:
        train.update(mixup=0.1, cutmix=0.5, mix_prob=0.5)
    cfg = dict(
        task=task, mode=mode, classes=a.meta["classes"], manifest=str(Path(a.analysis) / "manifest.jsonl"), out_dir=a.run_dir, seed=42
    )
    if a.meta.get("negative_class"):
        cfg["negative_class"] = a.meta["negative_class"]
    if a.meta.get("keypoint_names"):
        cfg.update(keypoint_names=a.meta["keypoint_names"], flip_pairs=a.meta.get("flip_pairs", []))
    cfg.update(
        metric=r["metric"],
        threshold_beta={"fn": 2.0, "fp": 0.5, "balanced": 1.0}[a.cost],
        data=data,
        model=r["model"],
        loss=r["loss"],
        train=train,
    )
    if r.get("rfdetr"):
        cfg["rfdetr"] = r["rfdetr"]
    return cfg


def benchmark_candidates(d, r):
    """fast / balanced / accurate encoders with the chosen decoder + the chosen encoder with the alternative decoder."""
    if not d.encoder_row:
        return []
    seen, out = {(r["model"]["arch"], r["model"]["encoder"])}, []
    for i, (arch, decoder) in enumerate(r["pairs"]):
        for key in d.encoder_row if i == 0 else [d.encoder_row[d.tier]]:
            name = ENCODERS[key][0]
            if (arch, name) not in seen:
                seen.add((arch, name))
                out.append(dict(arch=arch, encoder=name, **({"decoder": dict(decoder)} if decoder else {})))
    return out


def render(a, d, rep, entry):
    latency = f" ({a.latency_ms} ms)" if a.latency_ms else " (no latency given: assumed)"
    md = [
        f"# Decision: {a.meta['task']} / {a.meta['mode']}",
        f"Constraints: target={a.target}, budget={a.budget}{latency}, expensive error={a.cost}\n",
        "| Component | Choice | Evidence in the data | Why |",
        "|---|---|---|---|",
    ]
    md += ["| " + " | ".join(str(x).replace("|", "/") for x in row) + " |" for row in d.rows]
    if d.rejected:
        md += ["\n## Rejected options"] + [f"- **{x}**: {y}" for x, y in d.rejected]
    notes = list(dict.fromkeys(d.notes + rep["warnings"]))
    if notes:
        md += ["\n## Risks and things to verify"] + [f"- {x}" for x in notes]
    return "\n".join([*md, f"\nTraining script: `{entry}` | config: `{a.out}`"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("analysis", help="output folder of analyze_dataset.py")
    ap.add_argument(
        "--target", choices=list(TIERS), default="gpu", help="cpu | edge (Jetson etc.) | gpu (server) | offline (batch processing)"
    )
    ap.add_argument("--latency-ms", type=float, help="model budget per image on the target hardware")
    ap.add_argument("--budget", choices=BUDGETS, help="set directly instead of --latency-ms")
    ap.add_argument("--no-dino", action="store_true", help="do not use DINOv3-licensed weights")
    ap.add_argument(
        "--cost",
        choices=["fn", "fp", "balanced"],
        default="balanced",
        help="which error is more expensive: misses (fn) or false alarms (fp)",
    )
    ap.add_argument("--boundary", action="store_true", help="boundary accuracy is critical (measurement, surgery, cutting)")
    ap.add_argument("--orientation-free", action="store_true", help="images have no up/down (microscopy, satellite, top view)")
    ap.add_argument("--no-hflip", action="store_true", help="left/right carries meaning (text, arrows, lateral anatomy)")
    ap.add_argument("--route", choices=["auto", "compact", "rfdetr"], default="auto")
    ap.add_argument("--max-params", type=float, help="in millions")
    ap.add_argument("--run-dir", default="runs/exp1")
    ap.add_argument("--out", default="config.yaml")
    a = ap.parse_args()
    folder = Path(a.analysis)
    with open(folder / "report.json", encoding="utf-8") as f:
        rep = json.load(f)
    with open(folder / "dataset.json", encoding="utf-8") as f:
        a.meta = json.load(f)
    if not a.budget:
        tight, mid = LATENCY_LIMITS[a.target]
        a.budget = "mid" if a.latency_ms is None else "tight" if a.latency_ms <= tight else "mid" if a.latency_ms <= mid else "relaxed"
    d = Decision()
    r = TASKS[a.meta["task"]](rep, a, d)
    cfg = shared(rep, a, d, r)
    if candidates := benchmark_candidates(d, r):
        cfg["candidates"] = candidates
    entry = "train_rfdetr.py" if r.get("route") == "rfdetr" else "train.py"
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(
            f"# generated by recommend.py: target={a.target}, budget={a.budget}, cost={a.cost}\n# train with: python {entry} --config {Path(a.out).name}\n"
        )
        yaml.dump(cfg, f, Dumper=NoAlias, allow_unicode=True, sort_keys=False)
    text = render(a, d, rep, entry)
    (folder / "decision.md").write_text(text, encoding="utf-8")
    print(text)


class NoAlias(yaml.SafeDumper):
    """Plain YAML without &anchors, so the config stays easy to edit."""

    def ignore_aliases(self, data):
        return True


if __name__ == "__main__":
    main()
