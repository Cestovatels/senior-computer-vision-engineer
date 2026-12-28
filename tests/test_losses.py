"""Every loss: finite value and gradient, lower for a good prediction, finite on empty masks."""

import numpy as np
import pytest
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from data import seg_extras
from losses import ClsLoss, SegLoss

B, H, W = 2, 64, 64
SEG_LOSSES = ["ce", "focal", "dice", "jaccard", "tversky", "lovasz", "skeleton_recall", "cc_dice", "boundary"]


def make_batch(mode, n):
    layers = np.zeros((B, H, W, n), np.uint8)
    for b in range(B):
        for c in range(n):
            y, x = 10 + 12 * c, 8 + 10 * b
            layers[b, y : y + 8, x : x + 30, c] = 1
            layers[b, 50:53, 5 + 15 * c : 9 + 15 * c, c] = 1
    extras = [seg_extras(m, n, {"skeleton", "regions", "sdm"}) for m in layers]
    batch = {k: torch.stack([e[k] for e in extras]) for k in extras[0]}
    if mode == "multilabel":
        target = torch.from_numpy(layers.transpose(0, 3, 1, 2)).contiguous()
        good = target.float() * 12 - 6
    else:
        target = torch.zeros(B, H, W, dtype=torch.long)
        for c in range(n):
            target[torch.from_numpy(layers[..., c] > 0)] = c + 1
        target[:, 0] = 255  # ignore
        clean = target * (target < 255)
        good = (clean == 1)[:, None].float() * 12 - 6 if mode == "binary" else F.one_hot(clean, n + 1).permute(0, 3, 1, 2).float() * 12 - 6
    batch.update(mask=target, present=torch.ones(B, n))
    return batch, good


@pytest.mark.parametrize("mode,n", [("binary", 1), ("multiclass", 3), ("multilabel", 3)])
@pytest.mark.parametrize("name", SEG_LOSSES)
def test_segmentation_loss(mode, n, name):
    torch.manual_seed(0)
    batch, good = make_batch(mode, n)
    crit = SegLoss(dict(mode=mode, classes=["a"] * n, model={}, loss=[dict(name=name)]))
    logits = torch.randn(B, n + (mode == "multiclass"), H, W, requires_grad=True)
    bad_loss, _ = crit({"logits": logits}, batch)
    bad_loss.backward()
    assert torch.isfinite(bad_loss) and torch.isfinite(logits.grad).all()
    assert crit({"logits": good}, batch)[0] < bad_loss
    empty = {k: v * 0 for k, v in batch.items()}
    assert torch.isfinite(crit({"logits": logits.detach()}, empty)[0])


@pytest.mark.parametrize("name", ["bce", "asl", "poly", "twoway", "zlpr", "db", "focal"])
def test_multilabel_loss(name):
    torch.manual_seed(0)
    crit = ClsLoss(dict(mode="multilabel", classes=list("abcd"), loss=[dict(name=name)]), [5, 10, 20, 40], 60)
    z, y = torch.randn(8, 4, requires_grad=True), (torch.rand(8, 4) > 0.6).float()
    loss, _ = crit({"logits": z}, {"label": y})
    loss.backward()
    assert torch.isfinite(z.grad).all() and crit({"logits": y * 12 - 6}, {"label": y})[0] < loss


def test_logit_adjustment_only_in_training():
    crit = ClsLoss(dict(mode="multiclass", classes=list("abcd"), loss=[dict(name="ce", logit_adjust_tau=1.0)]), [5, 10, 20, 400], 435)
    z, y = torch.randn(8, 4), torch.randint(0, 4, (8,))
    train = crit.train()({"logits": z}, {"label": y})[0]
    val = crit.eval()({"logits": z}, {"label": y})[0]
    assert torch.isclose(val, F.cross_entropy(z, y)) and not torch.isclose(train, val)


def test_smp_multiclass_focal_is_sigmoid():
    """Documents why losses.py has its own softmax focal. If this fails, smp changed and references/losses.md needs an update."""
    torch.manual_seed(0)
    z, t = torch.randn(2, 4, 8, 8), torch.randint(0, 4, (2, 8, 8))
    value = smp.losses.FocalLoss("multiclass", gamma=0.0)(z, t)
    sigmoid = torch.stack([F.binary_cross_entropy_with_logits(z[:, c], (t == c).float()) for c in range(4)]).mean()
    assert torch.isclose(value, sigmoid, atol=1e-5) and not torch.isclose(value, F.cross_entropy(z, t), atol=1e-2)
