"""Per-tile losses (shape (B,)); the batch loss is their mean.

bce_dice           : team baseline = pixel-mean BCE + soft Dice
thin_weighted      : same, but in the BCE term every thin-crack pixel (width <= 3 px) counts `w` times.
                     The weighted BCE is normalised by the tile's total weight, the Dice term is unchanged.
                     w = 1 is exactly bce_dice.
weighted_bce_dice  : the same weighting applied to another region (all crack pixels, or thin cracks plus a band)
focal_dice         : focal loss instead of BCE (control: generic hard-pixel weighting)
"""
import torch
import torch.nn.functional as F


def soft_dice(logit, y):
    p = torch.sigmoid(logit)
    inter = (p * y).sum((1, 2, 3))
    return 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)


def bce_dice(logit, y):
    bce = F.binary_cross_entropy_with_logits(logit, y, reduction="none").mean((1, 2, 3))
    return bce + soft_dice(logit, y)


def thin_weighted(logit, y, thin, w):
    wt = 1 + (w - 1) * thin
    bce = (wt * F.binary_cross_entropy_with_logits(logit, y, reduction="none")).sum((1, 2, 3)) / wt.sum((1, 2, 3))
    return bce + soft_dice(logit, y)


def weighted_bce_dice(logit, y, region, w):
    """generalisation of thin_weighted: pixels in `region` (0/1 mask) count w times in the BCE term.
    region = thin mask -> thin_weighted; region = crack mask -> plain positive-class weighting."""
    return thin_weighted(logit, y, region, w)


def focal_dice(logit, y, gamma=2.0):
    """focal loss (Lin et al. 2017, gamma=2, no alpha) in place of BCE, plus the same soft Dice"""
    bce = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
    p_t = torch.exp(-bce)
    return ((1 - p_t) ** gamma * bce).mean((1, 2, 3)) + soft_dice(logit, y)
