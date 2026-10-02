"""Training objectives of PianoLite.

Onset and offset (triangular soft targets) use a balanced BCE with online hard-negative
mining: 0.50 x mean BCE over the target support (target > 0), 0.25 x mean over all
background cells, and 0.25 x mean over the hardest `hard_negative_fraction` of the
background cells. Group means keep the optimum of a 0.5 shoulder target at 0.5, unlike a
BCE positive weight.

Key hold uses support-balanced BCE (positive and background means weighted equally) or,
in the PianoVAM in-domain recipe, plain BCE. MIDI velocity is regressed as v / 127 with a
mean squared error masked to exact onset cells. The fingering head is trained with an
11-class cross-entropy (ten fingers and background, background weight 0.05, unknown
cells ignored).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

TASK_WEIGHTS = {"onset": 2.0, "frame": 1.0, "offset": 1.0, "velocity": 1.0}


def _group_mean(element_loss: torch.Tensor, mask: torch.Tensor):
    mask = mask.to(element_loss.dtype)
    count = mask.sum()
    return (element_loss * mask).sum() / count.clamp_min(1.0), (count > 0).to(element_loss.dtype)


def balanced_support_bce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean BCE inside the target support and inside the background, averaged."""
    element_loss = F.binary_cross_entropy_with_logits(logits, targets.float(), reduction="none")
    support = targets > 0
    support_mean, support_present = _group_mean(element_loss, support)
    background_mean, background_present = _group_mean(element_loss, ~support)
    return (support_present * support_mean + background_present * background_mean) / (support_present + background_present)


def balanced_support_ohem_bce(logits: torch.Tensor, targets: torch.Tensor,
                              hard_negative_fraction: float = 0.10) -> torch.Tensor:
    """0.50 support + 0.25 background + 0.25 hardest background fraction."""
    logits = torch.clamp(logits, min=-20, max=20)
    element_loss = F.binary_cross_entropy_with_logits(logits, targets.float(), reduction="none")
    support = targets > 0
    background = ~support
    numerator = element_loss.new_zeros(())
    denominator = element_loss.new_zeros(())
    for weight, mask in ((0.50, support), (0.25, background)):
        mean, present = _group_mean(element_loss, mask)
        numerator = numerator + weight * present * mean
        denominator = denominator + weight * present
    base = numerator / denominator.clamp_min(torch.finfo(element_loss.dtype).eps)
    negatives = element_loss[background]
    if negatives.numel() == 0:
        hard = element_loss.new_zeros(())
    else:
        count = max(1, int(math.ceil(negatives.numel() * hard_negative_fraction)))
        hard = torch.topk(negatives, count, largest=True, sorted=False).values.mean()
    return 0.75 * base + 0.25 * hard


def masked_velocity_mse(predictions: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(dtype=predictions.dtype)
    denominator = mask.sum()
    if denominator.item() == 0:
        return predictions.sum() * 0.0
    return (mask * (targets - predictions).square()).sum() / denominator


def transcription_loss(logits: torch.Tensor, targets: torch.Tensor, frame_loss_mode: str = "balanced_support",
                       hard_negative_fraction: float = 0.10, weights: dict = TASK_WEIGHTS):
    """logits [N, 4, 88]; targets [N, 5, 88] (onset, key hold, offset, velocity, velocity mask)."""
    onset = balanced_support_ohem_bce(logits[:, 0], targets[:, 0], hard_negative_fraction)
    if frame_loss_mode == "balanced_support":
        frame = balanced_support_bce(torch.clamp(logits[:, 1], min=-20, max=20), targets[:, 1])
    elif frame_loss_mode == "plain_bce":
        frame = F.binary_cross_entropy_with_logits(logits[:, 1], targets[:, 1])
    else:
        raise ValueError(f"frame_loss_mode must be balanced_support|plain_bce, got {frame_loss_mode!r}")
    offset = balanced_support_ohem_bce(logits[:, 2], targets[:, 2], hard_negative_fraction)
    velocity = masked_velocity_mse(logits[:, 3], targets[:, 3], targets[:, 4])
    parts = {"onset": onset, "frame": frame, "offset": offset, "velocity": velocity}
    return sum(weights[k] * v for k, v in parts.items()), parts


def fingering_loss(finger_logits: torch.Tensor, finger_targets: torch.Tensor, background_weight: float = 0.05):
    """finger_logits [B, T, 88, 11]; finger_targets [B, T, 88] with 0 background, 1-10 fingers,
    255 ignored. Returns (loss, number of finger cells, number predicted correctly)."""
    targets = finger_targets.long()
    weight = finger_logits.new_ones(11)
    weight[0] = background_weight
    loss = F.cross_entropy(finger_logits.reshape(-1, 11).float(), targets.reshape(-1),
                           weight=weight, ignore_index=255)
    with torch.no_grad():
        labelled = (targets >= 1) & (targets <= 10)
        count = int(labelled.sum().item())
        correct = int((finger_logits.argmax(dim=-1)[labelled] == targets[labelled]).sum().item())
    return loss, count, correct
