"""Self-supervised objectives for temporal dot representations.

Design notes
------------
* Corruption (masking) is applied to the *model inputs only*. Targets are always
  the original (uncorrupted) features, so no target leakage occurs.
* Losses are computed only at randomly masked AND valid positions; padding never
  contributes (``valid_mask`` gates every mean).
* Randomness flows through a caller-supplied ``torch.Generator`` so that runs
  are reproducible under a fixed seed.
* The primary encoder is explicitly bidirectional masked modeling. Therefore the
  next-step heads are a *denoising / predictive proxy*, not strict forecasting:
  output at ``t`` has seen ``t+1`` during encoding. We document this and avoid
  requiring causal attention. An optional causal mask path is intentionally not
  wired in to keep the API stable.
* Temporal-order negatives are built by swapping two contiguous valid temporal
  blocks inside each trajectory's valid segment, preserving length and the
  padding pattern. This removes the cheap "count the padding" shortcut.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


@dataclass
class ObjectiveConfig:
    masked_sensor_weight: float = 1.0
    masked_action_weight: float = 1.0
    next_action_weight: float = 0.0
    next_sensor_weight: float = 0.0
    temporal_order_weight: float = 1.0
    sensor_mask_prob: float = 0.15
    action_mask_prob: float = 0.15

    def validate(self) -> None:
        weights = [
            self.masked_sensor_weight,
            self.masked_action_weight,
            self.next_action_weight,
            self.next_sensor_weight,
            self.temporal_order_weight,
        ]
        if any(w < 0 for w in weights):
            raise ValueError("All objective weights must be nonnegative")
        if all(w == 0 for w in weights):
            raise ValueError(
                "At least one objective weight must be positive; got all zeros"
            )
        if not (0.0 <= self.sensor_mask_prob <= 1.0):
            raise ValueError("sensor_mask_prob must be in [0, 1]")
        if not (0.0 <= self.action_mask_prob <= 1.0):
            raise ValueError("action_mask_prob must be in [0, 1]")


def validate_objective_config(config: ObjectiveConfig) -> None:
    config.validate()


def _force_one(
    valid_mask: torch.Tensor, generator: torch.Generator, device: torch.device
) -> torch.Tensor:
    """Return a boolean mask with exactly one valid timestep enabled per sample."""
    b, length = valid_mask.shape
    out = torch.zeros((b, length), dtype=torch.bool, device=device)
    for i in range(b):
        idx = valid_mask[i].nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            continue
        j = int(torch.randint(idx.numel(), (1,), generator=generator).item())
        out[i, idx[j].item()] = True
    return out


def apply_masking(
    features: torch.Tensor,
    valid_mask: torch.Tensor,
    sensor_indices: Sequence[int],
    action_indices: Sequence[int],
    config: ObjectiveConfig,
    generator: torch.Generator,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Corrupt sensor/action groups for masked reconstruction.

    Returns ``(corrupted_features, sensor_mask, action_mask)`` where the masks
    are ``[B, L]`` boolean tensors marking which timesteps had their sensor /
    action group zeroed (and were valid). When an active objective would
    otherwise produce zero eligible masked positions in a non-empty batch, a
    single valid position is force-masked deterministically via ``generator``.
    """
    device = features.device
    sensor_idx_t = torch.as_tensor(list(sensor_indices), device=device, dtype=torch.long)
    action_idx_t = torch.as_tensor(list(action_indices), device=device, dtype=torch.long)

    corrupted = features.clone()
    sensor_mask = torch.zeros(features.shape[:2], dtype=torch.bool, device=device)
    action_mask = torch.zeros(features.shape[:2], dtype=torch.bool, device=device)

    if config.masked_sensor_weight > 0 and len(sensor_indices) > 0:
        r = torch.rand(features.shape[:2], generator=generator, device=device)
        m = (r < config.sensor_mask_prob) & valid_mask
        if m.sum() == 0 and valid_mask.any():
            m = m | _force_one(valid_mask, generator, device)
        sensor_mask = m
        if m.any():
            tgt = corrupted[..., sensor_idx_t]
            tgt = tgt.masked_fill(m.unsqueeze(-1), 0.0)
            corrupted[..., sensor_idx_t] = tgt

    if config.masked_action_weight > 0 and len(action_indices) > 0:
        r = torch.rand(features.shape[:2], generator=generator, device=device)
        m = (r < config.action_mask_prob) & valid_mask
        if m.sum() == 0 and valid_mask.any():
            m = m | _force_one(valid_mask, generator, device)
        action_mask = m
        if m.any():
            tgt = corrupted[..., action_idx_t]
            tgt = tgt.masked_fill(m.unsqueeze(-1), 0.0)
            corrupted[..., action_idx_t] = tgt

    return corrupted, sensor_mask, action_mask


def compute_masked_reconstruction_losses(
    predictions: Dict[str, torch.Tensor],
    features: torch.Tensor,
    valid_mask: torch.Tensor,
    sensor_mask: torch.Tensor,
    action_mask: torch.Tensor,
    config: ObjectiveConfig,
    sensor_indices: Sequence[int],
    action_indices: Sequence[int],
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """Masked sensor/action reconstruction losses (MAE-style denoising).

    Reconstruction heads predict the *clean* sensor/action group at every
    timestep; the loss is averaged only over masked AND valid positions.
    """
    device = features.device
    sensor_idx_t = torch.as_tensor(list(sensor_indices), device=device, dtype=torch.long)
    action_idx_t = torch.as_tensor(list(action_indices), device=device, dtype=torch.long)

    losses: Dict[str, torch.Tensor] = {}
    total = torch.zeros((), device=device)

    if config.masked_sensor_weight > 0 and len(sensor_indices) > 0:
        target = features[..., sensor_idx_t]
        pred = predictions["sensor_reconstruction"]
        se = F.mse_loss(pred, target, reduction="none").sum(dim=-1)  # [B, L]
        m = sensor_mask & valid_mask
        if m.sum() > 0:
            loss = (se * m.float()).sum() / m.float().sum()
        else:
            loss = torch.zeros((), device=device)
        losses["masked_sensor"] = loss
        total = total + config.masked_sensor_weight * loss

    if config.masked_action_weight > 0 and len(action_indices) > 0:
        target = features[..., action_idx_t]
        pred = predictions["action_reconstruction"]
        se = F.mse_loss(pred, target, reduction="none").sum(dim=-1)
        m = action_mask & valid_mask
        if m.sum() > 0:
            loss = (se * m.float()).sum() / m.float().sum()
        else:
            loss = torch.zeros((), device=device)
        losses["masked_action"] = loss
        total = total + config.masked_action_weight * loss

    return losses, total


def compute_next_step_losses(
    predictions: Dict[str, torch.Tensor],
    features: torch.Tensor,
    valid_mask: torch.Tensor,
    config: ObjectiveConfig,
    sensor_indices: Sequence[int],
    action_indices: Sequence[int],
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """Next-step sensor/action prediction losses (denoising / predictive proxy).

    ``next_*[t]`` predicts the target at ``t+1``. The loss is computed only for
    adjacent valid tokens (``valid[t]`` and ``valid[t+1]``) so no post-state
    target leakage occurs and padding never contributes.
    """
    device = features.device
    sensor_idx_t = torch.as_tensor(list(sensor_indices), device=device, dtype=torch.long)
    action_idx_t = torch.as_tensor(list(action_indices), device=device, dtype=torch.long)

    losses: Dict[str, torch.Tensor] = {}
    total = torch.zeros((), device=device)

    if config.next_sensor_weight > 0 and len(sensor_indices) > 0:
        target = features[..., sensor_idx_t]  # [B, L, nS]
        pred = predictions["next_sensor"]  # [B, L, nS] predicts t+1
        pred_t = pred[:, :-1, :]
        tgt_t = target[:, 1:, :]
        se = F.mse_loss(pred_t, tgt_t, reduction="none").sum(dim=-1)  # [B, L-1]
        adj = valid_mask[:, :-1] & valid_mask[:, 1:]
        if adj.sum() > 0:
            loss = (se * adj.float()).sum() / adj.float().sum()
        else:
            loss = torch.zeros((), device=device)
        losses["next_sensor"] = loss
        total = total + config.next_sensor_weight * loss

    if config.next_action_weight > 0 and len(action_indices) > 0:
        target = features[..., action_idx_t]
        pred = predictions["next_action"]
        pred_t = pred[:, :-1, :]
        tgt_t = target[:, 1:, :]
        se = F.mse_loss(pred_t, tgt_t, reduction="none").sum(dim=-1)
        adj = valid_mask[:, :-1] & valid_mask[:, 1:]
        if adj.sum() > 0:
            loss = (se * adj.float()).sum() / adj.float().sum()
        else:
            loss = torch.zeros((), device=device)
        losses["next_action"] = loss
        total = total + config.next_action_weight * loss

    return losses, total


def make_temporal_order_batch(
    features: torch.Tensor,
    valid_mask: torch.Tensor,
    generator: torch.Generator,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build an original-vs-reordered batch for the temporal-order task.

    For each trajectory we swap two *contiguous valid* blocks inside its valid
    segment (preserving length and the padding pattern outside the segment). The
    returned batch concatenates the originals (label 0) and the reordered
    negatives (label 1). This avoids the trivial "count padding" shortcut.
    """
    b, length, f = features.shape
    device = features.device
    reordered = features.clone()

    for i in range(b):
        idx = valid_mask[i].nonzero(as_tuple=True)[0]
        if idx.numel() < 2:
            # Cannot form two blocks; leave unchanged (degenerate negative).
            continue
        start = int(idx[0].item())
        end = int(idx[-1].item()) + 1  # exclusive
        seg_len = end - start
        # Split point strictly inside the segment.
        r = int(torch.randint(seg_len - 1, (1,), generator=generator).item())
        split = start + r + 1
        block_a = features[i, start:split].clone()
        block_b = features[i, split:end].clone()
        reordered[i, start:end] = torch.cat([block_b, block_a], dim=0)

    aug_features = torch.cat([features, reordered], dim=0)
    aug_valid = torch.cat([valid_mask, valid_mask], dim=0)
    labels = torch.cat(
        [
            torch.zeros(b, dtype=torch.long, device=device),
            torch.ones(b, dtype=torch.long, device=device),
        ],
        dim=0,
    )
    return aug_features, aug_valid, labels


def compute_temporal_order_loss(
    predictions: Dict[str, torch.Tensor],
    labels: torch.Tensor,
    config: ObjectiveConfig,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    losses: Dict[str, torch.Tensor] = {}
    total = torch.zeros((), device=labels.device)
    if config.temporal_order_weight > 0:
        logits = predictions["temporal_order_logits"]
        loss = F.cross_entropy(logits, labels)
        losses["temporal_order"] = loss
        total = total + config.temporal_order_weight * loss
    return losses, total


def contrastive_status() -> Dict[str, object]:
    """Report the status of contrastive (InfoNCE) training for this milestone.

    Not enabled. Same-trajectory windows cannot be treated as automatic
    negatives: two windows drawn from one agent's life are positively related,
    not independent examples, so random pairs would inject false negatives.
    No validated identity-preserving negative sampler exists yet.

    References:
        - SimTS: https://arxiv.org/abs/2303.18205
        - SoftCLT: https://arxiv.org/abs/2312.16424

    Planned safe augmentations: small crop, partial feature masking, and
    physically reasonable noise only (no identity-preserving negatives yet).
    """
    return {
        "enabled": False,
        "rationale": (
            "Same-trajectory windows cannot be automatic negatives: two windows "
            "from one agent's life are positively related, so random pairing would "
            "inject false negatives. No validated identity-preserving negative "
            "sampler exists yet. See SimTS (https://arxiv.org/abs/2303.18205) and "
            "SoftCLT (https://arxiv.org/abs/2312.16424). Planned augmentations: "
            "small crop, partial feature masking, physically reasonable noise only."
        ),
        "references": [
            "https://arxiv.org/abs/2303.18205",
            "https://arxiv.org/abs/2312.16424",
        ],
    }
