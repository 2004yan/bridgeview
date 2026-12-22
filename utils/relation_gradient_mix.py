"""Group-mean mixing of per-endpoint gradients in the backward pass."""

from typing import Optional

import torch


def register_group_gradient_mix(
    feats: torch.Tensor,
    ids0: torch.Tensor,
    ids1: torch.Tensor,
    *,
    mix_weight: float = 0.5,
    invalid_id: int = 0,
) -> Optional[torch.utils.hooks.RemovableHandle]:
    """Mix each row gradient with its identity-pair group mean.

    Rows are grouped by the endpoint identity pair (ids0, ids1); groups of
    size one and rows with an invalid identity keep their pointwise
    gradient. The forward values are unchanged.
    """
    weight = float(mix_weight)
    if weight <= 0.0 or not feats.requires_grad:
        return None
    num = int(min(feats.shape[0], ids0.shape[0], ids1.shape[0]))
    if num < 2:
        return None
    device = feats.device
    ids0 = ids0[:num].to(device=device, dtype=torch.long)
    ids1 = ids1[:num].to(device=device, dtype=torch.long)
    valid = (ids0 != int(invalid_id)) & (ids1 != int(invalid_id))
    if int(valid.sum().item()) < 2:
        return None
    pairs = torch.stack([ids0[valid], ids1[valid]], dim=1)
    _, inverse_valid = torch.unique(pairs, dim=0, return_inverse=True)
    inverse = torch.zeros(num, dtype=torch.long, device=device)
    inverse[valid] = inverse_valid
    counts = torch.bincount(inverse[valid])
    group_size = torch.zeros(num, dtype=torch.long, device=device)
    group_size[valid] = counts[inverse_valid]
    mixable = valid & (group_size >= 2)
    if not bool(mixable.any()):
        return None
    mixable_f = mixable.unsqueeze(1).float()

    def hook(grad: torch.Tensor) -> torch.Tensor:
        rows = grad[:num].float()
        sums = rows.new_zeros(int(counts.numel()), rows.shape[1])
        sums.index_add_(0, inverse[valid], rows[valid])
        means = sums / counts.clamp_min(1).unsqueeze(1).float()
        mixed = (1.0 - weight) * rows + weight * means[inverse]
        out = grad.clone()
        out[:num] = (mixable_f * mixed + (1.0 - mixable_f) * rows).to(grad.dtype)
        return out

    return feats.register_hook(hook)