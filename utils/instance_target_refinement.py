"""Instance-context refinement of frozen cross-view targets."""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from utils.point_patch_alignment import image_pixels_to_token_ids


def _cell_statistics(
    instance_map: torch.Tensor,
    feature_hw: Tuple[int, int],
    patch_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dominant identity and occupancy fraction for every encoder cell."""
    feat_h, feat_w = int(feature_hw[0]), int(feature_hw[1])
    grid = instance_map.to(torch.float32)
    if grid.ndim == 3:
        grid = grid.squeeze(0)
    grid = F.interpolate(
        grid[None, None],
        size=(feat_h * int(patch_size), feat_w * int(patch_size)),
        mode="nearest",
    )[0, 0]
    cells = grid.reshape(feat_h, int(patch_size), feat_w, int(patch_size))
    cells = cells.permute(0, 2, 1, 3).reshape(feat_h * feat_w, -1)
    dominant, counts = torch.mode(cells.to(torch.long), dim=1)
    occupancy = counts.to(torch.float32) / float(cells.shape[1])
    return dominant, occupancy


def _identity_prototypes(
    teacher_tokens: torch.Tensor,
    dominant: torch.Tensor,
    occupancy: torch.Tensor,
    *,
    occupancy_threshold: float,
    invalid_id: int,
) -> Dict[int, torch.Tensor]:
    """Normalized mean frozen descriptor per admitted dominant identity."""
    admitted = (occupancy >= float(occupancy_threshold)) & (dominant != int(invalid_id))
    prototypes: Dict[int, torch.Tensor] = {}
    for identity in torch.unique(dominant[admitted]).tolist():
        cells = admitted & (dominant == int(identity))
        mean = teacher_tokens[cells].mean(dim=0)
        norm = mean.norm()
        if float(norm) > 1e-6:
            prototypes[int(identity)] = mean / norm
    return prototypes


def _prototype_lookup(
    prototypes: Dict[int, torch.Tensor],
    ids: torch.Tensor,
    channels: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dense per-identity prototype table gathered at endpoint identities."""
    device = ids.device
    max_id = int(ids.max().item()) if ids.numel() > 0 else -1
    table = torch.zeros(max_id + 1, channels, device=device)
    present = torch.zeros(max_id + 1, dtype=torch.bool, device=device)
    for identity, proto in prototypes.items():
        if 0 <= int(identity) <= max_id:
            table[int(identity)] = proto.to(device)
            present[int(identity)] = True
    return table[ids], present[ids]


def _relation_admission(
    ids0: torch.Tensor,
    ids1: torch.Tensor,
    *,
    min_relation_count: int,
    min_reciprocal_support: float,
    invalid_id: int,
) -> torch.Tensor:
    """Gate identity pairs by count and reciprocal support."""
    num = int(ids0.shape[0])
    device = ids0.device
    valid = (ids0 != int(invalid_id)) & (ids1 != int(invalid_id))
    if not bool(valid.any()):
        return torch.zeros(num, dtype=torch.bool, device=device)
    pairs = torch.stack([ids0[valid], ids1[valid]], dim=1)
    unique_pairs, inverse = torch.unique(pairs, dim=0, return_inverse=True)
    pair_counts = torch.bincount(inverse, minlength=unique_pairs.shape[0])
    counts0 = torch.bincount(ids0[valid], minlength=int(ids0.max().item()) + 1)
    counts1 = torch.bincount(ids1[valid], minlength=int(ids1.max().item()) + 1)
    support = torch.minimum(
        pair_counts.to(torch.float32) / counts0[unique_pairs[:, 0]].to(torch.float32),
        pair_counts.to(torch.float32) / counts1[unique_pairs[:, 1]].to(torch.float32),
    )
    admitted_pairs = (pair_counts >= int(min_relation_count)) & (
        support >= float(min_reciprocal_support)
    )
    gate = torch.zeros(num, dtype=torch.bool, device=device)
    gate[valid] = admitted_pairs[inverse]
    return gate


def _cone_cap(
    direction: torch.Tensor,
    anchor: torch.Tensor,
    *,
    cone_cos: float,
    cone_sin: float,
) -> torch.Tensor:
    """Project unit directions onto the spherical cap around unit anchors."""
    cos = (direction * anchor).sum(dim=1, keepdim=True).clamp(-1.0, 1.0)
    offset = direction - cos * anchor
    offset_norm = offset.norm(dim=1, keepdim=True)
    capped = cone_cos * anchor + cone_sin * offset / offset_norm.clamp_min(1e-8)
    return torch.where(cos >= float(cone_cos), direction, capped)


def _boundary_mean(
    teacher_tokens: torch.Tensor,
    dominant: torch.Tensor,
    token_ids: torch.Tensor,
    endpoint_dominant: torch.Tensor,
    feature_hw: Tuple[int, int],
    *,
    neighborhood_radius: int,
    invalid_id: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Mean frozen descriptor on outside-identity neighborhood cells."""
    feat_h, feat_w = int(feature_hw[0]), int(feature_hw[1])
    num = int(token_ids.shape[0])
    device = teacher_tokens.device
    radius = int(neighborhood_radius)
    cell_y = token_ids // feat_w
    cell_x = token_ids % feat_w
    outside_counts = torch.zeros(num, dtype=torch.long, device=device)
    neighbor_sum = teacher_tokens.new_zeros(num, teacher_tokens.shape[1])
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            shifted_y = cell_y + dy
            shifted_x = cell_x + dx
            inside = (
                (shifted_y >= 0)
                & (shifted_y < feat_h)
                & (shifted_x >= 0)
                & (shifted_x < feat_w)
            )
            neighbor_ids = shifted_y.clamp(0, feat_h - 1) * feat_w + shifted_x.clamp(
                0, feat_w - 1
            )
            neighbor_dominant = dominant[neighbor_ids]
            outside = (
                inside
                & (neighbor_dominant != endpoint_dominant)
                & (neighbor_dominant != int(invalid_id))
            )
            outside_counts += outside.to(torch.long)
            neighbor_sum += teacher_tokens[neighbor_ids] * outside.unsqueeze(1).to(
                teacher_tokens.dtype
            )
    mean = neighbor_sum / outside_counts.clamp_min(1).unsqueeze(1).to(teacher_tokens.dtype)
    return mean, outside_counts


def refine_frozen_targets(
    anchor0: torch.Tensor,
    anchor1: torch.Tensor,
    teacher_map0: torch.Tensor,
    teacher_map1: torch.Tensor,
    instance_map0: torch.Tensor,
    instance_map1: torch.Tensor,
    points0: torch.Tensor,
    points1: torch.Tensor,
    ids0: torch.Tensor,
    ids1: torch.Tensor,
    image_hw0: Tuple[int, int],
    image_hw1: Tuple[int, int],
    *,
    patch_size: int = 14,
    occupancy_threshold: float = 0.75,
    min_relation_count: int = 8,
    min_reciprocal_support: float = 0.50,
    interior_scale: float = 0.2,
    boundary_scale: float = 0.05,
    cone_degrees: float = 12.0,
    neighborhood_radius: int = 2,
    min_boundary_cells: int = 4,
    invalid_id: int = 0,
) -> Optional[Dict[str, torch.Tensor]]:
    """Refine opposite-view frozen targets with instance and boundary context.

    anchor0/anchor1 are the frozen opposite-view readouts that the plain
    loss would use. Returns None when instance context is unavailable.
    """
    num = int(min(anchor0.shape[0], anchor1.shape[0], ids0.shape[0], ids1.shape[0]))
    if num < 1:
        return None
    if instance_map0.numel() == 0 or instance_map1.numel() == 0:
        return None
    device = anchor0.device
    anchor0 = F.normalize(anchor0[:num].to(device).float(), dim=1, eps=1e-6)
    anchor1 = F.normalize(anchor1[:num].to(device).float(), dim=1, eps=1e-6)
    ids0 = ids0[:num].to(device=device, dtype=torch.long)
    ids1 = ids1[:num].to(device=device, dtype=torch.long)
    channels = int(teacher_map0.shape[0])
    tokens0 = teacher_map0.reshape(channels, -1).transpose(0, 1).float()
    tokens1 = teacher_map1.reshape(channels, -1).transpose(0, 1).float()
    feature_hw0 = tuple(int(v) for v in teacher_map0.shape[-2:])
    feature_hw1 = tuple(int(v) for v in teacher_map1.shape[-2:])
    dominant0, occupancy0 = _cell_statistics(instance_map0, feature_hw0, patch_size)
    dominant1, occupancy1 = _cell_statistics(instance_map1, feature_hw1, patch_size)
    token_ids0 = image_pixels_to_token_ids(
        points0[:num].to(device), image_hw0, feature_hw0, patch_size=int(patch_size)
    )
    token_ids1 = image_pixels_to_token_ids(
        points1[:num].to(device), image_hw1, feature_hw1, patch_size=int(patch_size)
    )
    admitted0 = occupancy0[token_ids0] >= float(occupancy_threshold)
    admitted1 = occupancy1[token_ids1] >= float(occupancy_threshold)
    relation = _relation_admission(
        ids0,
        ids1,
        min_relation_count=int(min_relation_count),
        min_reciprocal_support=float(min_reciprocal_support),
        invalid_id=int(invalid_id),
    )
    prototypes0 = _identity_prototypes(
        tokens0,
        dominant0,
        occupancy0,
        occupancy_threshold=float(occupancy_threshold),
        invalid_id=int(invalid_id),
    )
    prototypes1 = _identity_prototypes(
        tokens1,
        dominant1,
        occupancy1,
        occupancy_threshold=float(occupancy_threshold),
        invalid_id=int(invalid_id),
    )
    proto0, present0 = _prototype_lookup(prototypes0, ids0, channels)
    proto1, present1 = _prototype_lookup(prototypes1, ids1, channels)
    prototype = torch.where(
        (present0 | present1).unsqueeze(1),
        F.normalize(proto0 + proto1, dim=1, eps=1e-6),
        anchor0,
    )
    interior0 = (relation & admitted0).unsqueeze(1).float()
    interior1 = (relation & admitted1).unsqueeze(1).float()
    boundary_mean0, outside0 = _boundary_mean(
        tokens0,
        dominant0,
        token_ids0,
        dominant0[token_ids0],
        feature_hw0,
        neighborhood_radius=int(neighborhood_radius),
        invalid_id=int(invalid_id),
    )
    boundary_mean1, outside1 = _boundary_mean(
        tokens1,
        dominant1,
        token_ids1,
        dominant1[token_ids1],
        feature_hw1,
        neighborhood_radius=int(neighborhood_radius),
        invalid_id=int(invalid_id),
    )
    boundary_active0 = (outside0 >= int(min_boundary_cells)).unsqueeze(1).float()
    boundary_active1 = (outside1 >= int(min_boundary_cells)).unsqueeze(1).float()
    offset0 = boundary_mean0 - anchor0
    offset1 = boundary_mean1 - anchor1
    offset0 = offset0 - (offset0 * anchor0).sum(dim=1, keepdim=True) * anchor0
    offset1 = offset1 - (offset1 * anchor1).sum(dim=1, keepdim=True) * anchor1
    delta0 = float(interior_scale) * interior0 * (prototype - anchor0) + (
        float(boundary_scale) * boundary_active0 * offset0
    )
    delta1 = float(interior_scale) * interior1 * (prototype - anchor1) + (
        float(boundary_scale) * boundary_active1 * offset1
    )
    cone_cos = math.cos(math.radians(float(cone_degrees)))
    cone_sin = math.sin(math.radians(float(cone_degrees)))
    target0 = _cone_cap(
        F.normalize(anchor0 + delta0, dim=1, eps=1e-6),
        anchor0,
        cone_cos=cone_cos,
        cone_sin=cone_sin,
    )
    target1 = _cone_cap(
        F.normalize(anchor1 + delta1, dim=1, eps=1e-6),
        anchor1,
        cone_cos=cone_cos,
        cone_sin=cone_sin,
    )
    stats = {
        "refined_matches": torch.tensor(num, device=device),
        "admitted_relations": relation.sum().detach(),
        "interior_matches0": interior0.sum().detach(),
        "interior_matches1": interior1.sum().detach(),
        "boundary_matches0": boundary_active0.sum().detach(),
        "boundary_matches1": boundary_active1.sum().detach(),
    }
    return {"target0": target0.detach(), "target1": target1.detach(), **stats}