from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from utils.feature_readout import FeatureReadoutConfig


def sample_features_at_points(
    feature_map: torch.Tensor,
    pixels: torch.Tensor,
    image_hw: Tuple[int, int],
) -> torch.Tensor:
    """Sample C-dimensional feature vectors at xy pixels in the original image grid."""
    if feature_map.ndim == 3:
        feature_map = feature_map.unsqueeze(0)
    if feature_map.shape[0] != 1:
        raise ValueError("sample_features_at_points expects one feature map at a time")
    if pixels.numel() == 0:
        return feature_map.new_zeros((0, feature_map.shape[1]))

    image_h, image_w = image_hw
    feature_h, feature_w = feature_map.shape[-2:]
    pixels = pixels.to(device=feature_map.device, dtype=torch.float32)
    x_feature = pixels[:, 0] * max(float(feature_w - 1), 1.0) / max(float(image_w - 1), 1.0)
    y_feature = pixels[:, 1] * max(float(feature_h - 1), 1.0) / max(float(image_h - 1), 1.0)
    x = x_feature / max(float(feature_w - 1), 1.0) * 2.0 - 1.0
    y = y_feature / max(float(feature_h - 1), 1.0) * 2.0 - 1.0
    grid = torch.stack([x, y], dim=1).view(1, -1, 1, 2)
    sampled = F.grid_sample(feature_map, grid, mode="bilinear", align_corners=True)
    return sampled.squeeze(0).squeeze(-1).transpose(0, 1)


def info_nce_loss(features0: torch.Tensor, features1: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    if features0.shape[0] <= 1:
        return features0.new_zeros(())
    features0 = F.normalize(features0, dim=1)
    features1 = F.normalize(features1, dim=1)
    logits = features0 @ features1.transpose(0, 1) / temperature
    labels = torch.arange(features0.shape[0], dtype=torch.long, device=features0.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.transpose(0, 1), labels))


class FeatureMemoryBank:
    def __init__(self, feature_dim: int, size: int = 8192, device: torch.device = torch.device("cpu")):
        self.size = size
        self.ptr = 0
        self.is_full = False
        self.features = torch.zeros(size, feature_dim, device=device)

    def to(self, device):
        self.features = self.features.to(device)
        return self

    def enqueue(self, features: torch.Tensor):
        if features.numel() == 0 or self.size <= 0:
            return
        features = F.normalize(features.detach(), dim=1)
        if features.shape[0] >= self.size:
            self.features.copy_(features[-self.size :])
            self.ptr = 0
            self.is_full = True
            return

        end = self.ptr + features.shape[0]
        if end <= self.size:
            self.features[self.ptr:end] = features
        else:
            first = self.size - self.ptr
            self.features[self.ptr:] = features[:first]
            self.features[: end - self.size] = features[first:]
        self.ptr = end % self.size
        self.is_full = self.is_full or end >= self.size

    def get(self) -> torch.Tensor:
        if self.size <= 0:
            return self.features[:0]
        if self.is_full:
            return self.features
        return self.features[: self.ptr]


def sample_correspondence_features(
    feature_map0: torch.Tensor,
    feature_map1: torch.Tensor,
    mkpts0: torch.Tensor,
    mkpts1: torch.Tensor,
    image_hw0: Tuple[int, int],
    image_hw1: Tuple[int, int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    feats0 = sample_features_at_points(feature_map0, mkpts0, image_hw0)
    feats1 = sample_features_at_points(feature_map1, mkpts1, image_hw1)
    return feats0, feats1


def correspondence_loss_from_features(
    feats0: torch.Tensor,
    feats1: torch.Tensor,
    *,
    lambda_pos: float = 1.0,
    lambda_nce: float = 0.1,
    temperature: float = 0.07,
    memory_bank: FeatureMemoryBank = None,
) -> Dict[str, torch.Tensor]:
    if feats0.numel() == 0:
        zero = feats0.sum() * 0.0
        return {
            "loss": zero,
            "loss_pos": zero,
            "loss_nce": zero,
            "num_matches": torch.tensor(0, device=feats0.device),
        }

    feats0_norm = F.normalize(feats0, dim=1)
    feats1_norm = F.normalize(feats1, dim=1)
    loss_pos = 1.0 - (feats0_norm * feats1_norm).sum(dim=1).mean()
    memory_features = memory_bank.get().to(feats0.device) if memory_bank is not None else feats0[:0]
    if memory_features.numel() > 0:
        negatives = torch.cat([feats1_norm, memory_features.detach()], dim=0)
        logits01 = feats0_norm @ negatives.transpose(0, 1) / temperature
        labels = torch.arange(feats0.shape[0], dtype=torch.long, device=feats0.device)
        logits10 = feats1_norm @ torch.cat([feats0_norm, memory_features.detach()], dim=0).transpose(0, 1) / temperature
        loss_nce = 0.5 * (F.cross_entropy(logits01, labels) + F.cross_entropy(logits10, labels))
    else:
        loss_nce = info_nce_loss(feats0, feats1, temperature=temperature)
    loss = lambda_pos * loss_pos + lambda_nce * loss_nce
    if memory_bank is not None:
        memory_bank.enqueue(torch.cat([feats0, feats1], dim=0))
    return {
        "loss": loss,
        "loss_pos": loss_pos,
        "loss_nce": loss_nce,
        "num_matches": torch.tensor(feats0.shape[0], device=feats0.device),
    }


def retrieval_correspondence_loss(
    feature_map0: torch.Tensor,
    feature_map1: torch.Tensor,
    query_points0: torch.Tensor,
    positive_points1: torch.Tensor,
    candidate_points1: torch.Tensor,
    image_hw0: Tuple[int, int],
    image_hw1: Tuple[int, int],
    *,
    temperature: float = 0.07,
    negative_exclusion_radius: float = 4.0,
    sample_weights: torch.Tensor = None,
    soft_label_radius: float = 0.0,
    soft_label_sigma: float = 4.0,
    loss_type: str = "retrieval",
    smoothap_tau: float = 0.01,
) -> Dict[str, torch.Tensor]:
    """Rank the true target correspondence above sampled target candidates."""
    if query_points0.numel() == 0 or positive_points1.numel() == 0:
        zero = feature_map0.sum() * 0.0 + feature_map1.sum() * 0.0
        return {
            "loss": zero,
            "retrieval_top1": zero,
            "retrieval_px_error": zero,
            "num_queries": torch.tensor(0, device=feature_map0.device),
        }

    query_features = sample_features_at_points(feature_map0, query_points0, image_hw0)
    positive_features = sample_features_at_points(feature_map1, positive_points1, image_hw1)
    if candidate_points1.numel() == 0:
        all_candidate_points = positive_points1
        candidate_features = positive_features
    else:
        candidate_points1 = candidate_points1.to(positive_points1.device)
        if negative_exclusion_radius > 0:
            distances = torch.cdist(candidate_points1, positive_points1)
            keep = distances.min(dim=1).values > negative_exclusion_radius
            candidate_points1 = candidate_points1[keep]
        all_candidate_points = torch.cat([positive_points1, candidate_points1], dim=0)
        candidate_features = sample_features_at_points(feature_map1, all_candidate_points, image_hw1)

    query_features = F.normalize(query_features, dim=1)
    candidate_features = F.normalize(candidate_features, dim=1)
    logits = query_features @ candidate_features.transpose(0, 1) / temperature
    labels = torch.arange(query_points0.shape[0], dtype=torch.long, device=query_points0.device)
    if sample_weights is None:
        sample_weights = torch.ones(query_points0.shape[0], dtype=logits.dtype, device=query_points0.device)
    else:
        sample_weights = sample_weights.to(device=query_points0.device, dtype=logits.dtype).clamp_min(0.0)
    sample_weights = sample_weights / sample_weights.mean().clamp_min(1e-6)

    valid_rank_mask = torch.ones_like(logits, dtype=torch.bool)
    if negative_exclusion_radius > 0 and all_candidate_points.shape[0] > 1:
        near_positive = torch.cdist(positive_points1, all_candidate_points) <= negative_exclusion_radius
        near_positive[labels, labels] = False
        valid_rank_mask = ~near_positive
    logits_for_ranking = logits.masked_fill(~valid_rank_mask, -1e4)
    if loss_type == "smoothap":
        pos_logits = logits_for_ranking[labels, labels].unsqueeze(1)
        negative_mask = torch.ones_like(logits_for_ranking, dtype=torch.bool)
        negative_mask[labels, labels] = False
        smooth_rank = 1.0 + torch.sigmoid((logits_for_ranking[negative_mask].view(logits.shape[0], -1) - pos_logits) / smoothap_tau).sum(dim=1)
        per_query_loss = 1.0 - 1.0 / smooth_rank.clamp_min(1.0)
        loss = (per_query_loss * sample_weights).sum() / sample_weights.sum().clamp_min(1e-6)
    else:
        if soft_label_radius > 0:
            target_distances = torch.cdist(positive_points1, all_candidate_points)
            target_scores = torch.exp(-(target_distances ** 2) / max(2.0 * soft_label_sigma * soft_label_sigma, 1e-6))
            target_scores = target_scores.masked_fill(target_distances > soft_label_radius, 0.0)
            target_scores = target_scores.masked_fill(~valid_rank_mask, 0.0)
            target_scores[labels, labels] = 1.0
            target_probs = target_scores / target_scores.sum(dim=1, keepdim=True).clamp_min(1e-6)
            per_query_loss = -(target_probs * F.log_softmax(logits_for_ranking, dim=1)).sum(dim=1)
        else:
            per_query_loss = F.cross_entropy(logits_for_ranking, labels, reduction="none")
        loss = (per_query_loss * sample_weights).sum() / sample_weights.sum().clamp_min(1e-6)

    predicted = logits_for_ranking.argmax(dim=1)
    predicted_points = all_candidate_points[predicted]
    px_error = torch.linalg.norm(predicted_points - positive_points1, dim=1)
    top1 = (predicted == labels).float().mean()
    return {
        "loss": loss,
        "retrieval_top1": top1,
        "retrieval_px_error": px_error.mean(),
        "num_queries": torch.tensor(query_points0.shape[0], device=query_points0.device),
        "sample_weight_mean": sample_weights.mean(),
    }


def multi_positive_nce_loss(
    feature_map0: torch.Tensor,
    target_feature_maps: List[torch.Tensor],
    query_points0: torch.Tensor,
    positive_points: torch.Tensor,
    positive_query_indices: torch.Tensor,
    positive_view_indices: torch.Tensor,
    candidate_points_by_view: List[torch.Tensor],
    image_hw0: Tuple[int, int],
    image_hws_by_view: List[Tuple[int, int]],
    *,
    temperature: float = 0.07,
    sample_weights: torch.Tensor = None,
    query_instance_ids: torch.Tensor = None,
    positive_instance_ids: torch.Tensor = None,
    candidate_instance_ids_by_view: List[torch.Tensor] = None,
    ignore_same_instance_negatives: bool = False,
) -> Dict[str, torch.Tensor]:
    """Multi-positive InfoNCE over positives from several target views."""
    if query_points0.numel() == 0 or positive_points.numel() == 0:
        zero = feature_map0.sum() * 0.0
        for feature_map in target_feature_maps:
            zero = zero + feature_map.sum() * 0.0
        return {
            "loss": zero,
            "retrieval_top1": zero,
            "retrieval_px_error": zero,
            "num_queries": torch.tensor(0, device=feature_map0.device),
            "num_positives": torch.tensor(0, device=feature_map0.device),
        }

    device = feature_map0.device
    query_points0 = query_points0.to(device)
    positive_points = positive_points.to(device)
    positive_query_indices = positive_query_indices.to(device=device, dtype=torch.long)
    positive_view_indices = positive_view_indices.to(device=device, dtype=torch.long)

    query_features = F.normalize(sample_features_at_points(feature_map0, query_points0, image_hw0), dim=1)
    target_features = []
    target_instance_ids = []
    positive_columns = []
    positive_column_points = []
    column_offset = 0
    candidate_instance_ids_by_view = candidate_instance_ids_by_view or []

    for view_idx, (feature_map, image_hw) in enumerate(zip(target_feature_maps, image_hws_by_view)):
        view_positive_mask = positive_view_indices == view_idx
        if view_positive_mask.any():
            view_positive_points = positive_points[view_positive_mask]
            view_positive_features = sample_features_at_points(feature_map, view_positive_points, image_hw)
            target_features.append(view_positive_features)
            if positive_instance_ids is not None:
                target_instance_ids.append(positive_instance_ids.to(device=device, dtype=torch.long)[view_positive_mask])
            else:
                target_instance_ids.append(torch.zeros(view_positive_points.shape[0], dtype=torch.long, device=device))
            num_view_positives = view_positive_points.shape[0]
            positive_columns.append(torch.arange(column_offset, column_offset + num_view_positives, device=device))
            positive_column_points.append(view_positive_points)
            column_offset += num_view_positives

        if view_idx < len(candidate_points_by_view):
            candidate_points = candidate_points_by_view[view_idx].to(device)
            if candidate_points.numel() > 0:
                candidate_features = sample_features_at_points(feature_map, candidate_points, image_hw)
                target_features.append(candidate_features)
                if view_idx < len(candidate_instance_ids_by_view):
                    target_instance_ids.append(candidate_instance_ids_by_view[view_idx].to(device=device, dtype=torch.long))
                else:
                    target_instance_ids.append(torch.zeros(candidate_points.shape[0], dtype=torch.long, device=device))
                column_offset += candidate_points.shape[0]

    if not target_features or not positive_columns:
        zero = feature_map0.sum() * 0.0
        return {
            "loss": zero,
            "retrieval_top1": zero,
            "retrieval_px_error": zero,
            "num_queries": torch.tensor(0, device=device),
            "num_positives": torch.tensor(0, device=device),
        }

    target_features = F.normalize(torch.cat(target_features, dim=0), dim=1)
    logits = query_features @ target_features.transpose(0, 1) / temperature
    if target_instance_ids:
        target_instance_ids = torch.cat(target_instance_ids, dim=0)

    positive_mask = torch.zeros_like(logits, dtype=torch.bool)
    positive_columns = torch.cat(positive_columns, dim=0)
    positive_mask[positive_query_indices, positive_columns] = True
    if ignore_same_instance_negatives and query_instance_ids is not None and len(target_instance_ids) == logits.shape[1]:
        query_instance_ids = query_instance_ids.to(device=device, dtype=torch.long)
        same_instance = (query_instance_ids[:, None] > 0) & (query_instance_ids[:, None] == target_instance_ids[None, :])
        logits = logits.masked_fill(same_instance & ~positive_mask, -1e4)
    valid_queries = positive_mask.any(dim=1)
    if not valid_queries.any():
        zero = logits.sum() * 0.0
        return {
            "loss": zero,
            "retrieval_top1": zero,
            "retrieval_px_error": zero,
            "num_queries": torch.tensor(0, device=device),
            "num_positives": torch.tensor(0, device=device),
        }

    valid_logits = logits[valid_queries]
    valid_positive_mask = positive_mask[valid_queries]
    positive_logsumexp = valid_logits.masked_fill(~valid_positive_mask, -1e4).logsumexp(dim=1)
    all_logsumexp = valid_logits.logsumexp(dim=1)
    per_query_loss = -(positive_logsumexp - all_logsumexp)

    if sample_weights is None:
        weights = torch.ones_like(per_query_loss)
    else:
        weights = sample_weights.to(device=device, dtype=per_query_loss.dtype)[valid_queries].clamp_min(0.0)
        weights = weights / weights.mean().clamp_min(1e-6)
    loss = (per_query_loss * weights).sum() / weights.sum().clamp_min(1e-6)

    predicted = valid_logits.argmax(dim=1)
    top1 = valid_positive_mask.gather(1, predicted[:, None]).float().mean()
    return {
        "loss": loss,
        "retrieval_top1": top1,
        "retrieval_px_error": logits.new_zeros(()),
        "num_queries": torch.tensor(int(valid_queries.sum().detach().cpu()), device=device),
        "num_positives": torch.tensor(int(positive_mask.sum().detach().cpu()), device=device),
    }


def anchor_3d_smoothap_loss(
    feature_map0: torch.Tensor,
    target_feature_maps: List[torch.Tensor],
    query_points0: torch.Tensor,
    query_world_points: torch.Tensor,
    target_points: torch.Tensor,
    target_world_points: torch.Tensor,
    target_view_indices: torch.Tensor,
    image_hw0: Tuple[int, int],
    image_hws_by_view: List[Tuple[int, int]],
    *,
    positive_3d_radius: float = 0.01,
    negative_3d_radius: float = 0.10,
    smoothap_tau: float = 0.01,
    max_positives_per_query: int = 8,
    max_negatives_per_query: int = 128,
    hard_negative_topk: int = 64,
    sample_weights: torch.Tensor = None,
    query_instance_ids: torch.Tensor = None,
    target_instance_ids: torch.Tensor = None,
    ignore_same_instance_negatives: bool = False,
) -> Dict[str, torch.Tensor]:
    """3DCorrEnhance-style AP loss over shared-anchor 3D distance masks."""
    if query_points0.numel() == 0 or target_points.numel() == 0:
        zero = feature_map0.sum() * 0.0
        for feature_map in target_feature_maps:
            zero = zero + feature_map.sum() * 0.0
        return {
            "loss": zero,
            "retrieval_top1": zero,
            "retrieval_px_error": zero,
            "retrieval_3d_error": zero,
            "num_queries": torch.tensor(0, device=feature_map0.device),
            "num_positives": torch.tensor(0, device=feature_map0.device),
            "num_negatives": torch.tensor(0, device=feature_map0.device),
            "mean_pos_score": zero.detach(),
            "mean_neg_score": zero.detach(),
            "mean_hard_neg_score": zero.detach(),
            "mean_pos_3d_dist": zero.detach(),
        }

    device = feature_map0.device
    query_points0 = query_points0.to(device)
    query_world_points = query_world_points.to(device=device, dtype=torch.float32)
    target_points = target_points.to(device)
    target_world_points = target_world_points.to(device=device, dtype=torch.float32)
    target_view_indices = target_view_indices.to(device=device, dtype=torch.long)

    query_features = F.normalize(sample_features_at_points(feature_map0, query_points0, image_hw0), dim=1)
    target_features_by_view = []
    target_world_by_view = []
    target_instance_by_view = []
    for view_idx, (feature_map, image_hw) in enumerate(zip(target_feature_maps, image_hws_by_view)):
        view_mask = target_view_indices == view_idx
        if not view_mask.any():
            continue
        view_points = target_points[view_mask]
        target_features_by_view.append(sample_features_at_points(feature_map, view_points, image_hw))
        target_world_by_view.append(target_world_points[view_mask])
        if target_instance_ids is not None:
            target_instance_by_view.append(target_instance_ids.to(device=device, dtype=torch.long)[view_mask])
        else:
            target_instance_by_view.append(torch.zeros(view_points.shape[0], dtype=torch.long, device=device))

    if not target_features_by_view:
        zero = feature_map0.sum() * 0.0
        return {
            "loss": zero,
            "retrieval_top1": zero,
            "retrieval_px_error": zero,
            "retrieval_3d_error": zero,
            "num_queries": torch.tensor(0, device=device),
            "num_positives": torch.tensor(0, device=device),
            "num_negatives": torch.tensor(0, device=device),
            "mean_pos_score": zero.detach(),
            "mean_neg_score": zero.detach(),
            "mean_hard_neg_score": zero.detach(),
            "mean_pos_3d_dist": zero.detach(),
        }

    target_features = F.normalize(torch.cat(target_features_by_view, dim=0), dim=1)
    target_world_points = torch.cat(target_world_by_view, dim=0)
    target_instance_ids = torch.cat(target_instance_by_view, dim=0)

    dist_3d = torch.cdist(query_world_points, target_world_points)
    positive_mask = dist_3d <= positive_3d_radius
    negative_mask = dist_3d >= negative_3d_radius
    if ignore_same_instance_negatives and query_instance_ids is not None:
        query_instance_ids = query_instance_ids.to(device=device, dtype=torch.long)
        same_instance = (query_instance_ids[:, None] > 0) & (query_instance_ids[:, None] == target_instance_ids[None, :])
        negative_mask = negative_mask & ~same_instance

    valid_queries = positive_mask.any(dim=1) & negative_mask.any(dim=1)
    if not valid_queries.any():
        zero = target_features.sum() * 0.0
        return {
            "loss": zero,
            "retrieval_top1": zero,
            "retrieval_px_error": zero,
            "retrieval_3d_error": zero,
            "num_queries": torch.tensor(0, device=device),
            "num_positives": torch.tensor(0, device=device),
            "num_negatives": torch.tensor(0, device=device),
            "mean_pos_score": zero.detach(),
            "mean_neg_score": zero.detach(),
            "mean_hard_neg_score": zero.detach(),
            "mean_pos_3d_dist": zero.detach(),
        }

    logits = query_features @ target_features.transpose(0, 1)
    per_query_losses = []
    per_query_indices = []
    per_query_top1 = []
    per_query_top1_3d = []
    per_query_pos_scores = []
    per_query_neg_scores = []
    per_query_hard_neg_scores = []
    per_query_pos_3d_dist = []
    per_query_num_pos = []
    per_query_num_neg = []
    for query_idx in torch.nonzero(valid_queries, as_tuple=False).flatten():
        query_logits = logits[query_idx]
        positive_indices = torch.nonzero(positive_mask[query_idx], as_tuple=False).flatten()
        negative_indices = torch.nonzero(negative_mask[query_idx], as_tuple=False).flatten()
        if max_positives_per_query > 0 and positive_indices.numel() > max_positives_per_query:
            selected = torch.linspace(0, positive_indices.numel() - 1, max_positives_per_query, device=device).long()
            positive_indices = positive_indices[selected]
        if max_negatives_per_query > 0 and negative_indices.numel() > max_negatives_per_query:
            hard_count = min(hard_negative_topk, max_negatives_per_query, negative_indices.numel())
            hard_local = torch.topk(query_logits[negative_indices], k=hard_count, largest=True).indices
            hard_indices = negative_indices[hard_local]
            remaining_mask = torch.ones(negative_indices.shape[0], dtype=torch.bool, device=device)
            remaining_mask[hard_local] = False
            remaining = negative_indices[remaining_mask]
            easy_count = min(max_negatives_per_query - hard_count, remaining.numel())
            if easy_count > 0:
                easy_local = torch.linspace(0, remaining.numel() - 1, easy_count, device=device).long()
                negative_indices = torch.cat([hard_indices, remaining[easy_local]], dim=0)
            else:
                negative_indices = hard_indices

        pos_scores = query_logits[positive_indices]
        neg_scores = query_logits[negative_indices]
        if pos_scores.numel() == 0 or neg_scores.numel() == 0:
            continue
        rpos_upper = torch.sigmoid((pos_scores - 1.0) / smoothap_tau) + 1.0
        rall_upper = rpos_upper + torch.sigmoid((neg_scores[None, :] - 1.0) / smoothap_tau).sum(dim=1)
        ap_upper = rpos_upper / rall_upper.clamp_min(1e-6)

        rpos_pair = torch.sigmoid((1.0 - pos_scores) / smoothap_tau) + 1.0
        rall_pair = rpos_pair + torch.sigmoid((neg_scores[None, :] - pos_scores[:, None]) / smoothap_tau).sum(dim=1)
        ap_pair = rpos_pair / rall_pair.clamp_min(1e-6)

        per_query_losses.append(1.0 - 0.5 * (ap_upper + ap_pair).mean())
        per_query_indices.append(query_idx)
        top1_index = query_logits.argmax()
        per_query_top1.append(positive_mask[query_idx, top1_index].float())
        per_query_top1_3d.append(dist_3d[query_idx, top1_index])
        per_query_pos_scores.append(pos_scores.mean())
        per_query_neg_scores.append(neg_scores.mean())
        per_query_hard_neg_scores.append(neg_scores.max())
        per_query_pos_3d_dist.append(dist_3d[query_idx, positive_indices].mean())
        per_query_num_pos.append(torch.tensor(float(positive_indices.numel()), device=device))
        per_query_num_neg.append(torch.tensor(float(negative_indices.numel()), device=device))

    if not per_query_losses:
        zero = logits.sum() * 0.0
        return {
            "loss": zero,
            "retrieval_top1": zero,
            "retrieval_px_error": zero,
            "retrieval_3d_error": zero,
            "num_queries": torch.tensor(0, device=device),
            "num_positives": torch.tensor(0, device=device),
            "num_negatives": torch.tensor(0, device=device),
            "mean_pos_score": zero.detach(),
            "mean_neg_score": zero.detach(),
            "mean_hard_neg_score": zero.detach(),
            "mean_pos_3d_dist": zero.detach(),
        }

    per_query_loss = torch.stack(per_query_losses)
    valid_query_indices = torch.stack(per_query_indices)
    if sample_weights is None:
        weights = torch.ones_like(per_query_loss)
    else:
        weights = sample_weights.to(device=device, dtype=per_query_loss.dtype)[valid_query_indices].clamp_min(0.0)
        weights = weights / weights.mean().clamp_min(1e-6)
    loss = (per_query_loss * weights).sum() / weights.sum().clamp_min(1e-6)
    top1 = torch.stack(per_query_top1).mean() if per_query_top1 else logits.new_zeros(())
    top1_3d = torch.stack(per_query_top1_3d).mean() if per_query_top1_3d else logits.new_zeros(())
    return {
        "loss": loss,
        "retrieval_top1": top1,
        "retrieval_px_error": logits.new_zeros(()),
        "retrieval_3d_error": top1_3d,
        "num_queries": torch.tensor(int(len(per_query_losses)), device=device),
        "num_positives": torch.stack(per_query_num_pos).sum() if per_query_num_pos else torch.tensor(0, device=device),
        "num_negatives": torch.stack(per_query_num_neg).sum() if per_query_num_neg else torch.tensor(0, device=device),
        "mean_pos_score": torch.stack(per_query_pos_scores).mean() if per_query_pos_scores else logits.new_zeros(()),
        "mean_neg_score": torch.stack(per_query_neg_scores).mean() if per_query_neg_scores else logits.new_zeros(()),
        "mean_hard_neg_score": torch.stack(per_query_hard_neg_scores).mean() if per_query_hard_neg_scores else logits.new_zeros(()),
        "mean_pos_3d_dist": torch.stack(per_query_pos_3d_dist).mean() if per_query_pos_3d_dist else logits.new_zeros(()),
    }


def _descriptor_at_points(
    feature_map: torch.Tensor,
    pixels: torch.Tensor,
    image_hw: Tuple[int, int],
    *,
    feature_readout: Optional[FeatureReadoutConfig] = None,
    readout_kwargs: Optional[Dict[str, Any]] = None,
    instance_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Unified readout for geometry losses."""
    if pixels.numel() == 0:
        if feature_map.ndim == 3:
            return feature_map.new_zeros((0, feature_map.shape[0]))
        return feature_map.new_zeros((0, feature_map.shape[1]))
    if feature_readout is not None and feature_readout.alignment in (
        "point_patch",
        "instance_point_patch",
        "3dce",
    ):
        from utils.geometric_consistency import readout_correspondence_features

        center = True
        if readout_kwargs is not None:
            center = bool(readout_kwargs.get("center_features", True))
        return readout_correspondence_features(
            feature_map,
            pixels,
            image_hw,
            center_features=center,
            alignment=feature_readout.alignment,
            patch_size=feature_readout.patch_size,
            window_size=feature_readout.window_size,
            token_radius=feature_readout.token_radius,
            local_upsample_size=feature_readout.local_upsample_size,
            pool=feature_readout.pool,
            instance_mask=instance_mask,
            feat_blending_coef=feature_readout.feat_blending_coef,
            point_patch_backend=feature_readout.point_patch_backend,
            instance_point_patch_backend=(
                feature_readout.instance_point_patch_backend
            ),
            instance_point_patch_fallback=(
                feature_readout.instance_point_patch_fallback
            ),
        )
    return sample_features_at_points(feature_map, pixels, image_hw)


def _safe_topk_count(limit: int, width: int) -> int:
    if width <= 0:
        return 0
    if limit <= 0:
        return width
    return min(int(limit), int(width))


def _select_batched_positive_indices(
    dist_3d: torch.Tensor,
    positive_mask: torch.Tensor,
    max_positives_per_query: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Select nearest positive candidates per query in one batched top-k."""
    k_pos = _safe_topk_count(max_positives_per_query, dist_3d.shape[1])
    if k_pos == 0:
        empty_idx = torch.zeros(dist_3d.shape[0], 0, dtype=torch.long, device=dist_3d.device)
        empty_valid = torch.zeros(dist_3d.shape[0], 0, dtype=torch.bool, device=dist_3d.device)
        return empty_idx, empty_valid
    pos_dist = dist_3d.masked_fill(~positive_mask, float("inf"))
    pos_values, pos_indices = torch.topk(pos_dist, k=k_pos, dim=1, largest=False)
    return pos_indices, torch.isfinite(pos_values)


def _select_batched_negative_indices(
    sim: torch.Tensor,
    negative_mask: torch.Tensor,
    max_negatives_per_query: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Select hardest negative candidates per query in one batched top-k."""
    k_neg = _safe_topk_count(max_negatives_per_query, sim.shape[1])
    if k_neg == 0:
        empty_idx = torch.zeros(sim.shape[0], 0, dtype=torch.long, device=sim.device)
        empty_valid = torch.zeros(sim.shape[0], 0, dtype=torch.bool, device=sim.device)
        return empty_idx, empty_valid
    neg_sim = sim.masked_fill(~negative_mask, -float("inf"))
    neg_values, neg_indices = torch.topk(neg_sim, k=k_neg, dim=1, largest=True)
    return neg_indices, torch.isfinite(neg_values)


def _batched_smoothap_from_scores(
    pos_scores: torch.Tensor,
    neg_scores: torch.Tensor,
    pos_valid: torch.Tensor,
    neg_valid: torch.Tensor,
    smoothap_tau: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute SmoothAP from padded [Q,P] positives and [Q,N] negatives."""
    pos_valid_f = pos_valid.float()
    neg_valid_f = neg_valid.float()
    neg_valid_pair = neg_valid_f[:, None, :]
    pos_valid_pair = pos_valid_f

    rpos_upper = torch.sigmoid((pos_scores - 1.0) / smoothap_tau) + 1.0
    rall_upper = rpos_upper + (
        torch.sigmoid((neg_scores[:, None, :] - 1.0) / smoothap_tau) * neg_valid_pair
    ).sum(dim=2)
    ap_upper = rpos_upper / rall_upper.clamp_min(1e-6)

    rpos_pair = torch.sigmoid((1.0 - pos_scores) / smoothap_tau) + 1.0
    rall_pair = rpos_pair + (
        torch.sigmoid((neg_scores[:, None, :] - pos_scores[:, :, None]) / smoothap_tau) * neg_valid_pair
    ).sum(dim=2)
    ap_pair = rpos_pair / rall_pair.clamp_min(1e-6)

    per_positive_loss = 1.0 - 0.5 * (ap_upper + ap_pair)
    per_query_loss = (per_positive_loss * pos_valid_pair).sum(dim=1) / pos_valid_pair.sum(dim=1).clamp_min(1.0)
    return per_query_loss.mean(), per_positive_loss


def _smoothap_empty_result(feature_map: torch.Tensor) -> Dict[str, torch.Tensor]:
    zero = feature_map.sum() * 0.0
    return {
        "loss": zero,
        "retrieval_top1": zero.detach(),
        "retrieval_px_error": zero.detach(),
        "retrieval_3d_error": zero.detach(),
        "num_queries": torch.tensor(0, device=feature_map.device),
        "num_positives": torch.tensor(0, device=feature_map.device),
        "num_negatives": torch.tensor(0, device=feature_map.device),
        "mean_pos_score": zero.detach(),
        "mean_neg_score": zero.detach(),
        "mean_hard_neg_score": zero.detach(),
        "mean_pos_3d_dist": zero.detach(),
    }


def _symmetric_local_offsets(count: int, device: torch.device) -> torch.Tensor:
    if count <= 0:
        return torch.zeros(0, dtype=torch.long, device=device)
    offsets = [0]
    step = 1
    while len(offsets) < count:
        offsets.append(-step)
        if len(offsets) < count:
            offsets.append(step)
        step += 1
    return torch.tensor(offsets, dtype=torch.long, device=device)


def sgi_match_indexed_smoothap_loss(
    feature_map0: torch.Tensor,
    feature_map1: torch.Tensor,
    mkpts0: torch.Tensor,
    mkpts1: torch.Tensor,
    match_world_points: torch.Tensor,
    image_hw0: Tuple[int, int],
    image_hw1: Tuple[int, int],
    *,
    positive_3d_radius: float = 0.05,
    negative_3d_radius: float = 0.10,
    smoothap_tau: float = 0.03,
    pos_per_query: int = 16,
    neg_per_query: int = 64,
    negative_candidate_multiplier: int = 8,
    positive_candidate_multiplier: int = 8,
    feature_readout: Optional[FeatureReadoutConfig] = None,
    readout_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, torch.Tensor]:
    """SGI SmoothAP with indexed positives and sampled hard negatives."""
    if mkpts0.numel() == 0 or mkpts1.numel() == 0 or match_world_points.numel() == 0:
        return _smoothap_empty_result(feature_map0)

    device = feature_map0.device
    num_matches = min(int(mkpts0.shape[0]), int(mkpts1.shape[0]), int(match_world_points.shape[0]))
    if num_matches == 0:
        return _smoothap_empty_result(feature_map0)

    mkpts0 = mkpts0[:num_matches].to(device)
    mkpts1 = mkpts1[:num_matches].to(device)
    world = match_world_points[:num_matches].to(device=device, dtype=torch.float32)
    pos_per_query = max(int(pos_per_query), 1)
    neg_per_query = max(int(neg_per_query), 1)

    query_features = F.normalize(
        _descriptor_at_points(
            feature_map0,
            mkpts0,
            image_hw0,
            feature_readout=feature_readout,
            readout_kwargs=readout_kwargs,
        ),
        dim=1,
    )
    target_features = F.normalize(
        _descriptor_at_points(
            feature_map1,
            mkpts1,
            image_hw1,
            feature_readout=feature_readout,
            readout_kwargs=readout_kwargs,
        ),
        dim=1,
    )

    pos_candidate_count = min(
        num_matches,
        max(pos_per_query, pos_per_query * max(int(positive_candidate_multiplier), 1)),
    )
    pos_k = min(pos_per_query, pos_candidate_count)
    neg_candidate_count = min(
        num_matches,
        max(neg_per_query, neg_per_query * max(int(negative_candidate_multiplier), 1)),
    )
    neg_k = min(neg_per_query, neg_candidate_count)

    pos_offsets = _symmetric_local_offsets(pos_candidate_count, device)
    all_indices = torch.arange(num_matches, device=device, dtype=torch.long)

    total_valid = 0
    loss_sum = query_features.new_zeros(())
    total_pos = torch.zeros((), device=device, dtype=torch.long)
    total_neg = torch.zeros((), device=device, dtype=torch.long)
    pos_score_sum = query_features.new_zeros(())
    neg_score_sum = query_features.new_zeros(())
    hard_neg_sum = query_features.new_zeros(())
    pos_dist_sum = query_features.new_zeros(())
    top1_sum = query_features.new_zeros(())
    top1_3d_sum = query_features.new_zeros(())

    bytes_per_elem = torch.finfo(query_features.dtype).bits // 8
    max_sim_bytes = 24 * 1024 * 1024
    q_chunk = max(1, int(max_sim_bytes // max(num_matches * bytes_per_elem, 1)))
    q_chunk = min(q_chunk, 256)

    for start in range(0, num_matches, q_chunk):
        end = min(start + q_chunk, num_matches)
        q = query_features[start:end]
        q_world = world[start:end]
        q_ids = torch.arange(start, end, device=device, dtype=torch.long)
        qn = q.shape[0]

        with torch.no_grad():
            pos_candidates = (q_ids[:, None] + pos_offsets[None, :]).remainder(num_matches)
            pos_world = world[pos_candidates]
            pos_dist = torch.linalg.norm(pos_world - q_world[:, None, :], dim=2)
            pos_valid = pos_dist <= float(positive_3d_radius)
            pos_valid[:, 0] = True
            pos_dist_masked = pos_dist.masked_fill(~pos_valid, float("inf"))
            pos_values, pos_local = torch.topk(pos_dist_masked, k=pos_k, dim=1, largest=False)
            pos_indices = pos_candidates.gather(1, pos_local)
            pos_valid = torch.isfinite(pos_values)

            if neg_candidate_count >= num_matches:
                neg_candidates = all_indices.unsqueeze(0).expand(qn, -1)
            else:
                neg_candidates = torch.randint(
                    0,
                    num_matches,
                    (qn, neg_candidate_count),
                    device=device,
                    dtype=torch.long,
                )
            neg_world = world[neg_candidates]
            neg_dist_all = torch.linalg.norm(neg_world - q_world[:, None, :], dim=2)
            neg_valid_all = neg_dist_all >= float(negative_3d_radius)

        sim_chunk = q @ target_features.transpose(0, 1)
        pos_scores = sim_chunk.gather(1, pos_indices)
        neg_scores_all = sim_chunk.gather(1, neg_candidates)
        neg_scores_masked = neg_scores_all.masked_fill(~neg_valid_all, -float("inf"))
        neg_values, neg_local = torch.topk(neg_scores_masked, k=neg_k, dim=1, largest=True)
        neg_valid = torch.isfinite(neg_values)
        neg_scores = neg_values.masked_fill(~neg_valid, 0.0)
        neg_dist = neg_dist_all.gather(1, neg_local)

        valid_queries = pos_valid.any(dim=1) & neg_valid.any(dim=1)
        if not valid_queries.any():
            continue

        pos_scores = pos_scores[valid_queries]
        neg_scores = neg_scores[valid_queries]
        pos_valid = pos_valid[valid_queries]
        neg_valid = neg_valid[valid_queries]
        pos_values = pos_values[valid_queries]
        neg_dist = neg_dist[valid_queries]

        loss_chunk, _ = _batched_smoothap_from_scores(
            pos_scores,
            neg_scores,
            pos_valid,
            neg_valid,
            smoothap_tau,
        )
        valid_count = int(valid_queries.sum().detach().cpu())
        total_valid += valid_count
        loss_sum = loss_sum + loss_chunk * float(valid_count)

        total_pos = total_pos + pos_valid.sum()
        total_neg = total_neg + neg_valid.sum()

        pos_count = pos_valid.float().sum(dim=1).clamp_min(1.0)
        neg_count = neg_valid.float().sum(dim=1).clamp_min(1.0)
        mean_pos_score = (pos_scores * pos_valid.float()).sum(dim=1) / pos_count
        mean_neg_score = (neg_scores * neg_valid.float()).sum(dim=1) / neg_count
        hard_neg_score = neg_scores.masked_fill(~neg_valid, -float("inf")).max(dim=1).values
        mean_pos_3d_dist = (pos_values.masked_fill(~pos_valid, 0.0) * pos_valid.float()).sum(dim=1) / pos_count

        pos_score_sum = pos_score_sum + mean_pos_score.sum()
        neg_score_sum = neg_score_sum + mean_neg_score.sum()
        hard_neg_sum = hard_neg_sum + hard_neg_score.sum()
        pos_dist_sum = pos_dist_sum + mean_pos_3d_dist.sum()

        best_pos_score, best_pos_local = pos_scores.masked_fill(~pos_valid, -float("inf")).max(dim=1)
        best_neg_score, best_neg_local = neg_scores.masked_fill(~neg_valid, -float("inf")).max(dim=1)
        top1_flags = (best_pos_score >= best_neg_score).float()
        best_pos_dist = pos_values.gather(1, best_pos_local[:, None]).squeeze(1)
        best_neg_dist = neg_dist.gather(1, best_neg_local[:, None]).squeeze(1)
        top1_3d_vals = torch.where(top1_flags > 0.5, best_pos_dist, best_neg_dist)
        top1_sum = top1_sum + top1_flags.sum()
        top1_3d_sum = top1_3d_sum + top1_3d_vals.sum()

    if total_valid == 0:
        return _smoothap_empty_result(feature_map0)

    denom = float(total_valid)
    return {
        "loss": loss_sum / denom,
        "retrieval_top1": top1_sum / denom,
        "retrieval_px_error": query_features.new_zeros(()),
        "retrieval_3d_error": top1_3d_sum / denom,
        "num_queries": torch.tensor(total_valid, device=device),
        "num_positives": total_pos,
        "num_negatives": total_neg,
        "mean_pos_score": pos_score_sum / denom,
        "mean_neg_score": neg_score_sum / denom,
        "mean_hard_neg_score": hard_neg_sum / denom,
        "mean_pos_3d_dist": pos_dist_sum / denom,
    }


def pointset_3d_smoothap_loss(
    feature_map0: torch.Tensor,
    target_feature_maps: List[torch.Tensor],
    query_points0: torch.Tensor,
    query_world_points: torch.Tensor,
    target_points: torch.Tensor,
    target_world_points: torch.Tensor,
    target_view_indices: torch.Tensor,
    image_hw0: Tuple[int, int],
    image_hws_by_view: List[Tuple[int, int]],
    *,
    positive_3d_radius: float = 0.01,
    negative_3d_radius: float = 0.10,
    smoothap_tau: float = 0.01,
    max_positives_per_query: int = 32,
    max_negatives_per_query: int = 128,
    hard_negative_topk: int = 64,
    query_instance_ids: torch.Tensor = None,
    target_instance_ids: torch.Tensor = None,
    ignore_same_instance_negatives: bool = False,
    feature_readout: Optional[FeatureReadoutConfig] = None,
    readout_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, torch.Tensor]:
    """Vectorized 3DCorrEnhance-style point-set SmoothAP loss."""
    if query_points0.numel() == 0 or target_points.numel() == 0:
        zero = feature_map0.sum() * 0.0
        return {
            "loss": zero,
            "retrieval_top1": zero,
            "retrieval_px_error": zero,
            "retrieval_3d_error": zero,
            "num_queries": torch.tensor(0, device=feature_map0.device),
            "num_positives": torch.tensor(0, device=feature_map0.device),
            "num_negatives": torch.tensor(0, device=feature_map0.device),
            "mean_pos_score": zero.detach(),
            "mean_neg_score": zero.detach(),
            "mean_hard_neg_score": zero.detach(),
            "mean_pos_3d_dist": zero.detach(),
        }

    device = feature_map0.device
    query_points0 = query_points0.to(device)
    query_world_points = query_world_points.to(device=device, dtype=torch.float32)
    target_points = target_points.to(device)
    target_world_points = target_world_points.to(device=device, dtype=torch.float32)
    target_view_indices = target_view_indices.to(device=device, dtype=torch.long)

    query_features = F.normalize(
        _descriptor_at_points(
            feature_map0,
            query_points0,
            image_hw0,
            feature_readout=feature_readout,
            readout_kwargs=readout_kwargs,
        ),
        dim=1,
    )
    target_features_by_view = []
    target_world_by_view = []
    target_instance_by_view = []
    target_instance_ids = target_instance_ids.to(device=device, dtype=torch.long) if target_instance_ids is not None else None
    for view_idx, (feature_map, image_hw) in enumerate(zip(target_feature_maps, image_hws_by_view)):
        view_mask = target_view_indices == view_idx
        if not view_mask.any():
            continue
        view_points = target_points[view_mask]
        target_features_by_view.append(
            _descriptor_at_points(
                feature_map,
                view_points,
                image_hw,
                feature_readout=feature_readout,
                readout_kwargs=readout_kwargs,
            )
        )
        target_world_by_view.append(target_world_points[view_mask])
        if target_instance_ids is not None:
            target_instance_by_view.append(target_instance_ids[view_mask])
        else:
            target_instance_by_view.append(torch.zeros(view_points.shape[0], dtype=torch.long, device=device))

    if not target_features_by_view:
        zero = feature_map0.sum() * 0.0
        return {
            "loss": zero,
            "retrieval_top1": zero,
            "retrieval_px_error": zero,
            "retrieval_3d_error": zero,
            "num_queries": torch.tensor(0, device=device),
            "num_positives": torch.tensor(0, device=device),
            "num_negatives": torch.tensor(0, device=device),
            "mean_pos_score": zero.detach(),
            "mean_neg_score": zero.detach(),
            "mean_hard_neg_score": zero.detach(),
            "mean_pos_3d_dist": zero.detach(),
        }

    target_features = F.normalize(torch.cat(target_features_by_view, dim=0), dim=1)
    target_world_points = torch.cat(target_world_by_view, dim=0)
    target_instance_ids = torch.cat(target_instance_by_view, dim=0)
    dist_3d = torch.cdist(query_world_points, target_world_points)
    sim = query_features @ target_features.transpose(0, 1)

    positive_mask = dist_3d <= positive_3d_radius
    negative_mask = dist_3d >= negative_3d_radius
    if ignore_same_instance_negatives and query_instance_ids is not None:
        query_instance_ids = query_instance_ids.to(device=device, dtype=torch.long)
        same_instance = (query_instance_ids[:, None] > 0) & (query_instance_ids[:, None] == target_instance_ids[None, :])
        negative_mask = negative_mask & ~same_instance

    pos_indices, pos_valid = _select_batched_positive_indices(
        dist_3d,
        positive_mask,
        max_positives_per_query,
    )
    neg_indices, neg_valid = _select_batched_negative_indices(
        sim,
        negative_mask,
        max_negatives_per_query,
    )
    valid_queries = pos_valid.any(dim=1) & neg_valid.any(dim=1)
    if not valid_queries.any():
        zero = sim.sum() * 0.0
        return {
            "loss": zero,
            "retrieval_top1": zero,
            "retrieval_px_error": zero,
            "retrieval_3d_error": zero,
            "num_queries": torch.tensor(0, device=device),
            "num_positives": torch.tensor(0, device=device),
            "num_negatives": torch.tensor(0, device=device),
            "mean_pos_score": zero.detach(),
            "mean_neg_score": zero.detach(),
            "mean_hard_neg_score": zero.detach(),
            "mean_pos_3d_dist": zero.detach(),
        }

    query_ids = torch.nonzero(valid_queries, as_tuple=False).flatten()
    sim_valid = sim[query_ids]
    dist_valid = dist_3d[query_ids]
    pos_indices = pos_indices[query_ids]
    neg_indices = neg_indices[query_ids]
    pos_valid = pos_valid[query_ids]
    neg_valid = neg_valid[query_ids]

    pos_scores = sim_valid.gather(1, pos_indices)
    neg_scores = sim_valid.gather(1, neg_indices)
    pos_dist = dist_valid.gather(1, pos_indices)
    loss, _per_positive_loss = _batched_smoothap_from_scores(
        pos_scores,
        neg_scores,
        pos_valid,
        neg_valid,
        smoothap_tau,
    )

    top1_indices = sim_valid.argmax(dim=1)
    top1 = positive_mask[query_ids, top1_indices].float().mean()
    top1_3d = dist_valid.gather(1, top1_indices[:, None]).mean()
    pos_count = pos_valid.float().sum(dim=1).clamp_min(1.0)
    neg_count = neg_valid.float().sum(dim=1).clamp_min(1.0)
    mean_pos_score = (pos_scores * pos_valid.float()).sum(dim=1) / pos_count
    mean_neg_score = (neg_scores * neg_valid.float()).sum(dim=1) / neg_count
    hard_neg_score = neg_scores.masked_fill(~neg_valid, -float("inf")).max(dim=1).values
    mean_pos_3d_dist = (pos_dist * pos_valid.float()).sum(dim=1) / pos_count

    return {
        "loss": loss,
        "retrieval_top1": top1,
        "retrieval_px_error": sim.new_zeros(()),
        "retrieval_3d_error": top1_3d,
        "num_queries": torch.tensor(int(query_ids.numel()), device=device),
        "num_positives": pos_valid.sum(),
        "num_negatives": neg_valid.sum(),
        "mean_pos_score": mean_pos_score.mean(),
        "mean_neg_score": mean_neg_score.mean(),
        "mean_hard_neg_score": hard_neg_score.mean(),
        "mean_pos_3d_dist": mean_pos_3d_dist.mean(),
    }


def multi_positive_smoothap_loss(
    feature_map0: torch.Tensor,
    target_feature_maps: List[torch.Tensor],
    query_points0: torch.Tensor,
    positive_points: torch.Tensor,
    positive_query_indices: torch.Tensor,
    positive_view_indices: torch.Tensor,
    candidate_points_by_view: List[torch.Tensor],
    image_hw0: Tuple[int, int],
    image_hws_by_view: List[Tuple[int, int]],
    *,
    temperature: float = 0.07,
    smoothap_tau: float = 0.01,
    sample_weights: torch.Tensor = None,
    query_instance_ids: torch.Tensor = None,
    positive_instance_ids: torch.Tensor = None,
    candidate_instance_ids_by_view: List[torch.Tensor] = None,
    ignore_same_instance_negatives: bool = False,
) -> Dict[str, torch.Tensor]:
    """Multi-positive SmoothAP-style ranking loss over target candidates."""
    nce_result = multi_positive_nce_loss(
        feature_map0,
        target_feature_maps,
        query_points0,
        positive_points,
        positive_query_indices,
        positive_view_indices,
        candidate_points_by_view,
        image_hw0,
        image_hws_by_view,
        temperature=temperature,
        sample_weights=sample_weights,
        query_instance_ids=query_instance_ids,
        positive_instance_ids=positive_instance_ids,
        candidate_instance_ids_by_view=candidate_instance_ids_by_view,
        ignore_same_instance_negatives=ignore_same_instance_negatives,
    )
    if query_points0.numel() == 0 or positive_points.numel() == 0:
        return nce_result

    device = feature_map0.device
    query_points0 = query_points0.to(device)
    positive_points = positive_points.to(device)
    positive_query_indices = positive_query_indices.to(device=device, dtype=torch.long)
    positive_view_indices = positive_view_indices.to(device=device, dtype=torch.long)

    query_features = F.normalize(sample_features_at_points(feature_map0, query_points0, image_hw0), dim=1)
    target_features = []
    target_instance_ids = []
    positive_columns = []
    column_offset = 0
    candidate_instance_ids_by_view = candidate_instance_ids_by_view or []
    for view_idx, (feature_map, image_hw) in enumerate(zip(target_feature_maps, image_hws_by_view)):
        view_positive_mask = positive_view_indices == view_idx
        if view_positive_mask.any():
            view_positive_points = positive_points[view_positive_mask]
            view_positive_features = sample_features_at_points(feature_map, view_positive_points, image_hw)
            target_features.append(view_positive_features)
            if positive_instance_ids is not None:
                target_instance_ids.append(positive_instance_ids.to(device=device, dtype=torch.long)[view_positive_mask])
            else:
                target_instance_ids.append(torch.zeros(view_positive_points.shape[0], dtype=torch.long, device=device))
            num_view_positives = view_positive_points.shape[0]
            positive_columns.append(torch.arange(column_offset, column_offset + num_view_positives, device=device))
            column_offset += num_view_positives
        if view_idx < len(candidate_points_by_view):
            candidate_points = candidate_points_by_view[view_idx].to(device)
            if candidate_points.numel() > 0:
                target_features.append(sample_features_at_points(feature_map, candidate_points, image_hw))
                if view_idx < len(candidate_instance_ids_by_view):
                    target_instance_ids.append(candidate_instance_ids_by_view[view_idx].to(device=device, dtype=torch.long))
                else:
                    target_instance_ids.append(torch.zeros(candidate_points.shape[0], dtype=torch.long, device=device))
                column_offset += candidate_points.shape[0]

    if not target_features or not positive_columns:
        return nce_result

    target_features = F.normalize(torch.cat(target_features, dim=0), dim=1)
    logits = query_features @ target_features.transpose(0, 1) / temperature
    if target_instance_ids:
        target_instance_ids = torch.cat(target_instance_ids, dim=0)
    positive_mask = torch.zeros_like(logits, dtype=torch.bool)
    positive_columns = torch.cat(positive_columns, dim=0)
    positive_mask[positive_query_indices, positive_columns] = True
    if ignore_same_instance_negatives and query_instance_ids is not None and len(target_instance_ids) == logits.shape[1]:
        query_instance_ids = query_instance_ids.to(device=device, dtype=torch.long)
        same_instance = (query_instance_ids[:, None] > 0) & (query_instance_ids[:, None] == target_instance_ids[None, :])
        logits = logits.masked_fill(same_instance & ~positive_mask, -1e4)
    valid_queries = positive_mask.any(dim=1)
    if not valid_queries.any():
        return nce_result

    per_query_losses = []
    per_query_indices = []
    for query_idx in torch.nonzero(valid_queries, as_tuple=False).flatten():
        query_logits = logits[query_idx]
        pos_logits = query_logits[positive_mask[query_idx]]
        neg_logits = query_logits[~positive_mask[query_idx]]
        if pos_logits.numel() == 0 or neg_logits.numel() == 0:
            continue
        smooth_ranks = 1.0 + torch.sigmoid((neg_logits[None, :] - pos_logits[:, None]) / smoothap_tau).sum(dim=1)
        per_query_losses.append(1.0 - (1.0 / smooth_ranks.clamp_min(1.0)).mean())
        per_query_indices.append(query_idx)

    if not per_query_losses:
        return nce_result
    per_query_loss = torch.stack(per_query_losses)
    valid_query_indices = torch.stack(per_query_indices)
    if sample_weights is None:
        weights = torch.ones_like(per_query_loss)
    else:
        weights = sample_weights.to(device=device, dtype=per_query_loss.dtype)[valid_query_indices].clamp_min(0.0)
        weights = weights / weights.mean().clamp_min(1e-6)
    loss = (per_query_loss * weights).sum() / weights.sum().clamp_min(1e-6)
    nce_result["loss"] = loss
    return nce_result


def multiview_3d_smoothap_loss(
    feature_map0: torch.Tensor,
    target_feature_maps: List[torch.Tensor],
    query_points0: torch.Tensor,
    query_world_points: torch.Tensor,
    candidate_points_by_view: List[torch.Tensor],
    candidate_world_points_by_view: List[torch.Tensor],
    image_hw0: Tuple[int, int],
    image_hws_by_view: List[Tuple[int, int]],
    *,
    positive_3d_radius: float = 0.005,
    negative_3d_radius: float = 0.10,
    smoothap_tau: float = 0.01,
    max_positives_per_query: int = 8,
    max_negatives_per_query: int = 128,
    hard_negative_topk: int = 64,
    sample_weights: torch.Tensor = None,
    query_instance_ids: torch.Tensor = None,
    candidate_instance_ids_by_view: List[torch.Tensor] = None,
    ignore_same_instance_negatives: bool = False,
) -> Dict[str, torch.Tensor]:
    """3DCorrEnhance-style SmoothAP over per-query 3D positive/negative masks."""
    if query_points0.numel() == 0 or query_world_points.numel() == 0:
        zero = feature_map0.sum() * 0.0
        for feature_map in target_feature_maps:
            zero = zero + feature_map.sum() * 0.0
        return {
            "loss": zero,
            "retrieval_top1": zero,
            "retrieval_px_error": zero,
            "num_queries": torch.tensor(0, device=feature_map0.device),
            "num_positives": torch.tensor(0, device=feature_map0.device),
        }

    device = feature_map0.device
    query_points0 = query_points0.to(device)
    query_world_points = query_world_points.to(device=device, dtype=torch.float32)
    query_features = F.normalize(sample_features_at_points(feature_map0, query_points0, image_hw0), dim=1)

    target_features = []
    target_world_points = []
    target_instance_ids = []
    candidate_instance_ids_by_view = candidate_instance_ids_by_view or []
    for view_idx, (feature_map, image_hw) in enumerate(zip(target_feature_maps, image_hws_by_view)):
        if view_idx >= len(candidate_points_by_view) or view_idx >= len(candidate_world_points_by_view):
            continue
        candidate_points = candidate_points_by_view[view_idx].to(device)
        candidate_world = candidate_world_points_by_view[view_idx].to(device=device, dtype=torch.float32)
        if candidate_points.numel() == 0 or candidate_world.numel() == 0:
            continue
        if candidate_points.shape[0] != candidate_world.shape[0]:
            keep_count = min(candidate_points.shape[0], candidate_world.shape[0])
            candidate_points = candidate_points[:keep_count]
            candidate_world = candidate_world[:keep_count]
        target_features.append(sample_features_at_points(feature_map, candidate_points, image_hw))
        target_world_points.append(candidate_world)
        if view_idx < len(candidate_instance_ids_by_view):
            target_instance_ids.append(candidate_instance_ids_by_view[view_idx].to(device=device, dtype=torch.long)[: candidate_points.shape[0]])
        else:
            target_instance_ids.append(torch.zeros(candidate_points.shape[0], dtype=torch.long, device=device))

    if not target_features:
        zero = feature_map0.sum() * 0.0
        return {
            "loss": zero,
            "retrieval_top1": zero,
            "retrieval_px_error": zero,
            "num_queries": torch.tensor(0, device=device),
            "num_positives": torch.tensor(0, device=device),
        }

    target_features = F.normalize(torch.cat(target_features, dim=0), dim=1)
    target_world_points = torch.cat(target_world_points, dim=0)
    target_instance_ids = torch.cat(target_instance_ids, dim=0)

    dist_3d = torch.cdist(query_world_points, target_world_points)
    positive_mask = dist_3d <= positive_3d_radius
    negative_mask = dist_3d >= negative_3d_radius
    if ignore_same_instance_negatives and query_instance_ids is not None:
        query_instance_ids = query_instance_ids.to(device=device, dtype=torch.long)
        same_instance = (query_instance_ids[:, None] > 0) & (query_instance_ids[:, None] == target_instance_ids[None, :])
        negative_mask = negative_mask & ~same_instance

    valid_queries = positive_mask.any(dim=1) & negative_mask.any(dim=1)
    if not valid_queries.any():
        zero = target_features.sum() * 0.0
        return {
            "loss": zero,
            "retrieval_top1": zero,
            "retrieval_px_error": zero,
            "num_queries": torch.tensor(0, device=device),
            "num_positives": torch.tensor(0, device=device),
        }

    logits = query_features @ target_features.transpose(0, 1)
    per_query_losses = []
    per_query_indices = []
    per_query_top1 = []
    valid_query_indices = torch.nonzero(valid_queries, as_tuple=False).flatten()
    for query_idx in valid_query_indices:
        query_logits = logits[query_idx]
        positive_indices = torch.nonzero(positive_mask[query_idx], as_tuple=False).flatten()
        negative_indices = torch.nonzero(negative_mask[query_idx], as_tuple=False).flatten()
        if max_positives_per_query > 0 and positive_indices.numel() > max_positives_per_query:
            selected = torch.linspace(0, positive_indices.numel() - 1, max_positives_per_query, device=device).long()
            positive_indices = positive_indices[selected]
        if max_negatives_per_query > 0 and negative_indices.numel() > max_negatives_per_query:
            hard_count = min(hard_negative_topk, max_negatives_per_query, negative_indices.numel())
            hard_local = torch.topk(query_logits[negative_indices], k=hard_count, largest=True).indices
            hard_indices = negative_indices[hard_local]
            remaining_mask = torch.ones(negative_indices.shape[0], dtype=torch.bool, device=device)
            remaining_mask[hard_local] = False
            remaining = negative_indices[remaining_mask]
            easy_count = min(max_negatives_per_query - hard_count, remaining.numel())
            if easy_count > 0:
                easy_local = torch.linspace(0, remaining.numel() - 1, easy_count, device=device).long()
                negative_indices = torch.cat([hard_indices, remaining[easy_local]], dim=0)
            else:
                negative_indices = hard_indices
        pos_scores = query_logits[positive_indices]
        neg_scores = query_logits[negative_indices]
        if pos_scores.numel() == 0 or neg_scores.numel() == 0:
            continue

        # Match 3DCorrEnhance's AP surrogate: use cosine upper bound 1.0 as
        # the ideal positive score and rank positives against valid negatives.
        rpos_upper = torch.sigmoid((pos_scores - 1.0) / smoothap_tau) + 1.0
        rall_upper = rpos_upper + torch.sigmoid((neg_scores[None, :] - 1.0) / smoothap_tau).sum(dim=1)
        ap_upper = rpos_upper / rall_upper.clamp_min(1e-6)

        rpos_pair = torch.sigmoid((1.0 - pos_scores) / smoothap_tau) + 1.0
        rall_pair = rpos_pair + torch.sigmoid((neg_scores[None, :] - pos_scores[:, None]) / smoothap_tau).sum(dim=1)
        ap_pair = rpos_pair / rall_pair.clamp_min(1e-6)

        per_query_losses.append(1.0 - 0.5 * (ap_upper + ap_pair).mean())
        per_query_indices.append(query_idx)
        top_idx = logits[query_idx].argmax()
        per_query_top1.append(positive_mask[query_idx, top_idx].float())

    if not per_query_losses:
        zero = logits.sum() * 0.0
        return {
            "loss": zero,
            "retrieval_top1": zero,
            "retrieval_px_error": zero,
            "num_queries": torch.tensor(0, device=device),
            "num_positives": torch.tensor(0, device=device),
        }

    per_query_loss = torch.stack(per_query_losses)
    effective_query_indices = torch.stack(per_query_indices)
    if sample_weights is None:
        weights = torch.ones_like(per_query_loss)
    else:
        weights = sample_weights.to(device=device, dtype=per_query_loss.dtype)[effective_query_indices].clamp_min(0.0)
        weights = weights / weights.mean().clamp_min(1e-6)
    loss = (per_query_loss * weights).sum() / weights.sum().clamp_min(1e-6)
    top1 = torch.stack(per_query_top1).mean() if per_query_top1 else logits.new_zeros(())
    return {
        "loss": loss,
        "retrieval_top1": top1,
        "retrieval_px_error": logits.new_zeros(()),
        "num_queries": torch.tensor(int(valid_queries.sum().detach().cpu()), device=device),
        "num_positives": torch.tensor(int(positive_mask[valid_queries].sum().detach().cpu()), device=device),
    }


def correspondence_loss(
    feature_map0: torch.Tensor,
    feature_map1: torch.Tensor,
    mkpts0: torch.Tensor,
    mkpts1: torch.Tensor,
    image_hw0: Tuple[int, int],
    image_hw1: Tuple[int, int],
    *,
    lambda_pos: float = 1.0,
    lambda_nce: float = 0.1,
    temperature: float = 0.07,
    memory_bank: FeatureMemoryBank = None,
) -> Dict[str, torch.Tensor]:
    feats0, feats1 = sample_correspondence_features(
        feature_map0,
        feature_map1,
        mkpts0,
        mkpts1,
        image_hw0,
        image_hw1,
    )
    return correspondence_loss_from_features(
        feats0,
        feats1,
        lambda_pos=lambda_pos,
        lambda_nce=lambda_nce,
        temperature=temperature,
        memory_bank=memory_bank,
    )
