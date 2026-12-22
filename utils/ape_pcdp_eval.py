"""APE / PCDP evaluation with depth+pose GT (legacy; disabled in train/eval main scripts)."""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import torch
import torch.nn.functional as F

from utils.correspondence_generator import build_geometry_correspondences, generate_candidate_points
from utils.correspondence_loss import sample_features_at_points


def _normalize_mask(mask: torch.Tensor) -> torch.Tensor:
    if mask is None:
        return None
    if mask.ndim == 4:
        return mask
    if mask.ndim == 3:
        return mask.unsqueeze(0)
    return mask


def _short_edge(image_hw: Tuple[int, int]) -> float:
    height, width = image_hw
    return float(max(min(height, width), 1))


@torch.no_grad()
def evaluate_pair_ape_pcdp(
    feature0: torch.Tensor,
    feature1: torch.Tensor,
    *,
    depth0: torch.Tensor,
    depth1: torch.Tensor,
    view0: Dict,
    view1: Dict,
    image_hw0: Tuple[int, int],
    image_hw1: Tuple[int, int],
    mask0: torch.Tensor = None,
    mask1: torch.Tensor = None,
    query_stride: int = 8,
    max_queries: int = 2048,
    candidate_stride: int = 4,
    max_candidates: int = 8192,
    max_3d_dist: float = 0.10,
    max_reproj_error: float = 4.0,
    max_depth_error: float = 0.02,
    pcdp_thresholds: Sequence[float] = (0.05, 0.10, 0.20),
    center_features: bool = True,
    min_valid_points: int = 8,
) -> Dict[str, float]:
    """Feature retrieval on geometry GT: APE + PCDP@thresholds (legacy; not used by train/eval)."""
    device = feature0.device
    depth0 = depth0.to(device=device, dtype=torch.float32)
    depth1 = depth1.to(device=device, dtype=torch.float32)

    geom = build_geometry_correspondences(
        depth0,
        depth1,
        view0,
        view1,
        image_hw0,
        image_hw1,
        mask0=_normalize_mask(mask0),
        mask1=_normalize_mask(mask1),
        query_stride=query_stride,
        max_queries=max_queries,
        max_3d_dist=max_3d_dist,
        max_reproj_error=max_reproj_error,
        max_depth_error=max_depth_error,
    )
    num_queries = int(geom["num_queries"].detach().cpu())
    mkpts0 = geom["mkpts0"]
    gt_mkpts1 = geom["mkpts1"]
    num_valid = int(mkpts0.shape[0])

    empty = {
        "valid_geom": 0.0,
        "num_geom_queries": float(num_queries),
        "num_geom_valid": 0.0,
        "geom_coverage": 0.0,
        "ape": 0.0,
    }
    for threshold in pcdp_thresholds:
        empty[f"pcdp@{threshold:g}"] = 0.0

    if num_valid < min_valid_points:
        return empty

    candidates1 = generate_candidate_points(
        image_hw1,
        stride=candidate_stride,
        max_points=max_candidates,
        device=device,
    )
    if candidates1.shape[0] < 1:
        return empty

    query_feats = sample_features_at_points(feature0, mkpts0, image_hw0)
    cand_feats = sample_features_at_points(feature1, candidates1, image_hw1)
    if center_features:
        query_feats = query_feats - query_feats.mean(dim=1, keepdim=True)
        cand_feats = cand_feats - cand_feats.mean(dim=1, keepdim=True)
    query_feats = F.normalize(query_feats, dim=1)
    cand_feats = F.normalize(cand_feats, dim=1)

    similarity = query_feats @ cand_feats.transpose(0, 1)
    pred_indices = similarity.argmax(dim=1)
    pred_mkpts1 = candidates1[pred_indices]

    pixel_error = torch.linalg.norm(pred_mkpts1 - gt_mkpts1.to(device), dim=1)
    norm_scale = _short_edge(image_hw1)
    norm_error = pixel_error / norm_scale

    sum_norm_error = float(norm_error.sum().detach().cpu())
    result = {
        "valid_geom": 1.0,
        "num_geom_queries": float(num_queries),
        "num_geom_valid": float(num_valid),
        "geom_coverage": float(num_valid) / max(float(num_queries), 1.0),
        "ape": sum_norm_error / float(num_valid),
        "sum_norm_error": sum_norm_error,
        "mean_pixel_error": float(pixel_error.mean().detach().cpu()),
    }
    for threshold in pcdp_thresholds:
        correct = int((norm_error <= threshold).sum().detach().cpu())
        result[f"pcdp@{threshold:g}"] = float(correct) / float(num_valid)
        result[f"correct@{threshold:g}"] = float(correct)
    return result


@torch.no_grad()
def predict_geom_correspondence_retrieval(
    feature0: torch.Tensor,
    feature1: torch.Tensor,
    *,
    depth0: torch.Tensor,
    depth1: torch.Tensor,
    view0: Dict,
    view1: Dict,
    image_hw0: Tuple[int, int],
    image_hw1: Tuple[int, int],
    mask0: torch.Tensor = None,
    mask1: torch.Tensor = None,
    query_stride: int = 8,
    max_queries: int = 2048,
    candidate_stride: int = 4,
    max_candidates: int = 8192,
    max_3d_dist: float = 0.10,
    max_reproj_error: float = 4.0,
    max_depth_error: float = 0.02,
    pcdp_thresholds: Sequence[float] = (0.05, 0.10, 0.20),
    center_features: bool = True,
    min_valid_points: int = 8,
) -> Dict:
    """Return per-point geometry GT + NN predictions (for visualization)."""
    metrics = evaluate_pair_ape_pcdp(
        feature0,
        feature1,
        depth0=depth0,
        depth1=depth1,
        view0=view0,
        view1=view1,
        image_hw0=image_hw0,
        image_hw1=image_hw1,
        mask0=mask0,
        mask1=mask1,
        query_stride=query_stride,
        max_queries=max_queries,
        candidate_stride=candidate_stride,
        max_candidates=max_candidates,
        max_3d_dist=max_3d_dist,
        max_reproj_error=max_reproj_error,
        max_depth_error=max_depth_error,
        pcdp_thresholds=pcdp_thresholds,
        center_features=center_features,
        min_valid_points=min_valid_points,
    )
    device = feature0.device
    if metrics.get("valid_geom", 0.0) < 0.5:
        empty = torch.zeros(0, 2, device=device)
        return {
            "metrics": metrics,
            "mkpts0": empty,
            "gt_mkpts1": empty,
            "pred_mkpts1": empty,
            "norm_error": empty,
            "pixel_error": empty,
        }

    depth0 = depth0.to(device=device, dtype=torch.float32)
    depth1 = depth1.to(device=device, dtype=torch.float32)
    geom = build_geometry_correspondences(
        depth0,
        depth1,
        view0,
        view1,
        image_hw0,
        image_hw1,
        mask0=_normalize_mask(mask0),
        mask1=_normalize_mask(mask1),
        query_stride=query_stride,
        max_queries=max_queries,
        max_3d_dist=max_3d_dist,
        max_reproj_error=max_reproj_error,
        max_depth_error=max_depth_error,
    )
    mkpts0 = geom["mkpts0"]
    gt_mkpts1 = geom["mkpts1"]
    candidates1 = generate_candidate_points(
        image_hw1,
        stride=candidate_stride,
        max_points=max_candidates,
        device=device,
    )
    query_feats = sample_features_at_points(feature0, mkpts0, image_hw0)
    cand_feats = sample_features_at_points(feature1, candidates1, image_hw1)
    if center_features:
        query_feats = query_feats - query_feats.mean(dim=1, keepdim=True)
        cand_feats = cand_feats - cand_feats.mean(dim=1, keepdim=True)
    query_feats = F.normalize(query_feats, dim=1)
    cand_feats = F.normalize(cand_feats, dim=1)
    pred_mkpts1 = candidates1[ (query_feats @ cand_feats.transpose(0, 1)).argmax(dim=1) ]
    pixel_error = torch.linalg.norm(pred_mkpts1 - gt_mkpts1, dim=1)
    norm_error = pixel_error / _short_edge(image_hw1)
    return {
        "metrics": metrics,
        "mkpts0": mkpts0,
        "gt_mkpts1": gt_mkpts1,
        "pred_mkpts1": pred_mkpts1,
        "norm_error": norm_error,
        "pixel_error": pixel_error,
    }


def aggregate_ape_pcdp(metrics: Iterable[Dict[str, float]], *, pcdp_thresholds: Sequence[float] = (0.05, 0.10, 0.20)) -> Dict[str, float]:
    """Point-weighted APE/PCDP across pairs (valid GT correspondences)."""
    items = list(metrics)
    if not items:
        return {}

    total_pairs = len(items)
    valid_pairs = sum(int(item.get("valid_geom", 0.0) > 0.5) for item in items)
    total_queries = sum(item.get("num_geom_queries", 0.0) for item in items)
    total_valid = sum(item.get("num_geom_valid", 0.0) for item in items if item.get("valid_geom", 0.0) > 0.5)
    sum_norm_error = sum(item.get("sum_norm_error", 0.0) for item in items if item.get("valid_geom", 0.0) > 0.5)

    out = {
        "geom_num_pairs": float(total_pairs),
        "geom_valid_pairs": float(valid_pairs),
        "geom_valid_pair_ratio": float(valid_pairs) / max(total_pairs, 1),
        "geom_num_queries": float(total_queries),
        "geom_num_valid": float(total_valid),
        "geom_coverage": float(total_valid) / max(total_queries, 1.0),
        "ape": sum_norm_error / max(total_valid, 1.0),
    }
    for threshold in pcdp_thresholds:
        correct = sum(item.get(f"correct@{threshold:g}", 0.0) for item in items if item.get("valid_geom", 0.0) > 0.5)
        out[f"pcdp@{threshold:g}"] = correct / max(total_valid, 1.0)
    return out
