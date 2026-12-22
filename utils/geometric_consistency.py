"""Cross-view correspondence loss."""

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from utils.correspondence_loss import sample_features_at_points
from utils.feature_readout import FeatureReadoutConfig
from utils.overlap_bins import OVERLAP_BIN_NAMES
from utils.point_patch_alignment import (
    highest_confidence_unique_endpoint_indices,
    image_pixels_to_token_ids,
    sample_point_patch_features,
    sample_point_patch_features_batch,
    sample_point_patch_features_sparse,
    sample_point_patch_features_sparse_batch,
)
from utils.instance_target_refinement import refine_frozen_targets
from utils.relation_gradient_mix import register_group_gradient_mix
from utils.roma_supervision import normalize_match_confidence, subsample_matches


GEOM_TEACHER_STOPGRAD_LOSS_MODES = frozenset(
    {
        "geom_teacher_stopgrad",
        "geom_teacher_stopgrad_weighted",
    }
)


def is_teacher_stopgrad_loss_mode(loss_mode: str) -> bool:
    return str(loss_mode) in GEOM_TEACHER_STOPGRAD_LOSS_MODES


_PATCH_PAIR_NON_ALIGNED_TENSORS = frozenset(
    {
        "instance0",
        "instance1",
        "mask0",
        "mask1",
        "depth0",
        "depth1",
    }
)


def _timed_cuda_call(enabled: bool, device: torch.device, function):
    if not enabled or device.type != "cuda":
        return function(), 0.0
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    value = function()
    end.record()
    end.synchronize()
    return value, float(start.elapsed_time(end)) / 1000.0


def _zero_loss(feature0: torch.Tensor, feature1: Optional[torch.Tensor] = None) -> torch.Tensor:
    zero = feature0.sum() * 0.0
    if feature1 is not None:
        zero = zero + feature1.sum() * 0.0
    return zero


def spatial_mean_feature_map(feature_map: torch.Tensor) -> torch.Tensor:
    """Channel-wise spatial mean [1, C, 1, 1] for global bias removal."""
    if feature_map.ndim == 3:
        feature_map = feature_map.unsqueeze(0)
    return feature_map.mean(dim=(-2, -1), keepdim=True)


def readout_correspondence_features(
    feature_map: torch.Tensor,
    pixels: torch.Tensor,
    image_hw: Tuple[int, int],
    *,
    center_features: bool = True,
    alignment: str = "point_patch",
    patch_size: int = 14,
    window_size: int = 4,
    token_radius: int = 1,
    local_upsample_size: int = 42,
    pool: str = "mean",
    feat_pixel: Optional[torch.Tensor] = None,
    point_patch_backend: str = "dense",
    feat_blending_coef: float = 0.5,
    instance_point_patch_backend: str = "dense",
    instance_point_patch_fallback: str = "none",
    instance_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Read out correspondence descriptors (default: point-patch sub-pixel alignment)."""
    if alignment == "point_patch":
        patch_kw = dict(
            patch_size=patch_size,
            token_radius=token_radius,
            local_upsample_size=local_upsample_size,
            window_size=window_size,
            pool=pool,
        )
        if feature_map.ndim == 3:
            feature_map = feature_map.unsqueeze(0)
        if feature_map.dtype in (torch.float16, torch.bfloat16):
            feature_map = feature_map.float()
        if str(point_patch_backend) == "sparse":
            feats = sample_point_patch_features_sparse(
                feature_map, pixels, image_hw, **patch_kw
            )
            if center_features and feature_map.numel() > 0:
                mean_vec = feature_map.mean(dim=(-2, -1)).view(1, -1)
                feats = feats - mean_vec
            return F.normalize(feats, dim=1, eps=1e-6)
        if feat_pixel is None:
            from utils.point_patch_alignment import upsample_feature_map_to_pixels

            feat_pixel = upsample_feature_map_to_pixels(feature_map, patch_size=patch_size)
        feats = sample_point_patch_features(
            feature_map,
            pixels,
            image_hw,
            feat_pixel=feat_pixel,
            **patch_kw,
        )
        if center_features and feature_map.numel() > 0:
            mean_vec = feature_map.mean(dim=(-2, -1), keepdim=True).view(1, -1)
            feats = feats - mean_vec
    elif alignment == "3dce":
        if feature_map.ndim == 3:
            feature_map = feature_map.unsqueeze(0)
        if feature_map.shape[0] != 1:
            raise ValueError("3dce readout expects one feature map at a time")
        if pixels.numel() == 0:
            return feature_map.new_zeros((0, feature_map.shape[1]))
        image_h, image_w = image_hw
        feat_h, feat_w = feature_map.shape[-2:]
        target_h = feat_h * int(patch_size)
        target_w = feat_w * int(patch_size)
        pixels = pixels.to(device=feature_map.device, dtype=torch.float32)
        resize = pixels.new_tensor(
            [target_w / max(float(image_w), 1.0), target_h / max(float(image_h), 1.0)]
        )
        pts = pixels * resize
        stride = int(patch_size)
        last_coord_h = ((target_h - stride) // stride) * stride + (stride / 2)
        last_coord_w = ((target_w - stride) // stride) * stride + (stride / 2)
        ah = 2.0 / (last_coord_h - (stride / 2))
        aw = 2.0 / (last_coord_w - (stride / 2))
        bh = 1.0 - last_coord_h * 2.0 / (last_coord_h - (stride / 2))
        bw = 1.0 - last_coord_w * 2.0 / (last_coord_w - (stride / 2))
        grid_x = aw * pts[:, 0] + bw
        grid_y = ah * pts[:, 1] + bh
        grid = torch.stack([grid_x, grid_y], dim=1).view(1, 1, -1, 2)
        sampled = F.grid_sample(
            feature_map,
            grid,
            mode="bilinear",
            align_corners=True,
            padding_mode="border",
        )
        feats = sampled.squeeze(0).squeeze(1).transpose(0, 1)
    elif alignment == "coarse":
        feats = sample_features_at_points(feature_map, pixels, image_hw)
        if center_features and feature_map.numel() > 0:
            mean_map = spatial_mean_feature_map(feature_map)
            mean_feats = sample_features_at_points(mean_map, pixels, image_hw)
            feats = feats - mean_feats
    else:
        raise ValueError(f"Unknown alignment={alignment!r}; use 'point_patch', '3dce', or 'coarse'.")
    return F.normalize(feats, dim=1, eps=1e-6)


def _readout_kwargs_from_config(
    feature_readout: Optional[FeatureReadoutConfig],
    readout_kwargs: Optional[Dict[str, Any]],
    *,
    center_features: bool,
) -> Dict[str, Any]:
    if feature_readout is not None:
        kw = feature_readout.to_readout_kwargs(center_features=center_features)
    elif readout_kwargs is not None:
        kw = dict(readout_kwargs)
        kw["center_features"] = center_features
    else:
        kw = FeatureReadoutConfig().to_readout_kwargs(center_features=center_features)
    return kw


def _readout_matched_feature_lists(
    feature_maps: torch.Tensor,
    prepared_matches: List[Dict[str, torch.Tensor]],
    mkpts0_list: List[torch.Tensor],
    mkpts1_list: List[torch.Tensor],
    image_hws0: List[Tuple[int, int]],
    image_hws1: List[Tuple[int, int]],
    ro_kw: Dict[str, Any],
    *,
    center_features: bool,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    alignment = ro_kw.get("alignment", "point_patch")
    if alignment == "point_patch":
        readout_feature_maps = (
            feature_maps.float()
            if feature_maps.dtype in (torch.float16, torch.bfloat16)
            else feature_maps
        )
        backend = str(ro_kw.get("point_patch_backend", "dense"))
        if backend == "auto":
            window_size = int(ro_kw.get("window_size", 4))
            sparse_cost = (
                sum(int(points.shape[0]) for points in mkpts0_list + mkpts1_list)
                * window_size
                * window_size
                * 4
            )
            pixel_h = int(feature_maps.shape[-2]) * int(
                ro_kw.get("patch_size", 14)
            )
            pixel_w = int(feature_maps.shape[-1]) * int(
                ro_kw.get("patch_size", 14)
            )
            dense_cost = (len(mkpts0_list) + len(mkpts1_list)) * pixel_h * pixel_w
            backend = "sparse" if sparse_cost < dense_cost else "dense"
        if backend == "sparse":
            ordered_pixels = []
            ordered_hws = []
            for index in range(len(mkpts0_list)):
                ordered_pixels.extend((mkpts0_list[index], mkpts1_list[index]))
                ordered_hws.extend((image_hws0[index], image_hws1[index]))
            ordered_feats = sample_point_patch_features_sparse_batch(
                readout_feature_maps,
                ordered_pixels,
                ordered_hws,
                patch_size=int(ro_kw.get("patch_size", 14)),
                token_radius=int(ro_kw.get("token_radius", 1)),
                local_upsample_size=int(
                    ro_kw.get("local_upsample_size", 42)
                ),
                window_size=int(ro_kw.get("window_size", 4)),
                pool=str(ro_kw.get("pool", "mean")),
            )
            if center_features and readout_feature_maps.numel() > 0:
                mean_vectors = readout_feature_maps.mean(dim=(-2, -1))
                ordered_feats = [
                    feats - mean_vectors[index : index + 1]
                    for index, feats in enumerate(ordered_feats)
                ]
            ordered_feats = [
                F.normalize(feats, dim=1, eps=1e-6)
                for feats in ordered_feats
            ]
            feats0_list = ordered_feats[0::2]
            feats1_list = ordered_feats[1::2]
            return feats0_list, feats1_list
        patch_kw = {
            "patch_size": ro_kw.get("patch_size", 14),
            "token_radius": ro_kw.get("token_radius", 1),
            "local_upsample_size": ro_kw.get("local_upsample_size", 42),
            "window_size": ro_kw.get("window_size", 4),
            "pool": ro_kw.get("pool", "mean"),
        }
        feats0_list = sample_point_patch_features_batch(
            readout_feature_maps[0::2],
            mkpts0_list,
            image_hws0,
            **patch_kw,
        )
        feats1_list = sample_point_patch_features_batch(
            readout_feature_maps[1::2],
            mkpts1_list,
            image_hws1,
            **patch_kw,
        )
        if center_features and readout_feature_maps.numel() > 0:
            mean0 = readout_feature_maps[0::2].mean(dim=(-2, -1))
            mean1 = readout_feature_maps[1::2].mean(dim=(-2, -1))
            feats0_list = [feats - mean0[idx : idx + 1] for idx, feats in enumerate(feats0_list)]
            feats1_list = [feats - mean1[idx : idx + 1] for idx, feats in enumerate(feats1_list)]
        feats0_list = [F.normalize(feats, dim=1, eps=1e-6) for feats in feats0_list]
        feats1_list = [F.normalize(feats, dim=1, eps=1e-6) for feats in feats1_list]
        return feats0_list, feats1_list

    feats0_list = []
    feats1_list = []
    for idx, mkpts0 in enumerate(mkpts0_list):
        image_idx0 = idx * 2
        feats0_list.append(
            readout_correspondence_features(
                feature_maps[image_idx0 : image_idx0 + 1],
                mkpts0,
                image_hws0[idx],
                **ro_kw,
            )
        )
    for idx, mkpts1 in enumerate(mkpts1_list):
        image_idx1 = idx * 2 + 1
        feats1_list.append(
            readout_correspondence_features(
                feature_maps[image_idx1 : image_idx1 + 1],
                mkpts1,
                image_hws1[idx],
                **ro_kw,
            )
        )
    return feats0_list, feats1_list


def _build_spatial_exclusion_mask(
    positive_pixels: torch.Tensor,
    candidate_pixels: torch.Tensor,
    *,
    radius: float,
) -> torch.Tensor:
    """[N_query, N_candidate] — True where candidate is too close to query's positive pixel."""
    if radius <= 0 or positive_pixels.numel() == 0:
        return torch.zeros(
            positive_pixels.shape[0],
            candidate_pixels.shape[0],
            dtype=torch.bool,
            device=positive_pixels.device,
        )
    positive_pixels = positive_pixels.float()
    candidate_pixels = candidate_pixels.float()
    if positive_pixels.shape[0] <= 4096 and candidate_pixels.shape[0] <= 4096:
        distances = torch.cdist(positive_pixels, candidate_pixels)
        return distances <= float(radius)

    out = torch.zeros(
        positive_pixels.shape[0],
        candidate_pixels.shape[0],
        dtype=torch.bool,
        device=positive_pixels.device,
    )
    chunk = 4096
    for start in range(0, candidate_pixels.shape[0], chunk):
        end = min(start + chunk, candidate_pixels.shape[0])
        dist = torch.cdist(positive_pixels, candidate_pixels[start:end])
        out[:, start:end] = dist <= float(radius)
    return out


def _weighted_mean(per_item: torch.Tensor, sample_weights: Optional[torch.Tensor]) -> torch.Tensor:
    if sample_weights is None or sample_weights.numel() != per_item.shape[0]:
        return per_item.mean()
    weights = torch.nan_to_num(
        sample_weights.to(
            device=per_item.device, dtype=per_item.dtype
        ).reshape(-1),
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    ).clamp_min(0.0)
    weights = weights / weights.mean().clamp_min(1e-6)
    return (per_item * weights).sum() / weights.sum().clamp_min(1e-6)


def _deduplicate_patch_pairs(
    matches: Dict[str, torch.Tensor],
    *,
    image_hw0: Tuple[int, int],
    image_hw1: Tuple[int, int],
    feature_map0: torch.Tensor,
    feature_map1: torch.Tensor,
    patch_size: int = 14,
) -> Dict[str, torch.Tensor]:
    """Keep high-confidence matches with one target per token in both views."""
    mkpts0 = matches["mkpts0"]
    mkpts1 = matches["mkpts1"]
    num_matches = min(int(mkpts0.shape[0]), int(mkpts1.shape[0]))
    filtered = dict(matches)
    filtered["patch_pairs_before"] = num_matches
    if num_matches <= 1:
        filtered["patch_pairs_after"] = num_matches
        return filtered

    ids0 = image_pixels_to_token_ids(
        mkpts0[:num_matches].to(feature_map0.device),
        image_hw0,
        tuple(int(value) for value in feature_map0.shape[-2:]),
        patch_size=patch_size,
    )
    ids1 = image_pixels_to_token_ids(
        mkpts1[:num_matches].to(feature_map1.device),
        image_hw1,
        tuple(int(value) for value in feature_map1.shape[-2:]),
        patch_size=patch_size,
    )
    confidence = matches.get("confidence")
    selected = highest_confidence_unique_endpoint_indices(
        ids0,
        ids1,
        confidence=confidence,
    )

    for key, value in matches.items():
        if (
            key in _PATCH_PAIR_NON_ALIGNED_TENSORS
            or not torch.is_tensor(value)
            or value.ndim == 0
            or value.numel() == 0
        ):
            continue
        if int(value.shape[0]) == num_matches:
            filtered[key] = value.index_select(0, selected.to(value.device))
    filtered["patch_pairs_after"] = int(selected.numel())
    filtered["patch_endpoint_one_to_one"] = True
    return filtered


@torch.no_grad()
def _sampled_bidirectional_retrieval_metrics(
    feats0: torch.Tensor,
    feats1: torch.Tensor,
    mkpts0: torch.Tensor,
    mkpts1: torch.Tensor,
    *,
    max_candidates: int = 512,
    exclusion_radius: float = 14.0,
) -> Dict[str, torch.Tensor]:
    """Measure real correspondence retrieval on a bounded deterministic subset."""
    num_matches = min(
        int(feats0.shape[0]),
        int(feats1.shape[0]),
        int(mkpts0.shape[0]),
        int(mkpts1.shape[0]),
    )
    zero = feats0.new_tensor(0.0)
    if num_matches < 2 or max_candidates < 2:
        return {
            "retrieval_num_candidates": torch.tensor(0, device=feats0.device),
            "retrieval_top1": zero,
            "retrieval_recall5": zero,
            "retrieval_top1_hits": zero,
            "retrieval_recall5_hits": zero,
            "retrieval_query_count": torch.tensor(0, device=feats0.device),
            "mean_hard_negative_similarity": zero,
            "mean_margin": zero,
            "hard_negative_sum": zero,
            "margin_valid_sum": zero,
            "hard_negative_query_count": torch.tensor(0, device=feats0.device),
        }
    candidate_count = min(num_matches, int(max_candidates))
    indices = torch.linspace(
        0,
        num_matches - 1,
        candidate_count,
        device=feats0.device,
    ).long()
    query0 = F.normalize(feats0.index_select(0, indices).detach(), dim=1, eps=1e-6)
    query1 = F.normalize(feats1.index_select(0, indices).detach(), dim=1, eps=1e-6)
    pixels0 = mkpts0[:num_matches].to(feats0.device).index_select(0, indices)
    pixels1 = mkpts1[:num_matches].to(feats0.device).index_select(0, indices)
    similarity = query0 @ query1.transpose(0, 1)
    labels = torch.arange(candidate_count, device=similarity.device)

    invalid01 = _build_spatial_exclusion_mask(
        pixels1,
        pixels1,
        radius=float(exclusion_radius),
    )
    invalid10 = _build_spatial_exclusion_mask(
        pixels0,
        pixels0,
        radius=float(exclusion_radius),
    )
    invalid01[labels, labels] = False
    invalid10[labels, labels] = False
    logits01 = similarity.masked_fill(invalid01, -torch.inf)
    logits10 = similarity.transpose(0, 1).masked_fill(invalid10, -torch.inf)

    non_diagonal = ~torch.eye(
        candidate_count,
        dtype=torch.bool,
        device=similarity.device,
    )
    valid_neg01 = non_diagonal & ~invalid01
    valid_neg10 = non_diagonal & ~invalid10
    retrieval_rows01 = valid_neg01.any(dim=1)
    retrieval_rows10 = valid_neg10.any(dim=1)
    top1_hits = (
        ((logits01.argmax(dim=1) == labels) & retrieval_rows01).float().sum()
        + ((logits10.argmax(dim=1) == labels) & retrieval_rows10).float().sum()
    )
    retrieval_query_count = int(
        retrieval_rows01.sum().item() + retrieval_rows10.sum().item()
    )
    top1 = top1_hits / max(retrieval_query_count, 1)
    topk = min(5, candidate_count)
    recall5_hits = (
        (
            (logits01.topk(topk, dim=1).indices == labels[:, None]).any(dim=1)
            & retrieval_rows01
        ).float().sum()
        + (
            (logits10.topk(topk, dim=1).indices == labels[:, None]).any(dim=1)
            & retrieval_rows10
        ).float().sum()
    )
    recall5 = recall5_hits / max(retrieval_query_count, 1)
    hard01 = similarity.masked_fill(~valid_neg01, -torch.inf).max(dim=1).values
    hard10 = similarity.transpose(0, 1).masked_fill(~valid_neg10, -torch.inf).max(dim=1).values
    valid_rows01 = torch.isfinite(hard01)
    valid_rows10 = torch.isfinite(hard10)
    positive = similarity.diagonal()
    hard_values = torch.cat([hard01[valid_rows01], hard10[valid_rows10]])
    margin_values = torch.cat(
        [
            positive[valid_rows01] - hard01[valid_rows01],
            positive[valid_rows10] - hard10[valid_rows10],
        ]
    )
    hard_mean = hard_values.mean() if hard_values.numel() else zero
    margin_mean = margin_values.mean() if margin_values.numel() else zero
    return {
        "retrieval_num_candidates": torch.tensor(candidate_count, device=feats0.device),
        "retrieval_top1": top1,
        "retrieval_recall5": recall5,
        "retrieval_top1_hits": top1_hits,
        "retrieval_recall5_hits": recall5_hits,
        "retrieval_query_count": torch.tensor(
            retrieval_query_count,
            device=feats0.device,
        ),
        "mean_hard_negative_similarity": hard_mean,
        "mean_margin": margin_mean,
        "hard_negative_sum": hard_values.sum() if hard_values.numel() else zero,
        "margin_valid_sum": margin_values.sum() if margin_values.numel() else zero,
        "hard_negative_query_count": torch.tensor(
            hard_values.numel(),
            device=feats0.device,
        ),
    }


def _aggregate_pair_metrics_by_overlap(
    pair_results: List[Dict[str, torch.Tensor]],
    overlap_bins: List[str],
) -> Dict[str, torch.Tensor]:
    device = (
        pair_results[0]["loss"].device
        if pair_results
        else torch.device("cpu")
    )
    zero = torch.tensor(0.0, device=device)
    output: Dict[str, torch.Tensor] = {}
    for bin_name in OVERLAP_BIN_NAMES:
        selected = [
            result
            for result, result_bin in zip(pair_results, overlap_bins)
            if str(result_bin) == bin_name
        ]
        output[f"overlap_{bin_name}_pairs"] = torch.tensor(
            len(selected),
            device=device,
        )
        loss_values = [item["loss"].detach() for item in selected]
        output[f"overlap_{bin_name}_loss_stopgrad_sum"] = (
            torch.stack(loss_values).sum() if loss_values else zero
        )
        for metric in (
            "student_pair_gain_raw_sum",
            "consensus_gain_raw_sum",
            "gain_match_count",
            "retrieval_top1_hits",
            "retrieval_recall5_hits",
            "retrieval_query_count",
            "margin_valid_sum",
            "hard_negative_query_count",
        ):
            values = [item.get(metric, zero) for item in selected]
            output[f"overlap_{bin_name}_{metric}"] = (
                torch.stack(values).sum() if values else zero
            )
    return output


def _teacher_stopgrad_from_features(
    feats0: torch.Tensor,
    feats1: torch.Tensor,
    teacher_feats0: torch.Tensor,
    teacher_feats1: torch.Tensor,
    *,
    sample_weights: Optional[torch.Tensor] = None,
    target_mode: str = "cross_view",
    target_override: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Dict[str, torch.Tensor]:
    """Align student views to opposite teachers or their shared spherical mean."""
    num_matches = min(feats0.shape[0], feats1.shape[0], teacher_feats0.shape[0], teacher_feats1.shape[0])
    if num_matches < 1:
        zero = feats0.sum() * 0.0 + feats1.sum() * 0.0
        return {
            "loss": zero,
            "loss_stopgrad": zero.detach(),
            "mean_positive_similarity": zero.detach(),
            "mean_anchor_similarity": zero.detach(),
            "retrieval_top1": zero.detach(),
            "num_matches": torch.tensor(0, device=feats0.device),
        }
    feats0 = feats0[:num_matches]
    feats1 = feats1[:num_matches]
    teacher_feats0 = teacher_feats0[:num_matches].to(device=feats0.device, dtype=feats0.dtype).detach()
    teacher_feats1 = teacher_feats1[:num_matches].to(device=feats1.device, dtype=feats1.dtype).detach()
    teacher0 = F.normalize(teacher_feats0, dim=1, eps=1e-6)
    teacher1 = F.normalize(teacher_feats1, dim=1, eps=1e-6)
    if str(target_mode) == "spherical_consensus":
        consensus = F.normalize(teacher0 + teacher1, dim=1, eps=1e-6)
        target0 = consensus
        target1 = consensus
    elif str(target_mode) == "cross_view":
        if target_override is not None:
            target0 = target_override[0][:num_matches].to(device=feats0.device, dtype=feats0.dtype)
            target1 = target_override[1][:num_matches].to(device=feats1.device, dtype=feats1.dtype)
        else:
            target0 = teacher1
            target1 = teacher0
        consensus = F.normalize(teacher0 + teacher1, dim=1, eps=1e-6)
    else:
        raise ValueError(f"Unsupported teacher stop-gradient target mode: {target_mode!r}")
    cos0 = (feats0 * target0).sum(dim=1)
    cos1 = (feats1 * target1).sum(dim=1)
    per_loss = 0.5 * ((1.0 - cos0) + (1.0 - cos1))
    loss = _weighted_mean(per_loss, sample_weights)
    mean_positive = (feats0 * feats1).sum(dim=1).mean()
    mean_anchor = 0.5 * (cos0.mean() + cos1.mean())
    teacher_pair_per_match = (teacher0 * teacher1).sum(dim=1)
    student_pair_per_match = (feats0 * feats1).sum(dim=1)
    student_consensus_per_match = 0.5 * (
        (feats0 * consensus).sum(dim=1)
        + (feats1 * consensus).sum(dim=1)
    )
    consensus_baseline_per_match = torch.sqrt(
        ((1.0 + teacher_pair_per_match) * 0.5).clamp_min(0.0)
    )
    teacher_pair = teacher_pair_per_match.mean()
    student_consensus = student_consensus_per_match.mean()
    student_pair_gain = (student_pair_per_match - teacher_pair_per_match).mean()
    consensus_baseline = consensus_baseline_per_match.mean()
    consensus_gain = (
        student_consensus_per_match - consensus_baseline_per_match
    ).mean()
    zero = feats0.new_tensor(0.0)
    return {
        "loss": loss,
        "loss_stopgrad": loss.detach(),
        "mean_positive_similarity": mean_positive.detach(),
        "mean_anchor_similarity": mean_anchor.detach(),
        "teacher_pair_similarity": teacher_pair.detach(),
        "student_consensus_similarity": student_consensus.detach(),
        "student_pair_gain": student_pair_gain.detach(),
        "consensus_baseline_similarity": consensus_baseline.detach(),
        "consensus_gain": consensus_gain.detach(),
        "student_pair_gain_raw_sum": (
            student_pair_per_match - teacher_pair_per_match
        ).sum().detach(),
        "consensus_gain_raw_sum": (
            student_consensus_per_match - consensus_baseline_per_match
        ).sum().detach(),
        "student_pair_similarity_raw_sum": student_pair_per_match.sum().detach(),
        "teacher_pair_similarity_raw_sum": teacher_pair_per_match.sum().detach(),
        "student_consensus_similarity_raw_sum": (
            student_consensus_per_match.sum().detach()
        ),
        "consensus_baseline_similarity_raw_sum": (
            consensus_baseline_per_match.sum().detach()
        ),
        "gain_match_count": torch.tensor(num_matches, device=feats0.device),
        "retrieval_top1": zero.detach(),
        "retrieval_recall5": zero.detach(),
        "mean_hard_negative_similarity": zero.detach(),
        "mean_margin": zero.detach(),
        "num_matches": torch.tensor(int(num_matches), device=feats0.device),
    }


def compute_avg_feature_batch_loss(
    feature_maps: torch.Tensor,
    matches_list: List[Dict[str, torch.Tensor]],
    image_hws0: List[Tuple[int, int]],
    image_hws1: List[Tuple[int, int]],
    *,
    loss_mode: str = "geom_teacher_stopgrad",
    max_matches_per_step: int = 0,
    use_confidence_weights: bool = False,
    center_features: bool = True,
    feature_readout: Optional[FeatureReadoutConfig] = None,
    readout_kwargs: Optional[Dict[str, Any]] = None,
    teacher_readout_kwargs: Optional[Dict[str, Any]] = None,
    teacher_feature_maps: Optional[torch.Tensor] = None,
    deduplicate_patch_pairs: bool = False,
    teacher_stopgrad_target: str = "cross_view",
    refine_targets: bool = False,
    group_gradient_mix: float = 0.0,
    train_retrieval_max_candidates: int = 512,
    train_retrieval_exclusion_radius: float = 14.0,
    collect_diagnostics: bool = True,
    profile_loss_stage_timing: bool = False,
) -> Dict[str, torch.Tensor]:
    """Batch loss for interleaved [img0,img1,...] pair feature maps."""
    if str(loss_mode) not in GEOM_TEACHER_STOPGRAD_LOSS_MODES:
        raise ValueError(
            f"Unsupported loss_mode={loss_mode!r}; expected one of "
            f"{sorted(GEOM_TEACHER_STOPGRAD_LOSS_MODES)}"
        )
    if feature_maps.shape[0] != 2 * len(matches_list):
        raise ValueError(
            f"feature_maps has {feature_maps.shape[0]} images for {len(matches_list)} pairs"
        )
    weighted = str(loss_mode).endswith("_weighted")
    ro_kw = _readout_kwargs_from_config(
        feature_readout,
        readout_kwargs,
        center_features=center_features,
    )
    teacher_ro_kw = dict(teacher_readout_kwargs) if teacher_readout_kwargs is not None else ro_kw
    teacher_ro_kw.setdefault("center_features", center_features)
    mkpts0_list = []
    mkpts1_list = []
    weights_list = []
    prepared_matches = []
    for idx, matches in enumerate(matches_list):
        if deduplicate_patch_pairs:
            matches = _deduplicate_patch_pairs(
                matches,
                image_hw0=image_hws0[idx],
                image_hw1=image_hws1[idx],
                feature_map0=feature_maps[idx * 2],
                feature_map1=feature_maps[idx * 2 + 1],
                patch_size=int(ro_kw.get("patch_size", 14)),
            )
        if max_matches_per_step > 0:
            match_subset = {
                "mkpts0": matches["mkpts0"],
                "mkpts1": matches["mkpts1"],
            }
            for key in (
                "confidence",
                "instance_ids0",
                "instance_ids1",
                "instance_contrast_valid",
            ):
                if key in matches:
                    match_subset[key] = matches[key]
            match_subset = subsample_matches(
                match_subset, max_matches_per_step
            )
            matches = {
                **matches,
                "mkpts0": match_subset["mkpts0"],
                "mkpts1": match_subset["mkpts1"],
            }
            for key in (
                "confidence",
                "instance_ids0",
                "instance_ids1",
                "instance_contrast_valid",
            ):
                if key in match_subset:
                    matches[key] = match_subset[key]
        mkpts0 = matches["mkpts0"]
        mkpts1 = matches["mkpts1"]
        num_matches = min(mkpts0.shape[0], mkpts1.shape[0])
        mkpts0 = mkpts0[:num_matches].to(feature_maps.device)
        mkpts1 = mkpts1[:num_matches].to(feature_maps.device)
        sample_weights = None
        if (
            (weighted or use_confidence_weights)
            and "confidence" in matches
            and matches["confidence"].numel() >= num_matches
        ):
            sample_weights = normalize_match_confidence(matches["confidence"][:num_matches])
        mkpts0_list.append(mkpts0)
        mkpts1_list.append(mkpts1)
        weights_list.append(sample_weights)
        prepared_matches.append(matches)

    (feats0_list, feats1_list), time_student_readout = _timed_cuda_call(
        bool(profile_loss_stage_timing),
        feature_maps.device,
        lambda: _readout_matched_feature_lists(
            feature_maps,
            prepared_matches,
            mkpts0_list,
            mkpts1_list,
            image_hws0,
            image_hws1,
            ro_kw,
            center_features=center_features,
        ),
    )
    if teacher_feature_maps is None:
        raise ValueError("teacher_stopgrad modes require teacher_feature_maps")
    with torch.no_grad():
        (
            teacher_feats0_list,
            teacher_feats1_list,
        ), time_teacher_readout = _timed_cuda_call(
            bool(profile_loss_stage_timing),
            teacher_feature_maps.device,
            lambda: _readout_matched_feature_lists(
                teacher_feature_maps,
                prepared_matches,
                mkpts0_list,
                mkpts1_list,
                image_hws0,
                image_hws1,
                teacher_ro_kw,
                center_features=bool(
                    teacher_ro_kw.get("center_features", center_features)
                ),
            ),
        )

    pair_results = []
    time_teacher_consistency = 0.0
    pair_loss_start = None
    if bool(profile_loss_stage_timing) and feature_maps.device.type == "cuda":
        pair_loss_start = torch.cuda.Event(enable_timing=True)
        pair_loss_start.record()
    for idx, (feats0, feats1) in enumerate(zip(feats0_list, feats1_list)):
        num_matches = min(feats0.shape[0], feats1.shape[0])
        if num_matches < 1:
            zero = _zero_loss(feature_maps[idx * 2 : idx * 2 + 1], feature_maps[idx * 2 + 1 : idx * 2 + 2])
            pair_results.append(
                {
                    "loss": zero,
                    "mean_positive_similarity": zero.detach(),
                    "mean_anchor_similarity": zero.detach(),
                    "retrieval_top1": zero.detach(),
                    "num_matches": torch.tensor(0, device=feature_maps.device),
                }
            )
            continue
        sample_weights = weights_list[idx]
        matches = prepared_matches[idx]
        if float(group_gradient_mix) > 0.0 and "instance_ids0" in matches:
            register_group_gradient_mix(
                feats0,
                matches["instance_ids0"],
                matches["instance_ids1"],
                mix_weight=float(group_gradient_mix),
            )
            register_group_gradient_mix(
                feats1,
                matches["instance_ids0"],
                matches["instance_ids1"],
                mix_weight=float(group_gradient_mix),
            )
        target_override = None
        refinement_stats: Dict[str, torch.Tensor] = {}
        if (
            bool(refine_targets)
            and str(teacher_stopgrad_target) == "cross_view"
            and "instance_ids0" in matches
            and "instance0" in matches
        ):
            refined = refine_frozen_targets(
                teacher_feats1_list[idx],
                teacher_feats0_list[idx],
                teacher_feature_maps[idx * 2],
                teacher_feature_maps[idx * 2 + 1],
                matches["instance0"],
                matches["instance1"],
                mkpts0_list[idx],
                mkpts1_list[idx],
                matches["instance_ids0"],
                matches["instance_ids1"],
                image_hws0[idx],
                image_hws1[idx],
                patch_size=int(ro_kw.get("patch_size", 14)),
            )
            if refined is not None:
                target_override = (refined["target0"], refined["target1"])
                refinement_stats = {
                    key: value
                    for key, value in refined.items()
                    if key not in ("target0", "target1")
                }
        result, elapsed_teacher_consistency = _timed_cuda_call(
            bool(profile_loss_stage_timing),
            feature_maps.device,
            lambda: _teacher_stopgrad_from_features(
                feats0,
                feats1,
                teacher_feats0_list[idx],
                teacher_feats1_list[idx],
                sample_weights=sample_weights,
                target_mode=teacher_stopgrad_target,
                target_override=target_override,
            ),
        )
        result.update(refinement_stats)
        time_teacher_consistency += elapsed_teacher_consistency
        if collect_diagnostics:
            retrieval = _sampled_bidirectional_retrieval_metrics(
                feats0,
                feats1,
                mkpts0_list[idx],
                mkpts1_list[idx],
                max_candidates=int(train_retrieval_max_candidates),
                exclusion_radius=float(train_retrieval_exclusion_radius),
            )
        else:
            zero = result["loss"].detach().new_zeros(())
            retrieval = {
                "retrieval_num_candidates": zero.to(dtype=torch.long),
                "retrieval_top1": zero,
                "retrieval_recall5": zero,
                "retrieval_top1_hits": zero,
                "retrieval_recall5_hits": zero,
                "retrieval_query_count": zero.to(dtype=torch.long),
                "mean_hard_negative_similarity": zero,
                "mean_margin": zero,
                "hard_negative_sum": zero,
                "margin_valid_sum": zero,
                "hard_negative_query_count": zero.to(dtype=torch.long),
            }
        result.update(retrieval)
        pair_results.append(result)

    time_pair_losses = 0.0
    if pair_loss_start is not None:
        pair_loss_end = torch.cuda.Event(enable_timing=True)
        pair_loss_end.record()
        pair_loss_end.synchronize()
        time_pair_losses = float(
            pair_loss_start.elapsed_time(pair_loss_end)
        ) / 1000.0
    time_loss_other = max(
        time_pair_losses - time_teacher_consistency,
        0.0,
    )
    if not pair_results:
        zero = _zero_loss(feature_maps)
        return {
            "loss": zero,
            "num_pairs": torch.tensor(0, device=feature_maps.device),
            "num_matches": torch.tensor(0, device=feature_maps.device),
        }

    losses = torch.stack([item["loss"] for item in pair_results])
    device = losses.device
    loss_total = losses.mean()
    num_pairs = len(pair_results)
    overlap_stats = _aggregate_pair_metrics_by_overlap(
        pair_results,
        [str(matches.get("overlap_bin", "")) for matches in prepared_matches],
    )
    return {
        "loss": loss_total,
        "loss_sum": loss_total.detach() * num_pairs,
        "loss_stopgrad_sum": torch.stack(
            [
                item.get("loss_stopgrad", torch.tensor(0.0, device=device))
                for item in pair_results
            ]
        ).sum(),
        "time_student_readout": torch.tensor(
            time_student_readout, device=device
        ),
        "time_teacher_readout": torch.tensor(
            time_teacher_readout, device=device
        ),
        "time_teacher_consistency": torch.tensor(
            time_teacher_consistency, device=device
        ),
        "time_loss_other": torch.tensor(time_loss_other, device=device),
        "num_pairs": torch.tensor(num_pairs, device=device),
        "num_matches": torch.stack([item["num_matches"] for item in pair_results]).sum(),
        "similarity_sum": torch.stack(
            [item["mean_positive_similarity"] for item in pair_results]
        ).sum(),
        "anchor_sim_sum": torch.stack(
            [item["mean_anchor_similarity"] for item in pair_results]
        ).sum(),
        "teacher_pair_similarity_sum": torch.stack(
            [item.get("teacher_pair_similarity", torch.tensor(0.0, device=device)) for item in pair_results]
        ).sum(),
        "student_consensus_similarity_sum": torch.stack(
            [
                item.get("student_consensus_similarity", torch.tensor(0.0, device=device))
                for item in pair_results
            ]
        ).sum(),
        "student_pair_gain_sum": torch.stack(
            [
                item.get("student_pair_gain_raw_sum", torch.tensor(0.0, device=device))
                for item in pair_results
            ]
        ).sum(),
        "consensus_baseline_similarity_sum": torch.stack(
            [
                item.get("consensus_baseline_similarity", torch.tensor(0.0, device=device))
                for item in pair_results
            ]
        ).sum(),
        "consensus_gain_sum": torch.stack(
            [
                item.get("consensus_gain_raw_sum", torch.tensor(0.0, device=device))
                for item in pair_results
            ]
        ).sum(),
        "gain_match_count": torch.stack(
            [item.get("gain_match_count", torch.tensor(0, device=device)) for item in pair_results]
        ).sum(),
        "student_pair_similarity_raw_sum": torch.stack(
            [
                item.get("student_pair_similarity_raw_sum", torch.tensor(0.0, device=device))
                for item in pair_results
            ]
        ).sum(),
        "teacher_pair_similarity_raw_sum": torch.stack(
            [
                item.get("teacher_pair_similarity_raw_sum", torch.tensor(0.0, device=device))
                for item in pair_results
            ]
        ).sum(),
        "student_consensus_similarity_raw_sum": torch.stack(
            [
                item.get("student_consensus_similarity_raw_sum", torch.tensor(0.0, device=device))
                for item in pair_results
            ]
        ).sum(),
        "consensus_baseline_similarity_raw_sum": torch.stack(
            [
                item.get("consensus_baseline_similarity_raw_sum", torch.tensor(0.0, device=device))
                for item in pair_results
            ]
        ).sum(),
        "retrieval_num_candidates": torch.stack(
            [
                item.get("retrieval_num_candidates", torch.tensor(0, device=device))
                for item in pair_results
            ]
        ).sum(),
        "retrieval_recall5_sum": torch.stack(
            [
                item.get("retrieval_recall5_hits", torch.tensor(0.0, device=device))
                for item in pair_results
            ]
        ).sum(),
        "retrieval_top1_hits": torch.stack(
            [item.get("retrieval_top1_hits", torch.tensor(0.0, device=device)) for item in pair_results]
        ).sum(),
        "retrieval_query_count": torch.stack(
            [item.get("retrieval_query_count", torch.tensor(0, device=device)) for item in pair_results]
        ).sum(),
        "hard_negative_valid_sum": torch.stack(
            [item.get("hard_negative_sum", torch.tensor(0.0, device=device)) for item in pair_results]
        ).sum(),
        "margin_valid_sum": torch.stack(
            [item.get("margin_valid_sum", torch.tensor(0.0, device=device)) for item in pair_results]
        ).sum(),
        "hard_negative_query_count": torch.stack(
            [
                item.get("hard_negative_query_count", torch.tensor(0, device=device))
                for item in pair_results
            ]
        ).sum(),
        "patch_pairs_before": torch.tensor(
            sum(int(item.get("patch_pairs_before", 0)) for item in prepared_matches),
            device=device,
        ),
        "patch_pairs_after": torch.tensor(
            sum(int(item.get("patch_pairs_after", 0)) for item in prepared_matches),
            device=device,
        ),
        "top1_sum": torch.stack([item["retrieval_top1"] for item in pair_results]).sum(),
        "hard_negative_similarity_sum": torch.stack(
            [item.get("mean_hard_negative_similarity", torch.tensor(0.0, device=device)) for item in pair_results]
        ).sum(),
        "margin_sum": torch.stack(
            [item.get("mean_margin", torch.tensor(0.0, device=device)) for item in pair_results]
        ).sum(),
        "refined_matches": torch.stack(
            [item.get("refined_matches", torch.tensor(0, device=device)) for item in pair_results]
        ).sum(),
        "admitted_relations": torch.stack(
            [item.get("admitted_relations", torch.tensor(0, device=device)) for item in pair_results]
        ).sum(),
        "interior_matches": torch.stack(
            [
                item.get("interior_matches0", torch.tensor(0.0, device=device))
                + item.get("interior_matches1", torch.tensor(0.0, device=device))
                for item in pair_results
            ]
        ).sum(),
        "boundary_matches": torch.stack(
            [
                item.get("boundary_matches0", torch.tensor(0.0, device=device))
                + item.get("boundary_matches1", torch.tensor(0.0, device=device))
                for item in pair_results
            ]
        ).sum(),
        **overlap_stats,
    }