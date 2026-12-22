"""Depth+pose geometry supervision for pair training."""

from __future__ import annotations

import hashlib
import json
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from utils.ape_pcdp_eval import _normalize_mask
from utils.correspondence_generator import build_geometry_correspondences
from utils.point_patch_alignment import (
    highest_confidence_unique_endpoint_indices,
    image_pixels_to_token_ids,
)
from utils.roma_supervision import spatially_stratified_subsample_matches
from utils.geometry_utils import (
    depth_hw,
    get_cam_to_world,
    intrinsics_from_view,
    scale_pixels_between_hw,
)
from utils.depth_geometry_cache import DepthGeometryCache


GEOM_ENDPOINT_PROTOCOL_VERSION = "two_view_anchor_transport_v1"


_DEPTH_MATCH_ALIGNED_KEYS = (
    "mkpts0",
    "mkpts1",
    "confidence",
    "match_world_points",
    "world_points",
    "instance_ids0",
    "instance_ids1",
    "instance_contrast_valid",
)


def _view_geometry_fingerprint(view: Dict) -> str:
    values = {
        "intrinsics": intrinsics_from_view(view).detach().cpu().tolist(),
        "cam_to_world": get_cam_to_world(view).detach().cpu().tolist(),
        "image_width": int(view.get("image_width", 0)),
        "image_height": int(view.get("image_height", 0)),
    }
    encoded = json.dumps(values, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()[:16]


def _used_spatial_cells(
    points: torch.Tensor,
    image_hw: Tuple[int, int],
    grid_rows: int,
    grid_cols: int,
) -> int:
    if points.numel() == 0:
        return 0
    image_h, image_w = image_hw
    rows = torch.clamp(
        (points[:, 1] * grid_rows / image_h).floor().long(),
        0,
        grid_rows - 1,
    )
    cols = torch.clamp(
        (points[:, 0] * grid_cols / image_w).floor().long(),
        0,
        grid_cols - 1,
    )
    return int(torch.unique(rows * grid_cols + cols).numel())


def _deduplicate_depth_token_endpoints(
    geom: Dict[str, torch.Tensor],
    *,
    image_hw0: Tuple[int, int],
    image_hw1: Tuple[int, int],
    patch_size: int,
) -> Dict[str, torch.Tensor]:
    """Keep a confidence-prioritized one-to-one matching between token endpoints."""
    mkpts0 = geom["mkpts0"]
    mkpts1 = geom["mkpts1"]
    count = min(int(mkpts0.shape[0]), int(mkpts1.shape[0]))
    if count <= 1:
        return geom
    if int(patch_size) <= 0:
        raise ValueError("token patch size must be positive")

    feature_hw0 = (
        max(int(image_hw0[0]) // int(patch_size), 1),
        max(int(image_hw0[1]) // int(patch_size), 1),
    )
    feature_hw1 = (
        max(int(image_hw1[0]) // int(patch_size), 1),
        max(int(image_hw1[1]) // int(patch_size), 1),
    )
    token_ids0 = image_pixels_to_token_ids(
        mkpts0[:count], image_hw0, feature_hw0, patch_size=int(patch_size)
    )
    token_ids1 = image_pixels_to_token_ids(
        mkpts1[:count], image_hw1, feature_hw1, patch_size=int(patch_size)
    )
    selected = highest_confidence_unique_endpoint_indices(
        token_ids0,
        token_ids1,
        confidence=geom.get("confidence"),
    )
    if int(selected.numel()) == count:
        return geom

    filtered = dict(geom)
    for key in _DEPTH_MATCH_ALIGNED_KEYS:
        value = geom.get(key)
        if not torch.is_tensor(value) or value.ndim == 0 or value.numel() == 0:
            continue
        if int(value.shape[0]) != count:
            raise ValueError(
                f"Declared depth-match tensor {key!r} has length "
                f"{value.shape[0]}, expected {count}"
            )
        filtered[key] = value.index_select(0, selected.to(value.device))
    return filtered


def _merge_bidirectional_geometry(
    forward: Dict[str, torch.Tensor],
    reverse: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Merge both query directions into canonical view0-to-view1 orientation."""
    return {
        "mkpts0": torch.cat([forward["mkpts0"], reverse["mkpts1"]], dim=0),
        "mkpts1": torch.cat([forward["mkpts1"], reverse["mkpts0"]], dim=0),
        "world_points": torch.cat(
            [forward["world_points"], reverse["world_points"]], dim=0
        ),
        "confidence": torch.cat(
            [forward["confidence"], reverse["confidence"]], dim=0
        ),
        "num_queries": forward["num_queries"] + reverse["num_queries"],
        "num_inliers": forward["num_inliers"] + reverse["num_inliers"],
        "num_forward_queries": forward["num_queries"],
        "num_reverse_queries": reverse["num_queries"],
        "num_forward_inliers": forward["num_inliers"],
        "num_reverse_inliers": reverse["num_inliers"],
    }


def prepare_depth_supervised_matches(
    sample: Dict,
    device: torch.device,
    *,
    query_stride: int = 4,
    max_geom_queries: int = 10000,
    max_3d_dist: float = 0.10,
    max_reproj_error: float = 4.0,
    max_depth_error: float = 0.02,
    use_instance_mask: bool = True,
    require_instance_consistency: bool = False,
    instance_invalid_id: int = 0,
    instance_filter_scope: str = "global",
    match_sampling_mode: str = "confidence",
    train_max_matches: int = 0,
    spatial_grid_rows: int = 12,
    spatial_grid_cols: int = 16,
    spatial_cell_cap: int = 128,
    bidirectional_queries: bool = False,
    token_dedup_before_sampling: bool = False,
    token_patch_size: int = 14,
    geometry_cache: Optional[DepthGeometryCache] = None,
    geometry_cache_config: Optional[Dict] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, int], Dict[str, torch.Tensor]]:
    """Build certified depth+pose correspondences for training."""
    image_hw0 = tuple(int(value) for value in sample["image0"].shape[-2:])
    image_hw1 = tuple(int(value) for value in sample["image1"].shape[-2:])
    geom = prepare_pair_geom_supervision(
        sample,
        device,
        query_stride=query_stride,
        max_geom_queries=max_geom_queries,
        max_3d_dist=max_3d_dist,
        max_reproj_error=max_reproj_error,
        max_depth_error=max_depth_error,
        use_instance_mask=use_instance_mask,
        require_instance_consistency=require_instance_consistency,
        instance_invalid_id=instance_invalid_id,
        instance_filter_scope=instance_filter_scope,
        bidirectional_queries=bidirectional_queries,
        geometry_cache=geometry_cache,
        geometry_cache_config=geometry_cache_config,
    )
    num_queries = int(geom["num_geom_queries"].detach().cpu())
    num_valid = int(geom["mkpts0"].shape[0])
    geom = dict(geom)
    geom["mkpts0"] = scale_pixels_between_hw(
        geom["mkpts0"],
        geom["depth_hw0"],
        image_hw0,
    )
    geom["mkpts1"] = scale_pixels_between_hw(
        geom["mkpts1"],
        geom["depth_hw1"],
        image_hw1,
    )
    geom["image_hw0"] = image_hw0
    geom["image_hw1"] = image_hw1
    num_before_token_dedup = int(geom["mkpts0"].shape[0])
    if bool(token_dedup_before_sampling):
        geom = _deduplicate_depth_token_endpoints(
            geom,
            image_hw0=image_hw0,
            image_hw1=image_hw1,
            patch_size=int(token_patch_size),
        )
    num_after_token_dedup = int(geom["mkpts0"].shape[0])
    if str(match_sampling_mode) == "spatial":
        geom = spatially_stratified_subsample_matches(
            geom,
            max_matches=int(train_max_matches),
            image_hw0=image_hw0,
            image_hw1=image_hw1,
            grid_rows=int(spatial_grid_rows),
            grid_cols=int(spatial_grid_cols),
            cell_cap=int(spatial_cell_cap),
            match_aligned_keys=_DEPTH_MATCH_ALIGNED_KEYS,
        )
    num_sampled = int(geom["mkpts0"].shape[0])
    endpoint_conflicts_after_spatial = 0
    if bool(token_dedup_before_sampling):
        geom = _deduplicate_depth_token_endpoints(
            geom,
            image_hw0=image_hw0,
            image_hw1=image_hw1,
            patch_size=int(token_patch_size),
        )
        endpoint_conflicts_after_spatial = num_sampled - int(
            geom["mkpts0"].shape[0]
        )
    num_after_endpoint_dedup = int(geom["mkpts0"].shape[0])
    if num_after_endpoint_dedup > 0:
        final_token_ids0 = image_pixels_to_token_ids(
            geom["mkpts0"][:num_after_endpoint_dedup],
            image_hw0,
            (
                max(int(image_hw0[0]) // int(token_patch_size), 1),
                max(int(image_hw0[1]) // int(token_patch_size), 1),
            ),
            patch_size=int(token_patch_size),
        )
        final_token_ids1 = image_pixels_to_token_ids(
            geom["mkpts1"][:num_after_endpoint_dedup],
            image_hw1,
            (
                max(int(image_hw1[0]) // int(token_patch_size), 1),
                max(int(image_hw1[1]) // int(token_patch_size), 1),
            ),
            patch_size=int(token_patch_size),
        )
        endpoint_conflicts_survived = num_after_endpoint_dedup - int(
            highest_confidence_unique_endpoint_indices(
                final_token_ids0,
                final_token_ids1,
            ).numel()
        )
    else:
        endpoint_conflicts_survived = 0
    endpoint_conflicts_input = num_before_token_dedup - num_after_token_dedup
    endpoint_conflicts_removed = (
        endpoint_conflicts_input + endpoint_conflicts_after_spatial
    )
    matches = {
        "mkpts0": geom["mkpts0"],
        "mkpts1": geom["mkpts1"],
        "confidence": geom["confidence"],
    }
    pipeline = {
        "matches_geom_queries": num_queries,
        "matches_after_ransac": num_valid,
        "matches_after_confidence": num_valid,
        "matches_after_cycle": num_valid,
        "matches_forward_queries": int(
            geom.get("num_forward_queries", geom["num_geom_queries"])
            .detach()
            .cpu()
        ),
        "matches_reverse_queries": int(
            geom.get(
                "num_reverse_queries", torch.tensor(0, device=geom["mkpts0"].device)
            )
            .detach()
            .cpu()
        ),
        "matches_forward_valid": int(
            geom.get(
                "num_forward_inliers", torch.tensor(num_valid, device=geom["mkpts0"].device)
            )
            .detach()
            .cpu()
        ),
        "matches_reverse_valid": int(
            geom.get(
                "num_reverse_inliers", torch.tensor(0, device=geom["mkpts0"].device)
            )
            .detach()
            .cpu()
        ),
        "matches_bidirectional_before_token_dedup": num_before_token_dedup,
        "matches_after_token_dedup": num_after_token_dedup,
        "matches_after_endpoint_dedup": num_after_endpoint_dedup,
        "matches_endpoint_conflicts_after_spatial": (
            endpoint_conflicts_after_spatial
        ),
        "matches_endpoint_conflicts_input": endpoint_conflicts_input,
        "matches_endpoint_conflicts_removed": endpoint_conflicts_removed,
        "matches_endpoint_conflicts_survived": endpoint_conflicts_survived,
        "token_pair_dedup_keep_fraction": (
            float(num_after_token_dedup) / max(float(num_before_token_dedup), 1.0)
        ),
        "token_endpoint_dedup_keep_fraction": (
            float(num_after_token_dedup) / max(float(num_before_token_dedup), 1.0)
        ),
        "token_endpoint_one_to_one": bool(token_dedup_before_sampling)
        and endpoint_conflicts_survived == 0,
        "matches_before_spatial_sampling": num_after_token_dedup,
        "matches_after_spatial_sampling": num_sampled,
        "matches_final": num_after_endpoint_dedup,
    }
    if str(match_sampling_mode) == "spatial":
        pipeline["spatial_used_cells0"] = _used_spatial_cells(
            geom["mkpts0"],
            image_hw0,
            int(spatial_grid_rows),
            int(spatial_grid_cols),
        )
        pipeline["spatial_used_cells1"] = _used_spatial_cells(
            geom["mkpts1"],
            image_hw1,
            int(spatial_grid_rows),
            int(spatial_grid_cols),
        )
    if int(geom.get("num_instance_before", torch.tensor(-1)).detach().cpu()) >= 0:
        if str(geom.get("instance_filter_scope", "global")) == "contrast_only":
            pipeline["matches_before_contrast_validity"] = int(
                geom["num_instance_before"].detach().cpu()
            )
            pipeline["matches_contrast_valid"] = int(
                geom["num_instance_after"].detach().cpu()
            )
        else:
            pipeline["matches_before_instance_filter"] = int(
                geom["num_instance_before"].detach().cpu()
            )
            pipeline["matches_after_instance_filter"] = int(
                geom["num_instance_after"].detach().cpu()
            )
    return matches, pipeline, geom


def _normalize_depth(depth: torch.Tensor) -> torch.Tensor:
    if depth.ndim == 4:
        return depth.squeeze(0)
    return depth


def mask_at_depth_resolution(mask: Optional[torch.Tensor], depth: torch.Tensor) -> Optional[torch.Tensor]:
    if mask is None:
        return None
    mask = _normalize_mask(mask)
    if tuple(mask.shape[-2:]) == (1, 1):
        return None
    target_h, target_w = depth_hw(depth)
    if tuple(mask.shape[-2:]) != (target_h, target_w):
        while mask.ndim < 4:
            mask = mask.unsqueeze(0)
        mask = F.interpolate(mask.float(), size=(target_h, target_w), mode="nearest")
    while mask.ndim > 3:
        mask = mask.squeeze(0)
    return mask


def instance_at_depth_resolution(instance: Optional[torch.Tensor], depth: torch.Tensor) -> Optional[torch.Tensor]:
    if instance is None:
        return None
    if instance.ndim == 4:
        instance = instance.squeeze(0)
    if instance.ndim == 3 and instance.shape[0] == 1:
        instance = instance.squeeze(0)
    if tuple(instance.shape[-2:]) == (1, 1):
        return None
    target_h, target_w = depth_hw(depth)
    if tuple(instance.shape[-2:]) != (target_h, target_w):
        instance_4d = instance[None, None].float()
        instance = F.interpolate(instance_4d, size=(target_h, target_w), mode="nearest").squeeze(0).squeeze(0)
    return instance.to(dtype=torch.long)


def _sample_instance_ids(instance: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    height, width = instance.shape[-2:]
    xy = torch.round(points).to(dtype=torch.long)
    x = xy[:, 0].clamp(0, width - 1)
    y = xy[:, 1].clamp(0, height - 1)
    return instance[y, x]


def _filter_geom_by_instance(
    geom: Dict[str, torch.Tensor],
    instance0: Optional[torch.Tensor],
    instance1: Optional[torch.Tensor],
    *,
    require_same_id: bool = False,
    invalid_id: int = 0,
    filter_scope: str = "global",
) -> Dict[str, torch.Tensor]:
    if instance0 is None or instance1 is None or geom["mkpts0"].numel() == 0:
        return geom

    mkpts0 = geom["mkpts0"]
    mkpts1 = geom["mkpts1"]
    ids0 = _sample_instance_ids(instance0.to(device=mkpts0.device), mkpts0)
    ids1 = _sample_instance_ids(instance1.to(device=mkpts1.device), mkpts1)
    keep = (ids0 != int(invalid_id)) & (ids1 != int(invalid_id))
    if require_same_id:
        keep = keep & (ids0 == ids1)

    if str(filter_scope) == "contrast_only":
        attached = dict(geom)
        num_matches = int(mkpts0.shape[0])
        attached["instance_ids0"] = ids0
        attached["instance_ids1"] = ids1
        attached["instance_contrast_valid"] = keep
        attached["num_instance_before"] = torch.tensor(
            num_matches, device=mkpts0.device
        )
        attached["num_instance_after"] = torch.tensor(
            int(keep.sum().item()), device=mkpts0.device
        )
        attached["instance_filter_scope"] = "contrast_only"
        return attached
    if str(filter_scope) != "global":
        raise ValueError("filter_scope must be 'global' or 'contrast_only'")

    filtered = dict(geom)
    num_matches = int(mkpts0.shape[0])
    for key, value in geom.items():
        if torch.is_tensor(value) and value.ndim > 0 and int(value.shape[0]) == num_matches:
            filtered[key] = value[keep]
    filtered["instance_ids0"] = ids0[keep]
    filtered["instance_ids1"] = ids1[keep]
    filtered["num_instance_before"] = torch.tensor(num_matches, device=mkpts0.device)
    filtered["num_instance_after"] = torch.tensor(int(keep.sum().item()), device=mkpts0.device)
    filtered["num_inliers"] = torch.tensor(int(keep.sum().item()), device=mkpts0.device)
    filtered["instance_filter_scope"] = "global"
    return filtered


@torch.no_grad()
def prepare_pair_geom_supervision(
    sample: Dict,
    device: torch.device,
    *,
    query_stride: int = 8,
    max_geom_queries: int = 3000,
    max_3d_dist: float = 0.10,
    max_reproj_error: float = 4.0,
    max_depth_error: float = 0.02,
    use_instance_mask: bool = True,
    require_instance_consistency: bool = False,
    instance_invalid_id: int = 0,
    instance_filter_scope: str = "global",
    bidirectional_queries: bool = False,
    geometry_cache: Optional[DepthGeometryCache] = None,
    geometry_cache_config: Optional[Dict] = None,
) -> Dict[str, torch.Tensor]:
    depth0 = _normalize_depth(sample["depth0"]).to(device)
    depth1 = _normalize_depth(sample["depth1"]).to(device)
    hw0 = depth_hw(depth0)
    hw1 = depth_hw(depth1)
    mask0 = sample.get("mask0") if use_instance_mask else None
    mask1 = sample.get("mask1") if use_instance_mask else None

    mask0_d = mask_at_depth_resolution(mask0, depth0)
    mask1_d = mask_at_depth_resolution(mask1, depth1)
    instance0_d = instance_at_depth_resolution(sample.get("instance0"), depth0) if use_instance_mask else None
    instance1_d = instance_at_depth_resolution(sample.get("instance1"), depth1) if use_instance_mask else None
    def compute_geometry():
        forward = build_geometry_correspondences(
            depth0,
            depth1,
            sample["view0"],
            sample["view1"],
            hw0,
            hw1,
            mask0=mask0_d,
            mask1=mask1_d,
            query_stride=query_stride,
            max_queries=max_geom_queries,
            max_3d_dist=max_3d_dist,
            max_reproj_error=max_reproj_error,
            max_depth_error=max_depth_error,
        )
        if not bool(bidirectional_queries):
            forward["num_forward_queries"] = forward["num_queries"]
            forward["num_reverse_queries"] = torch.tensor(0, device=device)
            forward["num_forward_inliers"] = forward["num_inliers"]
            forward["num_reverse_inliers"] = torch.tensor(0, device=device)
            return forward
        reverse = build_geometry_correspondences(
            depth1,
            depth0,
            sample["view1"],
            sample["view0"],
            hw1,
            hw0,
            mask0=mask1_d,
            mask1=mask0_d,
            query_stride=query_stride,
            max_queries=max_geom_queries,
            max_3d_dist=max_3d_dist,
            max_reproj_error=max_reproj_error,
            max_depth_error=max_depth_error,
        )
        return _merge_bidirectional_geometry(forward, reverse)

    if geometry_cache is not None and geometry_cache.enabled:
        config = {
            **dict(geometry_cache_config or {}),
            "query_stride": int(query_stride),
            "max_queries": int(max_geom_queries),
            "max_3d_dist": float(max_3d_dist),
            "max_reproj_error": float(max_reproj_error),
            "max_depth_error": float(max_depth_error),
            "use_valid_mask": bool(mask0_d is not None or mask1_d is not None),
            "mask0_present": bool(mask0_d is not None),
            "mask1_present": bool(mask1_d is not None),
            "depth_hw0": list(hw0),
            "depth_hw1": list(hw1),
            "view0": _view_geometry_fingerprint(sample["view0"]),
            "view1": _view_geometry_fingerprint(sample["view1"]),
        }
        if bool(bidirectional_queries):
            config["bidirectional_queries"] = True
        geom = geometry_cache.get_or_compute(
            str(sample["scene_name"]),
            str(sample["image_id0"]),
            str(sample["image_id1"]),
            config=config,
            compute_fn=compute_geometry,
            device=device,
        )
    else:
        geom = compute_geometry()
    if "num_forward_queries" not in geom:
        geom["num_forward_queries"] = geom["num_queries"]
        geom["num_reverse_queries"] = torch.tensor(0, device=device)
        geom["num_forward_inliers"] = geom["num_inliers"]
        geom["num_reverse_inliers"] = torch.tensor(0, device=device)
    geom = _filter_geom_by_instance(
        geom,
        instance0_d,
        instance1_d,
        require_same_id=require_instance_consistency,
        invalid_id=instance_invalid_id,
        filter_scope=instance_filter_scope,
    )
    return {
        "depth_hw0": hw0,
        "depth_hw1": hw1,
        "mkpts0": geom["mkpts0"],
        "mkpts1": geom["mkpts1"],
        "confidence": geom["confidence"],
        "num_geom_queries": geom["num_queries"],
        "num_forward_queries": geom["num_forward_queries"],
        "num_reverse_queries": geom["num_reverse_queries"],
        "num_forward_inliers": geom["num_forward_inliers"],
        "num_reverse_inliers": geom["num_reverse_inliers"],
        "num_instance_before": geom.get("num_instance_before", torch.tensor(-1, device=device)),
        "num_instance_after": geom.get("num_instance_after", torch.tensor(-1, device=device)),
        "match_world_points": geom["world_points"],
        "instance_ids0": geom.get("instance_ids0", torch.empty(0, dtype=torch.long, device=device)),
        "instance_ids1": geom.get("instance_ids1", torch.empty(0, dtype=torch.long, device=device)),
        "instance_contrast_valid": geom.get(
            "instance_contrast_valid",
            torch.empty(0, dtype=torch.bool, device=device),
        ),
        "instance_filter_scope": geom.get("instance_filter_scope", "global"),
        "instance0": instance0_d if instance0_d is not None else torch.empty(0, dtype=torch.long, device=device),
        "instance1": instance1_d if instance1_d is not None else torch.empty(0, dtype=torch.long, device=device),
    }
