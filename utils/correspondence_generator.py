from typing import Dict, Optional, Tuple

import torch

from utils.geometry_utils import (
    depth_hw,
    get_cam_to_world,
    intrinsics_for_depth,
    project_points,
    sample_depth_at_points,
    unproject_points,
)


def sample_stratified_grid(
    image_hw: Tuple[int, int],
    *,
    stride: int = 16,
    max_points: int = 512,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Return xy query points sampled from a regular image grid."""
    height, width = image_hw
    ys = torch.arange(stride // 2, height, stride, dtype=torch.float32, device=device)
    xs = torch.arange(stride // 2, width, stride, dtype=torch.float32, device=device)
    if ys.numel() == 0 or xs.numel() == 0:
        return torch.zeros(0, 2, dtype=torch.float32, device=device)

    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    points = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=1)
    if max_points > 0 and points.shape[0] > max_points:
        indices = torch.linspace(0, points.shape[0] - 1, max_points, device=device).long()
        points = points[indices]
    return points


def generate_candidate_points(
    image_hw: Tuple[int, int],
    *,
    stride: int = 8,
    max_points: int = 4096,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    return sample_stratified_grid(image_hw, stride=stride, max_points=max_points, device=device)


def _tensor_error_stats(values: torch.Tensor, prefix: str) -> Dict[str, float]:
    """mean / median / p95 / max for a 1D error tensor (finite values only)."""
    if values.numel() == 0:
        return {}
    finite = values[torch.isfinite(values)]
    if finite.numel() == 0:
        return {}
    return {
        f"{prefix}_mean": float(finite.mean().item()),
        f"{prefix}_median": float(finite.median().item()),
        f"{prefix}_p95": float(torch.quantile(finite, 0.95).item()),
        f"{prefix}_max": float(finite.max().item()),
    }


def summarize_sgi_validation(
    *,
    num_queries: int,
    valid_mask: torch.Tensor,
    dist_3d: torch.Tensor,
    reproj_error_0: torch.Tensor,
    reproj_error_1: torch.Tensor,
    depth_error: torch.Tensor,
    confidence: torch.Tensor,
    base_mask: torch.Tensor,
    pass_3d: torch.Tensor,
    pass_reproj0: torch.Tensor,
    pass_reproj1: torch.Tensor,
    pass_depth: torch.Tensor,
) -> Dict[str, float]:
    """Funnel + inlier vs rejected error stats (for probe / validate scripts)."""
    n = max(int(num_queries), 1)
    inlier = valid_mask
    # Only compare errors on points that passed depth/mask/bounds; base failures have inf reproj.
    rejected_sgi = base_mask & ~valid_mask

    funnel_base = int(base_mask.sum().item())
    funnel_3d = int((base_mask & pass_3d).sum().item())
    funnel_r0 = int((base_mask & pass_3d & pass_reproj0).sum().item())
    funnel_r1 = int((base_mask & pass_3d & pass_reproj0 & pass_reproj1).sum().item())
    funnel_depth = int((base_mask & pass_3d & pass_reproj0 & pass_reproj1 & pass_depth).sum().item())
    num_inliers = int(inlier.sum().item())
    num_rejected = int(num_queries) - num_inliers

    report: Dict[str, float] = {
        "sgi_num_queries": float(num_queries),
        "sgi_num_base_valid": float(funnel_base),
        "sgi_num_pass_3d": float(funnel_3d),
        "sgi_num_pass_reproj0": float(funnel_r0),
        "sgi_num_pass_reproj1": float(funnel_r1),
        "sgi_num_pass_depth": float(funnel_depth),
        "sgi_num_inliers": float(num_inliers),
        "sgi_num_rejected": float(num_rejected),
        "sgi_inlier_rate": float(num_inliers) / n,
        "sgi_reject_rate": float(num_rejected) / n,
        "sgi_reject_fail_3d": float((base_mask & ~pass_3d).sum().item()),
        "sgi_reject_fail_reproj0": float((base_mask & pass_3d & ~pass_reproj0).sum().item()),
        "sgi_reject_fail_reproj1": float((base_mask & pass_3d & pass_reproj0 & ~pass_reproj1).sum().item()),
        "sgi_reject_fail_depth": float((base_mask & pass_3d & pass_reproj0 & pass_reproj1 & ~pass_depth).sum().item()),
        "sgi_reject_fail_base": float((~base_mask).sum().item()),
        "sgi_num_rejected_after_base": float(rejected_sgi.sum().item()),
    }
    if inlier.any():
        report.update(_tensor_error_stats(dist_3d[inlier], "sgi_inlier_dist_3d_m"))
        report.update(_tensor_error_stats(reproj_error_0[inlier], "sgi_inlier_reproj0_px"))
        report.update(_tensor_error_stats(reproj_error_1[inlier], "sgi_inlier_reproj1_px"))
        report.update(_tensor_error_stats(depth_error[inlier], "sgi_inlier_depth_err_m"))
        report.update(_tensor_error_stats(confidence[inlier], "sgi_inlier_confidence"))
    if rejected_sgi.any():
        report.update(_tensor_error_stats(dist_3d[rejected_sgi], "sgi_rejected_dist_3d_m"))
        report.update(_tensor_error_stats(reproj_error_0[rejected_sgi], "sgi_rejected_reproj0_px"))
        report.update(_tensor_error_stats(reproj_error_1[rejected_sgi], "sgi_rejected_reproj1_px"))
        report.update(_tensor_error_stats(depth_error[rejected_sgi], "sgi_rejected_depth_err_m"))
    return report


def _geom_confidence(
    dist_3d: torch.Tensor,
    reproj_error_0: torch.Tensor,
    reproj_error_1: torch.Tensor,
    depth_error: torch.Tensor,
    *,
    max_3d_dist: float,
    max_reproj_error: float,
    max_depth_error: float,
) -> torch.Tensor:
    """Soft quality score for SGI inliers; same taus as hard thresholds."""
    return (
        torch.exp(-dist_3d / max(max_3d_dist, 1e-6))
        * torch.exp(-reproj_error_0 / max(max_reproj_error, 1e-6))
        * torch.exp(-reproj_error_1 / max(max_reproj_error, 1e-6))
        * torch.exp(-depth_error / max(max_depth_error, 1e-6))
    )


def build_geometry_correspondences(
    depth0: torch.Tensor,
    depth1: torch.Tensor,
    view0: Dict,
    view1: Dict,
    image_hw0: Tuple[int, int],
    image_hw1: Tuple[int, int],
    *,
    mask0: torch.Tensor = None,
    mask1: torch.Tensor = None,
    query_stride: int = 16,
    max_queries: int = 512,
    max_3d_dist: float = 0.05,
    max_reproj_error: float = 2.0,
    max_depth_error: float = 0.02,
    min_depth: float = 1e-6,
    return_sgi_report: bool = True,
) -> Dict[str, torch.Tensor]:
    """Depth+pose correspondences with SGI validation (3D + bidirectional 2D cycle + depth)."""
    device = depth0.device
    depth0 = depth0.to(device=device, dtype=torch.float32)
    depth1 = depth1.to(device=device, dtype=torch.float32)
    depth_hw0 = depth_hw(depth0)
    depth_hw1 = depth_hw(depth1)
    mkpts0 = sample_stratified_grid(
        depth_hw0,
        stride=query_stride,
        max_points=max_queries,
        device=device,
    )
    empty = {
        "mkpts0": torch.zeros(0, 2, dtype=torch.float32, device=device),
        "mkpts1": torch.zeros(0, 2, dtype=torch.float32, device=device),
        "world_points": torch.zeros(0, 3, dtype=torch.float32, device=device),
        "depth_error": torch.zeros(0, dtype=torch.float32, device=device),
        "dist_3d": torch.zeros(0, dtype=torch.float32, device=device),
        "reproj_error": torch.zeros(0, dtype=torch.float32, device=device),
        "reproj_error_0": torch.zeros(0, dtype=torch.float32, device=device),
        "reproj_error_1": torch.zeros(0, dtype=torch.float32, device=device),
        "confidence": torch.zeros(0, dtype=torch.float32, device=device),
        "valid_mask": torch.zeros(0, dtype=torch.bool, device=device),
        "num_queries": torch.tensor(0, device=device),
        "num_inliers": torch.tensor(0, device=device),
    }
    if mkpts0.numel() == 0:
        if return_sgi_report:
            empty["sgi_report"] = summarize_sgi_validation(
                num_queries=0,
                valid_mask=empty["valid_mask"],
                dist_3d=empty["dist_3d"],
                reproj_error_0=empty["reproj_error_0"],
                reproj_error_1=empty["reproj_error_1"],
                depth_error=empty["depth_error"],
                confidence=empty["confidence"],
                base_mask=empty["valid_mask"],
                pass_3d=empty["valid_mask"],
                pass_reproj0=empty["valid_mask"],
                pass_reproj1=empty["valid_mask"],
                pass_depth=empty["valid_mask"],
            )
        return empty

    intrinsics0 = intrinsics_for_depth(view0, depth0, device=device)
    intrinsics1 = intrinsics_for_depth(view1, depth1, device=device)
    cam_to_world0 = get_cam_to_world(view0).to(device)
    cam_to_world1 = get_cam_to_world(view1).to(device)

    z0, valid0 = sample_depth_at_points(depth0, mkpts0, min_depth=min_depth)
    points0_world = unproject_points(mkpts0, z0, intrinsics0, cam_to_world0)
    mkpts1, projected_depth1 = project_points(points0_world, intrinsics1, cam_to_world1)
    sampled_depth1, valid1 = sample_depth_at_points(depth1, mkpts1, min_depth=min_depth)
    depth_error = torch.abs(sampled_depth1 - projected_depth1)

    points1_world = unproject_points(mkpts1, sampled_depth1, intrinsics1, cam_to_world1)
    mkpts0_reproj, _ = project_points(points1_world, intrinsics0, cam_to_world0)
    reproj_error_0 = torch.linalg.norm(mkpts0_reproj - mkpts0, dim=1)

    height0, width0 = depth_hw0
    mkpts0_cycle, _ = project_points(points1_world, intrinsics0, cam_to_world0)
    in_bounds0_cycle = (
        (mkpts0_cycle[:, 0] >= 0)
        & (mkpts0_cycle[:, 0] < width0)
        & (mkpts0_cycle[:, 1] >= 0)
        & (mkpts0_cycle[:, 1] < height0)
    )
    z0_cycle, valid0_cycle = sample_depth_at_points(depth0, mkpts0_cycle, min_depth=min_depth)
    points0_cycle_world = unproject_points(mkpts0_cycle, z0_cycle, intrinsics0, cam_to_world0)
    mkpts1_reproj, _ = project_points(points0_cycle_world, intrinsics1, cam_to_world1)
    reproj_error_1 = torch.linalg.norm(mkpts1_reproj - mkpts1, dim=1)

    dist_3d = torch.linalg.norm(points0_world - points1_world, dim=1)

    height1, width1 = depth_hw1
    in_bounds1 = (
        (mkpts1[:, 0] >= 0)
        & (mkpts1[:, 0] < width1)
        & (mkpts1[:, 1] >= 0)
        & (mkpts1[:, 1] < height1)
    )
    valid_mask0 = torch.ones_like(valid0)
    valid_mask1 = torch.ones_like(valid1)
    if mask0 is not None:
        mask0 = mask0.to(device=device, dtype=torch.float32)
        if mask0.shape[-2:] != (1, 1):
            _, valid_mask0 = sample_depth_at_points(mask0, mkpts0, min_depth=0.5)
    if mask1 is not None:
        mask1 = mask1.to(device=device, dtype=torch.float32)
        if mask1.shape[-2:] != (1, 1):
            _, valid_mask1 = sample_depth_at_points(mask1, mkpts1, min_depth=0.5)
    valid_projected_depth = projected_depth1 > min_depth
    base_mask = (
        valid0
        & valid1
        & valid0_cycle
        & valid_mask0
        & valid_mask1
        & in_bounds1
        & in_bounds0_cycle
        & valid_projected_depth
        & torch.isfinite(depth_error)
        & torch.isfinite(dist_3d)
        & torch.isfinite(reproj_error_0)
        & torch.isfinite(reproj_error_1)
    )
    pass_3d = dist_3d <= max_3d_dist
    pass_reproj0 = reproj_error_0 <= max_reproj_error
    pass_reproj1 = reproj_error_1 <= max_reproj_error
    pass_depth = depth_error <= max_depth_error
    valid_mask = base_mask & pass_3d & pass_reproj0 & pass_reproj1 & pass_depth
    confidence = _geom_confidence(
        dist_3d,
        reproj_error_0,
        reproj_error_1,
        depth_error,
        max_3d_dist=max_3d_dist,
        max_reproj_error=max_reproj_error,
        max_depth_error=max_depth_error,
    )

    num_queries = int(mkpts0.shape[0])
    num_inliers = int(valid_mask.sum().item())
    out = {
        "mkpts0": mkpts0[valid_mask],
        "mkpts1": mkpts1[valid_mask],
        "world_points": points0_world[valid_mask],
        "depth_error": depth_error[valid_mask],
        "dist_3d": dist_3d[valid_mask],
        "reproj_error": reproj_error_0[valid_mask],
        "reproj_error_0": reproj_error_0[valid_mask],
        "reproj_error_1": reproj_error_1[valid_mask],
        "confidence": confidence[valid_mask],
        "valid_mask": valid_mask,
        "num_queries": torch.tensor(num_queries, device=device),
        "num_inliers": torch.tensor(num_inliers, device=device),
    }
    if return_sgi_report:
        out["sgi_report"] = summarize_sgi_validation(
            num_queries=num_queries,
            valid_mask=valid_mask,
            dist_3d=dist_3d,
            reproj_error_0=reproj_error_0,
            reproj_error_1=reproj_error_1,
            depth_error=depth_error,
            confidence=confidence,
            base_mask=base_mask,
            pass_3d=pass_3d,
            pass_reproj0=pass_reproj0,
            pass_reproj1=pass_reproj1,
            pass_depth=pass_depth,
        )
    return out
