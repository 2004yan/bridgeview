import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def build_intrinsics_from_fov(
    fov_x: float,
    fov_y: float,
    width: int,
    height: int,
    *,
    dtype: torch.dtype = torch.float32,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Build a pinhole camera matrix from FoV metadata."""
    fx = width / (2.0 * math.tan(float(fov_x) / 2.0))
    fy = height / (2.0 * math.tan(float(fov_y) / 2.0))
    cx = width / 2.0
    cy = height / 2.0
    return torch.tensor(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        dtype=dtype,
        device=device,
    )


def invert_rigid_4x4(transform: torch.Tensor) -> torch.Tensor:
    """Invert a 4x4 rigid SE(3) matrix without torch.linalg (thread-safe on CUDA)."""
    transform = transform.to(dtype=torch.float32)
    if transform.shape != (4, 4):
        raise ValueError(f"invert_rigid_4x4 expects 4x4, got {tuple(transform.shape)}")
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    rotation_inv = rotation.transpose(0, 1)
    translation_inv = -(rotation_inv @ translation)
    inverse = torch.zeros(4, 4, dtype=transform.dtype, device=transform.device)
    inverse[:3, :3] = rotation_inv
    inverse[:3, 3] = translation_inv
    inverse[3, 3] = 1.0
    return inverse


def warmup_torch_linalg(device: torch.device) -> None:
    """Pre-initialize torch.linalg on device before threaded match/geom prep."""
    if device.type != "cuda":
        return
    eye = torch.eye(4, dtype=torch.float32, device=device)
    _ = torch.linalg.inv(eye)


def get_cam_to_world(view: Dict) -> torch.Tensor:
    """Return a column-vector camera-to-world matrix from view metadata."""
    if "cam_to_world" in view:
        cam_to_world = torch.as_tensor(view["cam_to_world"], dtype=torch.float32)
        return cam_to_world.contiguous()

    if "world_view_transform" not in view:
        raise KeyError("view must contain either 'cam_to_world' or 'world_view_transform'")

    world_view_transform = torch.as_tensor(view["world_view_transform"], dtype=torch.float32)
    world_to_cam = world_view_transform.transpose(0, 1).contiguous()
    return invert_rigid_4x4(world_to_cam)


def depth_hw(depth: torch.Tensor) -> Tuple[int, int]:
    """Return (height, width) of a depth map."""
    if depth.ndim == 3:
        depth = depth.squeeze(0)
    if depth.ndim != 2:
        raise ValueError("depth must have shape HxW or 1xHxW")
    return int(depth.shape[0]), int(depth.shape[1])


def intrinsics_for_depth(view: Dict, depth: torch.Tensor, *, device: Optional[torch.device] = None) -> torch.Tensor:
    """Pinhole K scaled to the actual depth map resolution (may differ from transforms json)."""
    intrinsics = intrinsics_from_view(view, device=device)
    depth_height, depth_width = depth_hw(depth)
    view_height = int(view.get("image_height", depth_height))
    view_width = int(view.get("image_width", depth_width))
    if depth_height == view_height and depth_width == view_width:
        return intrinsics
    scale_x = depth_width / max(view_width, 1)
    scale_y = depth_height / max(view_height, 1)
    scaled = intrinsics.clone()
    scaled[0, 0] *= scale_x
    scaled[0, 2] *= scale_x
    scaled[1, 1] *= scale_y
    scaled[1, 2] *= scale_y
    return scaled


def scale_pixels_between_hw(
    pixels: torch.Tensor,
    src_hw: Tuple[int, int],
    dst_hw: Tuple[int, int],
) -> torch.Tensor:
    """Scale xy pixels from src resolution to dst resolution."""
    if pixels.numel() == 0:
        return pixels
    src_h, src_w = src_hw
    dst_h, dst_w = dst_hw
    scale = torch.tensor(
        [dst_w / max(src_w, 1), dst_h / max(src_h, 1)],
        dtype=pixels.dtype,
        device=pixels.device,
    )
    return pixels * scale


def intrinsics_from_view(view: Dict, *, device: Optional[torch.device] = None) -> torch.Tensor:
    if all(key in view for key in ("fx", "fy", "cx", "cy")):
        return torch.tensor(
            [
                [float(view["fx"]), 0.0, float(view["cx"])],
                [0.0, float(view["fy"]), float(view["cy"])],
                [0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
            device=device,
        )

    return build_intrinsics_from_fov(
        view["FoVx"],
        view["FoVy"],
        int(view["image_width"]),
        int(view["image_height"]),
        device=device,
    )


def _to_hw_map(tensor: torch.Tensor) -> torch.Tensor:
    """Squeeze leading batch/channel dims until a 2D HxW map remains."""
    map_tensor = tensor
    while map_tensor.ndim > 2 and map_tensor.shape[0] == 1:
        map_tensor = map_tensor.squeeze(0)
    if map_tensor.ndim != 2:
        raise ValueError(f"expected HxW map, got shape {tuple(tensor.shape)}")
    return map_tensor


def sample_depth_at_points(
    depth: torch.Tensor,
    pixels: torch.Tensor,
    *,
    min_depth: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Nearest-neighbor sample depth/mask at xy pixel coordinates."""
    depth = _to_hw_map(depth)

    pixels = pixels.to(device=depth.device, dtype=torch.float32)
    height, width = depth.shape
    rounded = torch.round(pixels).long()
    xs = rounded[:, 0]
    ys = rounded[:, 1]

    in_bounds = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
    values = torch.zeros(pixels.shape[0], dtype=depth.dtype, device=depth.device)
    if in_bounds.any():
        values[in_bounds] = depth[ys[in_bounds], xs[in_bounds]]

    valid = in_bounds & torch.isfinite(values) & (values > min_depth)
    return values, valid


def sample_bilinear_depth_at_points(
    depth: torch.Tensor,
    pixels: torch.Tensor,
    *,
    min_depth: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bilinear depth sampling for sub-pixel projection coordinates."""
    depth = _to_hw_map(depth)
    pixels = pixels.to(device=depth.device, dtype=torch.float32)
    height, width = depth.shape
    in_bounds = (
        (pixels[:, 0] >= 0)
        & (pixels[:, 0] <= max(width - 1, 0))
        & (pixels[:, 1] >= 0)
        & (pixels[:, 1] <= max(height - 1, 0))
    )
    values = torch.zeros(pixels.shape[0], dtype=depth.dtype, device=depth.device)
    if in_bounds.any():
        x = pixels[in_bounds, 0] / max(width - 1, 1) * 2.0 - 1.0
        y = pixels[in_bounds, 1] / max(height - 1, 1) * 2.0 - 1.0
        grid = torch.stack([x, y], dim=1).view(1, -1, 1, 2)
        sampled = F.grid_sample(
            depth.view(1, 1, height, width),
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).view(-1)
        values[in_bounds] = sampled
    valid = in_bounds & torch.isfinite(values) & (values > min_depth)
    return values, valid


def depth_local_range_at_points(
    depth: torch.Tensor,
    pixels: torch.Tensor,
    *,
    window_radius: int = 1,
    min_depth: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return local depth range around rounded xy pixels."""
    depth = _to_hw_map(depth)
    pixels = pixels.to(device=depth.device, dtype=torch.float32)
    height, width = depth.shape
    rounded = torch.round(pixels).long()
    xs = rounded[:, 0]
    ys = rounded[:, 1]
    in_bounds = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)

    valid_depth = torch.isfinite(depth) & (depth > min_depth)
    depth_for_max = torch.where(valid_depth, depth, torch.full_like(depth, -float("inf")))
    depth_for_min = torch.where(valid_depth, depth, torch.full_like(depth, float("inf")))
    kernel_size = 2 * window_radius + 1
    max_map = F.max_pool2d(depth_for_max[None, None], kernel_size=kernel_size, stride=1, padding=window_radius)[0, 0]
    min_map = -F.max_pool2d((-depth_for_min)[None, None], kernel_size=kernel_size, stride=1, padding=window_radius)[0, 0]
    count_map = F.avg_pool2d(
        valid_depth.float()[None, None],
        kernel_size=kernel_size,
        stride=1,
        padding=window_radius,
        count_include_pad=False,
    )[0, 0]

    ranges = torch.full((pixels.shape[0],), float("inf"), dtype=depth.dtype, device=depth.device)
    valid = torch.zeros(pixels.shape[0], dtype=torch.bool, device=depth.device)
    if in_bounds.any():
        selected_range = max_map[ys[in_bounds], xs[in_bounds]] - min_map[ys[in_bounds], xs[in_bounds]]
        selected_valid = (count_map[ys[in_bounds], xs[in_bounds]] > 0) & torch.isfinite(selected_range)
        ranges[in_bounds] = selected_range
        valid[in_bounds] = selected_valid
    return ranges, valid


def unproject_points(
    pixels: torch.Tensor,
    depths: torch.Tensor,
    intrinsics: torch.Tensor,
    cam_to_world: torch.Tensor,
) -> torch.Tensor:
    """Lift xy pixel coordinates and metric depths into world coordinates."""
    device = depths.device
    pixels = pixels.to(device=device, dtype=torch.float32)
    intrinsics = intrinsics.to(device=device, dtype=torch.float32)
    cam_to_world = cam_to_world.to(device=device, dtype=torch.float32)

    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    z = depths.to(device=device, dtype=torch.float32)
    x = (pixels[:, 0] - cx) / fx * z
    y = (pixels[:, 1] - cy) / fy * z
    points_cam = torch.stack([x, y, z, torch.ones_like(z)], dim=1)
    points_world = (cam_to_world @ points_cam.transpose(0, 1)).transpose(0, 1)
    return points_world[:, :3]


def project_points(
    points_world: torch.Tensor,
    intrinsics: torch.Tensor,
    cam_to_world: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Project world coordinates into xy pixels and return camera-space depth."""
    device = points_world.device
    intrinsics = intrinsics.to(device=device, dtype=torch.float32)
    cam_to_world = cam_to_world.to(device=device, dtype=torch.float32).contiguous()
    world_to_cam = invert_rigid_4x4(cam_to_world)

    ones = torch.ones(points_world.shape[0], 1, dtype=points_world.dtype, device=device)
    points_h = torch.cat([points_world, ones], dim=1)
    points_cam = (world_to_cam @ points_h.transpose(0, 1)).transpose(0, 1)[:, :3]

    z = points_cam[:, 2].clamp_min(1e-8)
    u = intrinsics[0, 0] * (points_cam[:, 0] / z) + intrinsics[0, 2]
    v = intrinsics[1, 1] * (points_cam[:, 1] / z) + intrinsics[1, 2]
    return torch.stack([u, v], dim=1), points_cam[:, 2]


def filter_matches_by_geometry(
    mkpts0: torch.Tensor,
    mkpts1: torch.Tensor,
    depth0: torch.Tensor,
    depth1: torch.Tensor,
    view0: Dict,
    view1: Dict,
    *,
    intrinsics_a: Optional[torch.Tensor] = None,
    intrinsics_b: Optional[torch.Tensor] = None,
    max_3d_dist: float = 0.05,
    max_reproj_error: float = 2.0,
    min_depth: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    """Keep only matches whose two depth-backed 3D anchors agree."""
    device = mkpts0.device
    depth0 = depth0.to(device=device, dtype=torch.float32)
    depth1 = depth1.to(device=device, dtype=torch.float32)
    intrinsics0 = (intrinsics_a if intrinsics_a is not None else intrinsics_from_view(view0, device=device)).to(device)
    intrinsics1 = (intrinsics_b if intrinsics_b is not None else intrinsics_from_view(view1, device=device)).to(device)
    cam_to_world0 = get_cam_to_world(view0).to(device)
    cam_to_world1 = get_cam_to_world(view1).to(device)

    z0, valid0 = sample_depth_at_points(depth0, mkpts0, min_depth=min_depth)
    z1, valid1 = sample_depth_at_points(depth1, mkpts1, min_depth=min_depth)
    points0_world = unproject_points(mkpts0, z0, intrinsics0, cam_to_world0)
    points1_world = unproject_points(mkpts1, z1, intrinsics1, cam_to_world1)

    dist_3d = torch.linalg.norm(points0_world - points1_world, dim=1)
    reproj0_to_1, _ = project_points(points0_world, intrinsics1, cam_to_world1)
    reproj1_to_0, _ = project_points(points1_world, intrinsics0, cam_to_world0)
    reproj_error = 0.5 * (
        torch.linalg.norm(reproj0_to_1 - mkpts1, dim=1)
        + torch.linalg.norm(reproj1_to_0 - mkpts0, dim=1)
    )

    valid_mask = valid0 & valid1 & (dist_3d <= max_3d_dist) & (reproj_error <= max_reproj_error)
    return {
        "mkpts0": mkpts0[valid_mask],
        "mkpts1": mkpts1[valid_mask],
        "valid_mask": valid_mask,
        "dist_3d": dist_3d,
        "reproj_error": reproj_error,
        "points0_world": points0_world,
        "points1_world": points1_world,
    }


def _intrinsics_np_for_image_hw(view: Dict, image_hw: Tuple[int, int]) -> np.ndarray:
    """Pinhole K at image_hw resolution (matches RoMaV2 / ScanNet-1500 eval scaling)."""
    height, width = image_hw
    k = intrinsics_from_view(view).detach().cpu().numpy().copy()
    view_h = int(view.get("image_height", height))
    view_w = int(view.get("image_width", width))
    if height != view_h or width != view_w:
        scale_x = width / max(view_w, 1)
        scale_y = height / max(view_h, 1)
        k[0, 0] *= scale_x
        k[0, 2] *= scale_x
        k[1, 1] *= scale_y
        k[1, 2] *= scale_y
    return k


def essential_ransac_filter_matches(
    mkpts0: torch.Tensor,
    mkpts1: torch.Tensor,
    view0: Dict,
    view1: Dict,
    image_hw0: Tuple[int, int],
    image_hw1: Tuple[int, int],
    *,
    confidence: Optional[torch.Tensor] = None,
    norm_threshold_px: float = 0.5,
    min_matches: int = 5,
    ransac_confidence: float = 0.99999,
) -> Dict[str, torch.Tensor]:
    """USAC essential-matrix RANSAC (RoMaV2 ScanNet-1500 style), returns inlier mkpts."""
    import cv2

    device = mkpts0.device
    if mkpts0.shape[0] < min_matches or mkpts1.shape[0] < min_matches:
        return {
            "mkpts0": mkpts0[:0],
            "mkpts1": mkpts1[:0],
            "confidence": (confidence[:0] if confidence is not None else torch.zeros(0, device=device)),
            "inlier_mask": torch.zeros(mkpts0.shape[0], dtype=torch.bool, device=device),
        }

    k0 = _intrinsics_np_for_image_hw(view0, image_hw0)
    k1 = _intrinsics_np_for_image_hw(view1, image_hw1)
    pts0 = mkpts0.detach().cpu().numpy().astype(np.float64)
    pts1 = mkpts1.detach().cpu().numpy().astype(np.float64)
    # Align with romav2/benchmarks/scannet1500.py (pixel center convention).
    pts0 = pts0 - 0.5
    pts1 = pts1 - 0.5

    norm_threshold = float(norm_threshold_px) / (
        float(np.mean(np.abs(k0[:2, :2])) + np.mean(np.abs(k1[:2, :2]))) + 1e-12
    )

    k0_inv = np.linalg.inv(k0[:2, :2])
    k1_inv = np.linalg.inv(k1[:2, :2])
    pts0_n = (k0_inv @ (pts0 - k0[None, :2, 2]).T).T
    pts1_n = (k1_inv @ (pts1 - k1[None, :2, 2]).T).T

    method = getattr(cv2, "USAC_MAGSAC", cv2.FM_RANSAC)
    essential, mask = cv2.findEssentialMat(
        pts0_n,
        pts1_n,
        np.eye(3),
        method=method,
        prob=ransac_confidence,
        threshold=norm_threshold,
    )
    if essential is None or mask is None:
        return {
            "mkpts0": mkpts0[:0],
            "mkpts1": mkpts1[:0],
            "confidence": (confidence[:0] if confidence is not None else torch.zeros(0, device=device)),
            "inlier_mask": torch.zeros(mkpts0.shape[0], dtype=torch.bool, device=device),
        }

    best_inliers = 0
    best_mask = None
    for essential_i in np.split(essential, max(len(essential) // 3, 1)):
        if essential_i.size == 0:
            continue
        _, _, _, pose_mask = cv2.recoverPose(
            essential_i,
            pts0_n,
            pts1_n,
            np.eye(3),
            1e9,
            mask=mask,
        )
        inlier_mask = pose_mask.ravel() > 0
        count = int(inlier_mask.sum())
        if count > best_inliers:
            best_inliers = count
            best_mask = inlier_mask

    if best_mask is None or best_inliers < min_matches:
        return {
            "mkpts0": mkpts0[:0],
            "mkpts1": mkpts1[:0],
            "confidence": (confidence[:0] if confidence is not None else torch.zeros(0, device=device)),
            "inlier_mask": torch.zeros(mkpts0.shape[0], dtype=torch.bool, device=device),
        }

    keep = torch.from_numpy(best_mask).to(device=device, dtype=torch.bool)
    if confidence is None:
        confidence = torch.ones(mkpts0.shape[0], dtype=torch.float32, device=device)
    else:
        confidence = confidence.to(device=device, dtype=torch.float32)
    return {
        "mkpts0": mkpts0[keep],
        "mkpts1": mkpts1[keep],
        "confidence": confidence[keep],
        "inlier_mask": keep,
    }
