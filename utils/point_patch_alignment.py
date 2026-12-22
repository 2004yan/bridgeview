"""Point–patch DINO feature alignment (token 3×3 → bicubic pixel grid → sub-pixel grid_sample)."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from utils.mask_feature_ops import (
    blend_feature_map_with_instance,
    upsample_feature_map_mask_aware,
)

DEFAULT_PATCH_SIZE = 14
DEFAULT_LOCAL_UPSIZE = 42  # 3 tokens × 14 px
DEFAULT_WINDOW_SIZE = 4


def pixels_to_patch_aligned(
    pixels: torch.Tensor,
    image_hw: Tuple[int, int],
    feature_map: torch.Tensor,
    patch_size: int = DEFAULT_PATCH_SIZE,
) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    """Map image-space xy to continuous coordinates on the ViT patch-aligned input grid."""
    if feature_map.ndim == 3:
        feature_map = feature_map.unsqueeze(0)
    image_h, image_w = image_hw
    feat_h, feat_w = feature_map.shape[-2:]
    input_h = feat_h * patch_size
    input_w = feat_w * patch_size
    pixels = pixels.to(device=feature_map.device, dtype=torch.float32)
    ax = pixels[:, 0] * max(float(input_w - 1), 1.0) / max(float(image_w - 1), 1.0)
    ay = pixels[:, 1] * max(float(input_h - 1), 1.0) / max(float(image_h - 1), 1.0)
    return ax, ay, input_h, input_w


def build_instance_pixel_feature_map(
    feature_map: torch.Tensor,
    instance_mask: torch.Tensor,
    *,
    patch_size: int = DEFAULT_PATCH_SIZE,
    feat_blending_coef: float = 0.5,
) -> torch.Tensor:
    """Build SnD-style pixel feature map: mask-aware upsample + optional instance blending."""
    feat_pixel = upsample_feature_map_mask_aware(
        feature_map,
        instance_mask,
        patch_size=patch_size,
    )
    return blend_feature_map_with_instance(
        feat_pixel,
        instance_mask,
        alpha=feat_blending_coef,
        patch_size=patch_size,
    )


def upsample_feature_map_to_pixels(
    feature_map: torch.Tensor,
    *,
    patch_size: int = DEFAULT_PATCH_SIZE,
) -> torch.Tensor:
    """Bicubic upsample [1, C, H', W'] → [1, C, H'×P, W'×P] (runs on feature_map.device)."""
    if feature_map.ndim == 3:
        feature_map = feature_map.unsqueeze(0)
    feat_h, feat_w = feature_map.shape[-2:]
    pixel_h = feat_h * patch_size
    pixel_w = feat_w * patch_size
    return F.interpolate(
        feature_map,
        size=(pixel_h, pixel_w),
        mode="bicubic",
        align_corners=True,
    )


def build_local_grid(
    rel_x: torch.Tensor,
    rel_y: torch.Tensor,
    *,
    window_size: int = DEFAULT_WINDOW_SIZE,
    feat_size: int = DEFAULT_LOCAL_UPSIZE,
) -> torch.Tensor:
    """Normalized sampling grid for F.grid_sample on a feat_size×feat_size local map."""
    if rel_x.numel() == 0:
        return rel_x.new_zeros((0, 0, 1, 2))
    ws = int(window_size)
    denom = max(float(feat_size - 1), 1.0)
    half = (ws - 1) * 0.5
    offsets = torch.linspace(-half, half, ws, device=rel_x.device, dtype=rel_x.dtype)
    oy, ox = torch.meshgrid(offsets, offsets, indexing="ij")
    gx = rel_x[:, None, None] + ox[None, :, :]
    gy = rel_y[:, None, None] + oy[None, :, :]
    nx = gx.reshape(rel_x.shape[0], -1) / denom * 2.0 - 1.0
    ny = gy.reshape(rel_y.shape[0], -1) / denom * 2.0 - 1.0
    return torch.stack([nx, ny], dim=-1).unsqueeze(2)


def build_global_subpixel_grid(
    ax: torch.Tensor,
    ay: torch.Tensor,
    *,
    pixel_h: int,
    pixel_w: int,
    window_size: int = DEFAULT_WINDOW_SIZE,
) -> torch.Tensor:
    """Patch-aligned pixel coords + N×N offsets → grid [1, N*K, 1, 2] for full pixel map."""
    if ax.numel() == 0:
        return ax.new_zeros((1, 0, 1, 2))
    ws = int(window_size)
    half = (ws - 1) * 0.5
    offsets = torch.linspace(-half, half, ws, device=ax.device, dtype=ax.dtype)
    oy, ox = torch.meshgrid(offsets, offsets, indexing="ij")
    gx = ax[:, None, None] + ox[None, :, :]
    gy = ay[:, None, None] + oy[None, :, :]
    denom_x = max(float(pixel_w - 1), 1.0)
    denom_y = max(float(pixel_h - 1), 1.0)
    nx = gx.reshape(ax.shape[0], -1) / denom_x * 2.0 - 1.0
    ny = gy.reshape(ay.shape[0], -1) / denom_y * 2.0 - 1.0
    # grid_sample expects [B, H_out, W_out, 2] with 4D input [B, C, H, W] → [1, N*K, 1, 2]
    coords = torch.stack([nx, ny], dim=-1)
    return coords.reshape(1, -1, 1, 2)


def pixel_token_indices(
    ax: torch.Tensor,
    ay: torch.Tensor,
    *,
    patch_size: int,
    feat_w: int,
    feat_h: int,
    token_radius: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Center token indices and relative pixel offsets in the local (2r+1)^2 token window."""
    token_x = torch.div(ax, patch_size, rounding_mode="floor").long().clamp(0, feat_w - 1)
    token_y = torch.div(ay, patch_size, rounding_mode="floor").long().clamp(0, feat_h - 1)
    rel_x = ax - (token_x - token_radius).float() * patch_size
    rel_y = ay - (token_y - token_radius).float() * patch_size
    return token_x, token_y, rel_x, rel_y


def image_pixels_to_token_ids(
    pixels: torch.Tensor,
    image_hw: Tuple[int, int],
    feature_hw: Tuple[int, int],
    *,
    patch_size: int = DEFAULT_PATCH_SIZE,
) -> torch.Tensor:
    """Map image-space points to the flattened token IDs used by feature readout."""
    feature_h, feature_w = (int(feature_hw[0]), int(feature_hw[1]))
    if feature_h <= 0 or feature_w <= 0:
        raise ValueError("feature height and width must be positive")
    if int(patch_size) <= 0:
        raise ValueError("patch_size must be positive")
    image_h, image_w = (int(image_hw[0]), int(image_hw[1]))
    points = pixels.to(dtype=torch.float32)
    input_h = feature_h * int(patch_size)
    input_w = feature_w * int(patch_size)
    aligned_x = (
        points[:, 0]
        * max(float(input_w - 1), 1.0)
        / max(float(image_w - 1), 1.0)
    )
    aligned_y = (
        points[:, 1]
        * max(float(input_h - 1), 1.0)
        / max(float(image_h - 1), 1.0)
    )
    token_x, token_y, _, _ = pixel_token_indices(
        aligned_x,
        aligned_y,
        patch_size=int(patch_size),
        feat_w=feature_w,
        feat_h=feature_h,
    )
    return token_y * feature_w + token_x


def highest_confidence_unique_pair_indices(
    token_ids0: torch.Tensor,
    token_ids1: torch.Tensor,
    *,
    num_tokens1: int,
    confidence: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Keep one stable, highest-confidence row for every two-view token pair."""
    count = min(int(token_ids0.numel()), int(token_ids1.numel()))
    device = token_ids0.device
    if count <= 1:
        return torch.arange(count, dtype=torch.long, device=device)
    if int(num_tokens1) <= 0:
        raise ValueError("num_tokens1 must be positive")

    pair_ids = (
        token_ids0[:count].to(device=device, dtype=torch.long) * int(num_tokens1)
        + token_ids1[:count].to(device=device, dtype=torch.long)
    )
    if torch.is_tensor(confidence) and confidence.numel() >= count:
        scores = confidence[:count].to(device=device, dtype=torch.float32)
        scores = torch.nan_to_num(scores, nan=-torch.inf)
    else:
        scores = -torch.arange(count, device=device, dtype=torch.float32)

    _, inverse = torch.unique(pair_ids, sorted=True, return_inverse=True)
    num_unique = int(inverse.max().item()) + 1
    best_scores = torch.full(
        (num_unique,),
        -torch.inf,
        dtype=scores.dtype,
        device=device,
    )
    best_scores.scatter_reduce_(0, inverse, scores, reduce="amax", include_self=True)
    positions = torch.arange(count, device=device, dtype=torch.long)
    candidates = torch.where(
        scores == best_scores.index_select(0, inverse),
        positions,
        torch.full_like(positions, count),
    )
    selected = torch.full(
        (num_unique,),
        count,
        dtype=torch.long,
        device=device,
    )
    selected.scatter_reduce_(0, inverse, candidates, reduce="amin", include_self=True)
    return selected.sort().values


def highest_confidence_unique_endpoint_indices(
    token_ids0: torch.Tensor,
    token_ids1: torch.Tensor,
    *,
    confidence: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Greedily keep high-confidence rows with unique endpoints in both views."""
    count = min(int(token_ids0.numel()), int(token_ids1.numel()))
    device = token_ids0.device
    if count <= 1:
        return torch.arange(count, dtype=torch.long, device=device)

    if torch.is_tensor(confidence) and int(confidence.numel()) >= count:
        scores = confidence.detach().float().reshape(-1)[:count].cpu()
        scores = torch.nan_to_num(scores, nan=-torch.inf)
    else:
        scores = -torch.arange(count, dtype=torch.float32)
    order = torch.argsort(scores, descending=True, stable=True).tolist()
    endpoints0 = token_ids0[:count].detach().long().cpu().tolist()
    endpoints1 = token_ids1[:count].detach().long().cpu().tolist()

    used0 = set()
    used1 = set()
    selected = []
    for index in order:
        endpoint0 = int(endpoints0[index])
        endpoint1 = int(endpoints1[index])
        if endpoint0 in used0 or endpoint1 in used1:
            continue
        used0.add(endpoint0)
        used1.add(endpoint1)
        selected.append(index)
    selected.sort()
    return torch.tensor(selected, dtype=torch.long, device=device)


def sample_point_patch_features(
    feature_map: torch.Tensor,
    pixels: torch.Tensor,
    image_hw: Tuple[int, int],
    *,
    patch_size: int = DEFAULT_PATCH_SIZE,
    token_radius: int = 1,
    local_upsample_size: int = DEFAULT_LOCAL_UPSIZE,
    window_size: int = DEFAULT_WINDOW_SIZE,
    pool: str = "mean",
    feat_pixel: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fine readout on GPU: one full-map bicubic upsample + one batched grid_sample → [N, C]."""
    if pixels.numel() == 0:
        if feature_map.ndim == 3:
            return feature_map.new_zeros((0, feature_map.shape[0]))
        return feature_map.new_zeros((0, feature_map.shape[1]))

    if feature_map.ndim == 3:
        feature_map = feature_map.unsqueeze(0)
    if feature_map.shape[0] != 1:
        raise ValueError("sample_point_patch_features expects a single feature map [1, C, H, W]")

    expected_local = (2 * token_radius + 1) * patch_size
    if local_upsample_size != expected_local:
        raise ValueError(
            f"local_upsample_size={local_upsample_size} must equal "
            f"(2*token_radius+1)*patch_size={expected_local}"
        )

    ax, ay, _input_h, _input_w = pixels_to_patch_aligned(
        pixels, image_hw, feature_map, patch_size=patch_size
    )
    feat_h, feat_w = feature_map.shape[-2:]
    pixel_h = feat_h * patch_size
    pixel_w = feat_w * patch_size

    if feat_pixel is None:
        feat_pixel = upsample_feature_map_to_pixels(feature_map, patch_size=patch_size)
    elif feat_pixel.shape[-2:] != (pixel_h, pixel_w):
        raise ValueError(
            f"feat_pixel spatial size {feat_pixel.shape[-2:]} != expected {(pixel_h, pixel_w)}"
        )

    # ax, ay are patch-aligned pixel coords; N×N offsets match the old local 42×42 grid.
    grid = build_global_subpixel_grid(
        ax,
        ay,
        pixel_h=pixel_h,
        pixel_w=pixel_w,
        window_size=window_size,
    )
    sampled = F.grid_sample(
        feat_pixel,
        grid,
        mode="bilinear",
        align_corners=True,
        padding_mode="border",
    )
    # [1, C, N*K, 1]
    channels = sampled.shape[1]
    num_points = ax.shape[0]
    num_samples = int(window_size * window_size)
    sampled = sampled.squeeze(0).squeeze(-1).reshape(channels, num_points, num_samples)
    if pool == "mean":
        return sampled.mean(dim=-1).transpose(0, 1)
    if pool == "max":
        return sampled.amax(dim=-1).transpose(0, 1)
    raise ValueError(f"Unsupported pool={pool!r}")


def _sparse_query_coordinates(
    ax: torch.Tensor,
    ay: torch.Tensor,
    *,
    window_size: int,
    pixel_h: int,
    pixel_w: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    ws = int(window_size)
    half = (ws - 1) * 0.5
    offsets = torch.linspace(-half, half, ws, device=ax.device, dtype=ax.dtype)
    oy, ox = torch.meshgrid(offsets, offsets, indexing="ij")
    qx = (ax[:, None, None] + ox[None]).reshape(-1).clamp(0, pixel_w - 1)
    qy = (ay[:, None, None] + oy[None]).reshape(-1).clamp(0, pixel_h - 1)
    return qx, qy


def _bicubic_values_at_highres_indices(
    feature_map: torch.Tensor,
    x_hr: torch.Tensor,
    y_hr: torch.Tensor,
    *,
    pixel_h: int,
    pixel_w: int,
) -> torch.Tensor:
    feat_h, feat_w = feature_map.shape[-2:]
    x_lr = x_hr.to(torch.float32) * (feat_w - 1) / max(pixel_w - 1, 1)
    y_lr = y_hr.to(torch.float32) * (feat_h - 1) / max(pixel_h - 1, 1)
    grid = torch.stack(
        (
            x_lr / max(feat_w - 1, 1) * 2.0 - 1.0,
            y_lr / max(feat_h - 1, 1) * 2.0 - 1.0,
        ),
        dim=-1,
    ).reshape(1, -1, 1, 2)
    return (
        F.grid_sample(
            feature_map,
            grid,
            mode="bicubic",
            align_corners=True,
            padding_mode="border",
        )
        .squeeze(0)
        .squeeze(-1)
        .transpose(0, 1)
    )


def _bilinear_compose_sparse_values(
    qx: torch.Tensor,
    qy: torch.Tensor,
    *,
    pixel_h: int,
    pixel_w: int,
    value_fn,
) -> torch.Tensor:
    x0 = torch.floor(qx).long()
    y0 = torch.floor(qy).long()
    x1 = (x0 + 1).clamp(max=pixel_w - 1)
    y1 = (y0 + 1).clamp(max=pixel_h - 1)
    wx = (qx - x0.to(qx.dtype)).unsqueeze(1)
    wy = (qy - y0.to(qy.dtype)).unsqueeze(1)
    v00 = value_fn(x0, y0)
    v01 = value_fn(x1, y0)
    v10 = value_fn(x0, y1)
    v11 = value_fn(x1, y1)
    return (
        v00 * (1.0 - wx) * (1.0 - wy)
        + v01 * wx * (1.0 - wy)
        + v10 * (1.0 - wx) * wy
        + v11 * wx * wy
    )


def sample_point_patch_features_sparse(
    feature_map: torch.Tensor,
    pixels: torch.Tensor,
    image_hw: Tuple[int, int],
    *,
    patch_size: int = DEFAULT_PATCH_SIZE,
    token_radius: int = 1,
    local_upsample_size: int = DEFAULT_LOCAL_UPSIZE,
    window_size: int = DEFAULT_WINDOW_SIZE,
    pool: str = "mean",
) -> torch.Tensor:
    """Sparse equivalent of bicubic full-map upsample followed by bilinear readout."""
    if pixels.numel() == 0:
        channels = feature_map.shape[-3]
        return feature_map.new_zeros((0, channels))
    if feature_map.ndim == 3:
        feature_map = feature_map.unsqueeze(0)
    expected_local = (2 * token_radius + 1) * patch_size
    if int(local_upsample_size) != expected_local:
        raise ValueError(
            f"local_upsample_size={local_upsample_size} must equal {expected_local}"
        )
    ax, ay, pixel_h, pixel_w = pixels_to_patch_aligned(
        pixels, image_hw, feature_map, patch_size=patch_size
    )
    qx, qy = _sparse_query_coordinates(
        ax,
        ay,
        window_size=window_size,
        pixel_h=pixel_h,
        pixel_w=pixel_w,
    )
    values = _bilinear_compose_sparse_values(
        qx,
        qy,
        pixel_h=pixel_h,
        pixel_w=pixel_w,
        value_fn=lambda x, y: _bicubic_values_at_highres_indices(
            feature_map, x, y, pixel_h=pixel_h, pixel_w=pixel_w
        ),
    )
    values = values.reshape(pixels.shape[0], window_size * window_size, -1)
    if pool == "mean":
        return values.mean(dim=1)
    if pool == "max":
        return values.amax(dim=1)
    raise ValueError(f"Unsupported pool={pool!r}")


def _pad_sparse_queries(
    feature_maps: torch.Tensor,
    pixels_list,
    image_hws,
    *,
    patch_size: int,
    window_size: int,
):
    qx_list = []
    qy_list = []
    counts = []
    for index, pixels in enumerate(pixels_list):
        ax, ay, pixel_h, pixel_w = pixels_to_patch_aligned(
            pixels,
            image_hws[index],
            feature_maps[index : index + 1],
            patch_size=patch_size,
        )
        qx, qy = _sparse_query_coordinates(
            ax,
            ay,
            window_size=window_size,
            pixel_h=pixel_h,
            pixel_w=pixel_w,
        )
        qx_list.append(qx)
        qy_list.append(qy)
        counts.append(int(qx.numel()))
    max_count = max(counts, default=0)
    qx_pad = feature_maps.new_zeros(
        (len(pixels_list), max_count), dtype=torch.float32
    )
    qy_pad = feature_maps.new_zeros(
        (len(pixels_list), max_count), dtype=torch.float32
    )
    for index, count in enumerate(counts):
        if count:
            qx_pad[index, :count] = qx_list[index]
            qy_pad[index, :count] = qy_list[index]
    return qx_pad, qy_pad, counts


def _point_count_buckets(pixels_list, max_ratio: int = 4):
    zero_indices = [
        index for index, points in enumerate(pixels_list) if points.shape[0] == 0
    ]
    ordered = sorted(
        (
            (int(points.shape[0]), index)
            for index, points in enumerate(pixels_list)
            if points.shape[0] > 0
        )
    )
    buckets = [zero_indices] if zero_indices else []
    current = []
    base_count = 0
    for count, index in ordered:
        if current and count > base_count * int(max_ratio):
            buckets.append(current)
            current = []
        if not current:
            base_count = count
        current.append(index)
    if current:
        buckets.append(current)
    return buckets


def sample_point_patch_features_sparse_batch(
    feature_maps: torch.Tensor,
    pixels_list,
    image_hws,
    *,
    patch_size: int = DEFAULT_PATCH_SIZE,
    token_radius: int = 1,
    local_upsample_size: int = DEFAULT_LOCAL_UPSIZE,
    window_size: int = DEFAULT_WINDOW_SIZE,
    pool: str = "mean",
    _allow_bucketing: bool = True,
):
    """Batch sparse readout using four grid_sample launches for all images."""
    expected_local = (2 * token_radius + 1) * patch_size
    if int(local_upsample_size) != expected_local:
        raise ValueError(
            f"local_upsample_size={local_upsample_size} must equal {expected_local}"
        )
    if feature_maps.ndim != 4 or feature_maps.shape[0] != len(pixels_list):
        raise ValueError("feature_maps batch must match pixels_list")
    buckets = _point_count_buckets(pixels_list)
    if _allow_bucketing and len(buckets) > 1:
        outputs = [None] * len(pixels_list)
        for bucket in buckets:
            bucket_index = torch.tensor(
                bucket, dtype=torch.long, device=feature_maps.device
            )
            bucket_outputs = sample_point_patch_features_sparse_batch(
                feature_maps.index_select(0, bucket_index),
                [pixels_list[index] for index in bucket],
                [image_hws[index] for index in bucket],
                patch_size=patch_size,
                token_radius=token_radius,
                local_upsample_size=local_upsample_size,
                window_size=window_size,
                pool=pool,
                _allow_bucketing=False,
            )
            for index, output in zip(bucket, bucket_outputs):
                outputs[index] = output
        return outputs
    qx, qy, counts = _pad_sparse_queries(
        feature_maps,
        pixels_list,
        image_hws,
        patch_size=patch_size,
        window_size=window_size,
    )
    if qx.shape[1] == 0:
        return [
            feature_maps.new_zeros((0, feature_maps.shape[1]))
            for _ in pixels_list
        ]
    feat_h, feat_w = feature_maps.shape[-2:]
    pixel_h = feat_h * int(patch_size)
    pixel_w = feat_w * int(patch_size)
    x0 = torch.floor(qx).long()
    y0 = torch.floor(qy).long()
    x1 = (x0 + 1).clamp(max=pixel_w - 1)
    y1 = (y0 + 1).clamp(max=pixel_h - 1)
    wx = (qx - x0).unsqueeze(2)
    wy = (qy - y0).unsqueeze(2)

    def sample_corner(x_hr, y_hr):
        x_lr = x_hr.float() * (feat_w - 1) / max(pixel_w - 1, 1)
        y_lr = y_hr.float() * (feat_h - 1) / max(pixel_h - 1, 1)
        grid = torch.stack(
            (
                x_lr / max(feat_w - 1, 1) * 2.0 - 1.0,
                y_lr / max(feat_h - 1, 1) * 2.0 - 1.0,
            ),
            dim=-1,
        ).unsqueeze(2)
        return F.grid_sample(
            feature_maps,
            grid,
            mode="bicubic",
            align_corners=True,
            padding_mode="border",
        ).squeeze(3).transpose(1, 2)

    values = (
        sample_corner(x0, y0) * (1 - wx) * (1 - wy)
        + sample_corner(x1, y0) * wx * (1 - wy)
        + sample_corner(x0, y1) * (1 - wx) * wy
        + sample_corner(x1, y1) * wx * wy
    )
    outputs = []
    samples_per_point = int(window_size) * int(window_size)
    for index, count in enumerate(counts):
        point_count = int(pixels_list[index].shape[0])
        current = values[index, :count].reshape(
            point_count, samples_per_point, -1
        )
        if pool == "mean":
            outputs.append(current.mean(dim=1))
        elif pool == "max":
            outputs.append(current.amax(dim=1))
        else:
            raise ValueError(f"Unsupported pool={pool!r}")
    return outputs


def _prepare_instance_pixel_grid(
    instance_mask: torch.Tensor,
    *,
    pixel_h: int,
    pixel_w: int,
    device: torch.device,
) -> torch.Tensor:
    """Resize an instance mask to the patch-aligned pixel grid used for readout."""
    if instance_mask.ndim == 4:
        instance_mask = instance_mask.squeeze(0)
    if instance_mask.ndim == 3 and instance_mask.shape[0] == 1:
        instance_mask = instance_mask.squeeze(0)
    if instance_mask.ndim != 2:
        raise ValueError("instance_mask must be [H,W], [1,H,W], or [1,1,H,W]")
    mask = instance_mask.to(device=device, dtype=torch.float32)[None, None]
    if mask.shape[-2:] != (pixel_h, pixel_w):
        mask = F.interpolate(mask, size=(pixel_h, pixel_w), mode="nearest")
    return mask


def _sample_instance_ids_from_grid(instance_grid: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    sampled = F.grid_sample(
        instance_grid,
        grid,
        mode="nearest",
        align_corners=True,
        padding_mode="border",
    )
    return sampled.squeeze(0).squeeze(0).squeeze(-1).long()


def _blend_sparse_instance_prototypes(
    descriptors: torch.Tensor,
    feature_map: torch.Tensor,
    query_instance_ids: torch.Tensor,
    token_instance_ids: torch.Tensor,
    *,
    alpha: float,
    invalid_instance_id: int = 0,
) -> torch.Tensor:
    """Blend sparse query descriptors with differentiable low-res instance means."""
    alpha = float(alpha)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("feat_blending_coef must be in [0, 1]")
    if alpha >= 1.0 or descriptors.numel() == 0:
        return descriptors
    if feature_map.ndim == 3:
        feature_map = feature_map.unsqueeze(0)
    tokens = feature_map[0].permute(1, 2, 0).reshape(-1, feature_map.shape[1])
    token_ids = token_instance_ids.reshape(-1).to(device=tokens.device, dtype=torch.long)
    valid = token_ids != int(invalid_instance_id)
    if not valid.any():
        return descriptors

    valid_tokens = tokens[valid]
    unique_ids, inverse = torch.unique(token_ids[valid], sorted=True, return_inverse=True)
    sums = valid_tokens.new_zeros(
        (unique_ids.numel(), valid_tokens.shape[1])
    ).index_add(0, inverse, valid_tokens)
    counts = torch.bincount(inverse, minlength=unique_ids.numel()).to(
        device=sums.device, dtype=sums.dtype
    )
    prototypes = sums / counts[:, None].clamp_min(1.0)

    query_ids = query_instance_ids.to(device=unique_ids.device, dtype=torch.long)
    positions = torch.searchsorted(unique_ids, query_ids)
    in_range = positions < unique_ids.numel()
    safe_positions = positions.clamp(max=max(int(unique_ids.numel()) - 1, 0))
    has_prototype = (
        in_range
        & (query_ids != int(invalid_instance_id))
        & (unique_ids[safe_positions] == query_ids)
    )
    selected = prototypes.index_select(0, safe_positions).to(descriptors)
    blended = alpha * descriptors + (1.0 - alpha) * selected
    return torch.where(has_prototype[:, None], blended, descriptors)


def sample_instance_point_patch_features_sparse(
    feature_map: torch.Tensor,
    pixels: torch.Tensor,
    image_hw: Tuple[int, int],
    *,
    instance_mask: torch.Tensor,
    patch_size: int = DEFAULT_PATCH_SIZE,
    token_radius: int = 1,
    local_upsample_size: int = DEFAULT_LOCAL_UPSIZE,
    window_size: int = 1,
    pool: str = "mean",
    feat_blending_coef: float = 1.0,
) -> torch.Tensor:
    """Sparse mask-aware readout with optional low-res instance blending."""
    if not 0.0 <= float(feat_blending_coef) <= 1.0:
        raise ValueError("feat_blending_coef must be in [0, 1]")
    if pool != "mean":
        raise ValueError("Sparse instance readout supports mean pooling only")
    if pixels.numel() == 0:
        return feature_map.new_zeros((0, feature_map.shape[-3]))
    if feature_map.ndim == 3:
        feature_map = feature_map.unsqueeze(0)
    expected_local = (2 * token_radius + 1) * patch_size
    if int(local_upsample_size) != expected_local:
        raise ValueError(
            f"local_upsample_size={local_upsample_size} must equal {expected_local}"
        )

    ax, ay, pixel_h, pixel_w = pixels_to_patch_aligned(
        pixels, image_hw, feature_map, patch_size=patch_size
    )
    qx, qy = _sparse_query_coordinates(
        ax,
        ay,
        window_size=window_size,
        pixel_h=pixel_h,
        pixel_w=pixel_w,
    )
    mask_hr = _prepare_instance_pixel_grid(
        instance_mask,
        pixel_h=pixel_h,
        pixel_w=pixel_w,
        device=feature_map.device,
    )[0, 0].long()
    feat_h, feat_w = feature_map.shape[-2:]
    lr_ys = (
        torch.linspace(0, pixel_h - 1, feat_h, device=feature_map.device)
        .round()
        .long()
        .clamp(0, pixel_h - 1)
    )
    lr_xs = (
        torch.linspace(0, pixel_w - 1, feat_w, device=feature_map.device)
        .round()
        .long()
        .clamp(0, pixel_w - 1)
    )
    mask_lr = mask_hr[lr_ys][:, lr_xs]
    feats = feature_map[0]

    def mask_aware_value(x_hr: torch.Tensor, y_hr: torch.Tensor) -> torch.Tensor:
        x_lr = x_hr.to(torch.float32) * (feat_w - 1) / max(pixel_w - 1, 1)
        y_lr = y_hr.to(torch.float32) * (feat_h - 1) / max(pixel_h - 1, 1)
        x0 = torch.floor(x_lr).long()
        y0 = torch.floor(y_lr).long()
        x1 = (x0 + 1).clamp(max=feat_w - 1)
        y1 = (y0 + 1).clamp(max=feat_h - 1)
        wx = x_lr - x0.to(x_lr.dtype)
        wy = y_lr - y0.to(y_lr.dtype)
        center_id = mask_hr[y_hr, x_hr]
        weights = torch.stack(
            (
                (1 - wx) * (1 - wy) * (mask_lr[y0, x0] == center_id),
                wx * (1 - wy) * (mask_lr[y0, x1] == center_id),
                (1 - wx) * wy * (mask_lr[y1, x0] == center_id),
                wx * wy * (mask_lr[y1, x1] == center_id),
            ),
            dim=1,
        ).to(feature_map.dtype)
        weight_sum = weights.sum(dim=1, keepdim=True)
        weight_sum = torch.where(
            weight_sum == 0, torch.ones_like(weight_sum), weight_sum
        )
        weights = weights / weight_sum
        values = torch.stack(
            (
                feats[:, y0, x0].transpose(0, 1),
                feats[:, y0, x1].transpose(0, 1),
                feats[:, y1, x0].transpose(0, 1),
                feats[:, y1, x1].transpose(0, 1),
            ),
            dim=1,
        )
        return (values * weights.unsqueeze(2)).sum(dim=1)

    values = _bilinear_compose_sparse_values(
        qx,
        qy,
        pixel_h=pixel_h,
        pixel_w=pixel_w,
        value_fn=mask_aware_value,
    )
    descriptors = values.reshape(
        pixels.shape[0], window_size * window_size, -1
    ).mean(dim=1)
    query_x = ax.round().long().clamp(0, pixel_w - 1)
    query_y = ay.round().long().clamp(0, pixel_h - 1)
    query_ids = mask_hr[query_y, query_x]
    return _blend_sparse_instance_prototypes(
        descriptors,
        feature_map,
        query_ids,
        mask_lr,
        alpha=float(feat_blending_coef),
    )


def sample_instance_point_patch_features_sparse_batch(
    feature_maps: torch.Tensor,
    pixels_list,
    image_hws,
    instance_masks,
    *,
    patch_size: int = DEFAULT_PATCH_SIZE,
    token_radius: int = 1,
    local_upsample_size: int = DEFAULT_LOCAL_UPSIZE,
    window_size: int = 1,
    pool: str = "mean",
    feat_blending_coef: float = 1.0,
    return_valid_mask: bool = False,
    return_cross_instance_mass: bool = False,
    _allow_bucketing: bool = True,
):
    """Batch mask-aware sparse readout without constructing dense feature maps."""
    if not 0.0 <= float(feat_blending_coef) <= 1.0:
        raise ValueError("feat_blending_coef must be in [0, 1]")
    if pool != "mean":
        raise ValueError("Sparse instance readout supports mean pooling only")
    expected_local = (2 * token_radius + 1) * patch_size
    if int(local_upsample_size) != expected_local:
        raise ValueError(
            f"local_upsample_size={local_upsample_size} must equal {expected_local}"
        )
    if feature_maps.ndim != 4 or feature_maps.shape[0] != len(pixels_list):
        raise ValueError("feature_maps batch must match pixels_list")
    buckets = _point_count_buckets(pixels_list)
    if _allow_bucketing and len(buckets) > 1:
        outputs = [None] * len(pixels_list)
        valid_masks = [None] * len(pixels_list) if return_valid_mask else None
        cross_masses = (
            [None] * len(pixels_list) if return_cross_instance_mass else None
        )
        for bucket in buckets:
            bucket_index = torch.tensor(
                bucket, dtype=torch.long, device=feature_maps.device
            )
            bucket_result = sample_instance_point_patch_features_sparse_batch(
                feature_maps.index_select(0, bucket_index),
                [pixels_list[index] for index in bucket],
                [image_hws[index] for index in bucket],
                [instance_masks[index] for index in bucket],
                patch_size=patch_size,
                token_radius=token_radius,
                local_upsample_size=local_upsample_size,
                window_size=window_size,
                pool=pool,
                feat_blending_coef=feat_blending_coef,
                return_valid_mask=return_valid_mask,
                return_cross_instance_mass=return_cross_instance_mass,
                _allow_bucketing=False,
            )
            if return_valid_mask and return_cross_instance_mass:
                bucket_outputs, bucket_valid_masks, bucket_cross_masses = bucket_result
            elif return_valid_mask:
                bucket_outputs, bucket_valid_masks = bucket_result
            elif return_cross_instance_mass:
                bucket_outputs, bucket_cross_masses = bucket_result
            else:
                bucket_outputs = bucket_result
            for index, output in zip(bucket, bucket_outputs):
                outputs[index] = output
            if return_valid_mask:
                for index, valid_mask in zip(bucket, bucket_valid_masks):
                    valid_masks[index] = valid_mask
            if return_cross_instance_mass:
                for index, cross_mass in zip(bucket, bucket_cross_masses):
                    cross_masses[index] = cross_mass
        if return_valid_mask and return_cross_instance_mass:
            return outputs, valid_masks, cross_masses
        if return_valid_mask:
            return outputs, valid_masks
        if return_cross_instance_mass:
            return outputs, cross_masses
        return outputs
    qx, qy, counts = _pad_sparse_queries(
        feature_maps,
        pixels_list,
        image_hws,
        patch_size=patch_size,
        window_size=window_size,
    )
    if qx.shape[1] == 0:
        outputs = [
            feature_maps.new_zeros((0, feature_maps.shape[1]))
            for _ in pixels_list
        ]
        if return_valid_mask:
            valid_masks = [
                torch.zeros(0, dtype=torch.bool, device=feature_maps.device)
                for _ in pixels_list
            ]
        if return_cross_instance_mass:
            cross_masses = [
                feature_maps.new_zeros((0,), dtype=torch.float32)
                for _ in pixels_list
            ]
        if return_valid_mask and return_cross_instance_mass:
            return outputs, valid_masks, cross_masses
        if return_valid_mask:
            return outputs, valid_masks
        if return_cross_instance_mass:
            return outputs, cross_masses
        return outputs
    feat_h, feat_w = feature_maps.shape[-2:]
    pixel_h = feat_h * int(patch_size)
    pixel_w = feat_w * int(patch_size)
    mask_hr = torch.cat(
        [
            _prepare_instance_pixel_grid(
                mask,
                pixel_h=pixel_h,
                pixel_w=pixel_w,
                device=feature_maps.device,
            )
            for mask in instance_masks
        ],
        dim=0,
    )[:, 0].long()
    lr_ys = torch.linspace(
        0, pixel_h - 1, feat_h, device=feature_maps.device
    ).round().long()
    lr_xs = torch.linspace(
        0, pixel_w - 1, feat_w, device=feature_maps.device
    ).round().long()
    mask_lr = mask_hr[:, lr_ys][:, :, lr_xs]
    x0_hr = torch.floor(qx).long()
    y0_hr = torch.floor(qy).long()
    x1_hr = (x0_hr + 1).clamp(max=pixel_w - 1)
    y1_hr = (y0_hr + 1).clamp(max=pixel_h - 1)
    wx_hr = (qx - x0_hr).unsqueeze(2)
    wy_hr = (qy - y0_hr).unsqueeze(2)
    batch_index = torch.arange(
        feature_maps.shape[0], device=feature_maps.device
    )[:, None]
    feats_bhwc = feature_maps.permute(0, 2, 3, 1)

    def mask_aware_corner(x_hr, y_hr):
        x_lr = x_hr.float() * (feat_w - 1) / max(pixel_w - 1, 1)
        y_lr = y_hr.float() * (feat_h - 1) / max(pixel_h - 1, 1)
        x0 = torch.floor(x_lr).long()
        y0 = torch.floor(y_lr).long()
        x1 = (x0 + 1).clamp(max=feat_w - 1)
        y1 = (y0 + 1).clamp(max=feat_h - 1)
        wx = x_lr - x0
        wy = y_lr - y0
        center_id = mask_hr[batch_index, y_hr, x_hr]
        ordinary_weights = torch.stack(
            (
                (1 - wx) * (1 - wy),
                wx * (1 - wy),
                (1 - wx) * wy,
                wx * wy,
            ),
            dim=2,
        )
        same_instance = torch.stack(
            (
                mask_lr[batch_index, y0, x0] == center_id,
                mask_lr[batch_index, y0, x1] == center_id,
                mask_lr[batch_index, y1, x0] == center_id,
                mask_lr[batch_index, y1, x1] == center_id,
            ),
            dim=2,
        )
        cross_instance_mass = (
            ordinary_weights * (~same_instance).to(ordinary_weights.dtype)
        ).sum(dim=2)
        weights = (
            ordinary_weights * same_instance.to(ordinary_weights.dtype)
        ).to(feature_maps.dtype)
        weight_sum = weights.sum(dim=2, keepdim=True)
        has_support = weight_sum.squeeze(2) > 0
        weights = weights / torch.where(
            weight_sum == 0, torch.ones_like(weight_sum), weight_sum
        )
        corner_values = torch.stack(
            (
                feats_bhwc[batch_index, y0, x0],
                feats_bhwc[batch_index, y0, x1],
                feats_bhwc[batch_index, y1, x0],
                feats_bhwc[batch_index, y1, x1],
            ),
            dim=2,
        )
        return (
            (corner_values * weights.unsqueeze(3)).sum(dim=2),
            has_support,
            cross_instance_mass,
        )

    value00, support00, cross00 = mask_aware_corner(x0_hr, y0_hr)
    value10, support10, cross10 = mask_aware_corner(x1_hr, y0_hr)
    value01, support01, cross01 = mask_aware_corner(x0_hr, y1_hr)
    value11, support11, cross11 = mask_aware_corner(x1_hr, y1_hr)
    outer00 = (1 - wx_hr) * (1 - wy_hr)
    outer10 = wx_hr * (1 - wy_hr)
    outer01 = (1 - wx_hr) * wy_hr
    outer11 = wx_hr * wy_hr
    values = (
        value00 * outer00
        + value10 * outer10
        + value01 * outer01
        + value11 * outer11
    )
    cross_instance_mass = (
        cross00 * outer00.squeeze(2)
        + cross10 * outer10.squeeze(2)
        + cross01 * outer01.squeeze(2)
        + cross11 * outer11.squeeze(2)
    )
    valid_samples = (
        (support00 & (outer00.squeeze(2) > 0))
        | (support10 & (outer10.squeeze(2) > 0))
        | (support01 & (outer01.squeeze(2) > 0))
        | (support11 & (outer11.squeeze(2) > 0))
    )
    outputs = []
    valid_masks = []
    cross_masses = []
    samples_per_point = int(window_size) * int(window_size)
    for index, count in enumerate(counts):
        point_count = int(pixels_list[index].shape[0])
        descriptors = (
            values[index, :count]
            .reshape(point_count, samples_per_point, -1)
            .mean(dim=1)
        )
        ax, ay, _, _ = pixels_to_patch_aligned(
            pixels_list[index],
            image_hws[index],
            feature_maps[index : index + 1],
            patch_size=int(patch_size),
        )
        query_x = ax.round().long().clamp(0, pixel_w - 1)
        query_y = ay.round().long().clamp(0, pixel_h - 1)
        query_ids = mask_hr[index, query_y, query_x]
        outputs.append(
            _blend_sparse_instance_prototypes(
                descriptors,
                feature_maps[index : index + 1],
                query_ids,
                mask_lr[index],
                alpha=float(feat_blending_coef),
            )
        )
        if return_valid_mask:
            valid_masks.append(
                valid_samples[index, :count]
                .reshape(point_count, samples_per_point)
                .any(dim=1)
            )
        if return_cross_instance_mass:
            cross_masses.append(
                cross_instance_mass[index, :count]
                .reshape(point_count, samples_per_point)
                .mean(dim=1)
                .float()
            )
    if return_valid_mask and return_cross_instance_mass:
        return outputs, valid_masks, cross_masses
    if return_valid_mask:
        return outputs, valid_masks
    if return_cross_instance_mass:
        return outputs, cross_masses
    return outputs


def sample_instance_point_patch_features(
    feature_map: torch.Tensor,
    pixels: torch.Tensor,
    image_hw: Tuple[int, int],
    *,
    instance_mask: torch.Tensor,
    patch_size: int = DEFAULT_PATCH_SIZE,
    token_radius: int = 1,
    local_upsample_size: int = DEFAULT_LOCAL_UPSIZE,
    window_size: int = DEFAULT_WINDOW_SIZE,
    pool: str = "mean",
    instance_invalid_id: int = 0,
    feat_pixel: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Legacy window-filtered readout. Prefer ``build_instance_pixel_feature_map`` + ``sample_point_patch_features``."""
    if pixels.numel() == 0:
        if feature_map.ndim == 3:
            return feature_map.new_zeros((0, feature_map.shape[0]))
        return feature_map.new_zeros((0, feature_map.shape[1]))
    if pool != "mean":
        raise ValueError("instance_point_patch currently supports pool='mean' only")
    if feature_map.ndim == 3:
        feature_map = feature_map.unsqueeze(0)
    if feature_map.shape[0] != 1:
        raise ValueError("sample_instance_point_patch_features expects a single feature map [1,C,H,W]")

    expected_local = (2 * token_radius + 1) * patch_size
    if local_upsample_size != expected_local:
        raise ValueError(
            f"local_upsample_size={local_upsample_size} must equal "
            f"(2*token_radius+1)*patch_size={expected_local}"
        )

    ax, ay, _input_h, _input_w = pixels_to_patch_aligned(
        pixels, image_hw, feature_map, patch_size=patch_size
    )
    feat_h, feat_w = feature_map.shape[-2:]
    pixel_h = feat_h * patch_size
    pixel_w = feat_w * patch_size
    if feat_pixel is None:
        feat_pixel = upsample_feature_map_to_pixels(feature_map, patch_size=patch_size)
    instance_grid = _prepare_instance_pixel_grid(
        instance_mask,
        pixel_h=pixel_h,
        pixel_w=pixel_w,
        device=feature_map.device,
    )

    sample_grid = build_global_subpixel_grid(
        ax,
        ay,
        pixel_h=pixel_h,
        pixel_w=pixel_w,
        window_size=window_size,
    )
    center_grid = build_global_subpixel_grid(
        ax,
        ay,
        pixel_h=pixel_h,
        pixel_w=pixel_w,
        window_size=1,
    )
    sampled = F.grid_sample(
        feat_pixel,
        sample_grid,
        mode="bilinear",
        align_corners=True,
        padding_mode="border",
    )
    center = F.grid_sample(
        feat_pixel,
        center_grid,
        mode="bilinear",
        align_corners=True,
        padding_mode="border",
    )
    channels = sampled.shape[1]
    num_points = ax.shape[0]
    num_samples = int(window_size * window_size)
    sampled = sampled.squeeze(0).squeeze(-1).reshape(channels, num_points, num_samples)
    center = center.squeeze(0).squeeze(-1).reshape(channels, num_points)

    sampled_ids = _sample_instance_ids_from_grid(instance_grid, sample_grid).reshape(num_points, num_samples)
    center_ids = _sample_instance_ids_from_grid(instance_grid, center_grid).reshape(num_points, 1)
    valid = (sampled_ids == center_ids) & (center_ids != int(instance_invalid_id))
    weights = valid.to(dtype=sampled.dtype).unsqueeze(0)
    denom = weights.sum(dim=-1).clamp_min(1.0)
    pooled = (sampled * weights).sum(dim=-1) / denom
    has_valid = valid.any(dim=1)
    pooled[:, ~has_valid] = center[:, ~has_valid]
    return pooled.transpose(0, 1)


def sample_point_patch_features_batch(
    feature_maps: torch.Tensor,
    pixels_list: list,
    image_hws: list,
    **kwargs,
) -> list:
    """Apply point-patch readout per batch item (variable point counts)."""
    outputs = []
    patch_size = int(kwargs.get("patch_size", DEFAULT_PATCH_SIZE))
    feat_pixels = upsample_feature_map_to_pixels(feature_maps, patch_size=patch_size)
    for i in range(feature_maps.shape[0]):
        fm = feature_maps[i : i + 1]
        if fm.ndim == 3:
            fm = fm.unsqueeze(0)
        outputs.append(
            sample_point_patch_features(
                fm,
                pixels_list[i],
                image_hws[i],
                feat_pixel=feat_pixels[i : i + 1],
                **kwargs,
            )
        )
    return outputs
