"""SnD-style instance-mask feature map ops (mask-aware upsample + instance blending)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


_MASK_AWARE_GRID_CACHE = {}


def _mask_aware_grid_tensors(
    *,
    height_lr: int,
    width_lr: int,
    out_h: int,
    out_w: int,
    device: torch.device,
):
    key = (str(device), int(height_lr), int(width_lr), int(out_h), int(out_w))
    cached = _MASK_AWARE_GRID_CACHE.get(key)
    if cached is not None:
        return cached

    xs = torch.linspace(0, width_lr - 1, out_w, device=device)
    ys = torch.linspace(0, height_lr - 1, out_h, device=device)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

    x0 = torch.floor(grid_x).long()
    x1 = torch.clamp(x0 + 1, max=width_lr - 1)
    y0 = torch.floor(grid_y).long()
    y1 = torch.clamp(y0 + 1, max=height_lr - 1)

    wx = grid_x - x0.float()
    wy = grid_y - y0.float()
    tensors = (
        x0,
        x1,
        y0,
        y1,
        torch.linspace(0, out_h - 1, height_lr, device=device).round().long().clamp(0, out_h - 1),
        torch.linspace(0, out_w - 1, width_lr, device=device).round().long().clamp(0, out_w - 1),
        (1 - wx) * (1 - wy),
        wx * (1 - wy),
        (1 - wx) * wy,
        wx * wy,
    )
    _MASK_AWARE_GRID_CACHE[key] = tensors
    return tensors


def mask_aware_bilinear_upsample_hr_mask(
    feats_lr: Tensor,
    mask_hr: Tensor,
    out_h: int,
    out_w: int,
) -> Tensor:
    """Upsample low-res features to HR using instance-id constrained bilinear weights."""
    channels, height_lr, width_lr = feats_lr.shape
    device = feats_lr.device
    mask_hr = mask_hr.long()

    x0, x1, y0, y1, lr_ys, lr_xs, base_w00, base_w01, base_w10, base_w11 = _mask_aware_grid_tensors(
        height_lr=height_lr,
        width_lr=width_lr,
        out_h=out_h,
        out_w=out_w,
        device=device,
    )
    w00 = base_w00
    w01 = base_w01
    w10 = base_w10
    w11 = base_w11

    def gather_feats(y_idx: Tensor, x_idx: Tensor) -> Tensor:
        return feats_lr[:, y_idx, x_idx]

    mask_center = mask_hr
    mask_lr = mask_hr[lr_ys][:, lr_xs]

    mask00 = mask_lr[y0, x0]
    mask01 = mask_lr[y0, x1]
    mask10 = mask_lr[y1, x0]
    mask11 = mask_lr[y1, x1]

    valid00 = (mask00 == mask_center).float()
    valid01 = (mask01 == mask_center).float()
    valid10 = (mask10 == mask_center).float()
    valid11 = (mask11 == mask_center).float()

    w00 = w00 * valid00
    w01 = w01 * valid01
    w10 = w10 * valid10
    w11 = w11 * valid11

    weight_sum = w00 + w01 + w10 + w11
    weight_sum = torch.where(weight_sum == 0, torch.ones_like(weight_sum), weight_sum)
    w00 = w00 / weight_sum
    w01 = w01 / weight_sum
    w10 = w10 / weight_sum
    w11 = w11 / weight_sum

    f00 = gather_feats(y0, x0)
    f01 = gather_feats(y0, x1)
    f10 = gather_feats(y1, x0)
    f11 = gather_feats(y1, x1)

    return (
        f00 * w00.unsqueeze(0)
        + f01 * w01.unsqueeze(0)
        + f10 * w10.unsqueeze(0)
        + f11 * w11.unsqueeze(0)
    )


def _blend_single_view(feat: Tensor, mask: Tensor, alpha: float) -> Tensor:
    """Blend ``[C,H,W]`` features within each instance id in ``[H,W]`` mask."""
    channels, height, width = feat.shape
    mask_flat = mask.reshape(-1)
    feat_flat = feat.reshape(channels, -1)
    num_pixels = int(mask_flat.numel())
    if num_pixels == 0:
        return feat.clone()

    unique_vals, inverse = torch.unique(mask_flat, return_inverse=True)
    num_regions = unique_vals.numel()

    sums = feat_flat.new_zeros(channels, num_regions)
    counts = feat_flat.new_zeros(num_regions)
    sums.scatter_add_(1, inverse.unsqueeze(0).expand(channels, -1), feat_flat)
    counts.scatter_add_(0, inverse, feat_flat.new_ones(num_pixels))

    region_means = sums / counts.clamp_min(1.0).unsqueeze(0)
    blended_means = region_means.gather(1, inverse.unsqueeze(0).expand(channels, -1))
    out_flat = alpha * feat_flat + (1.0 - alpha) * blended_means
    return out_flat.reshape(channels, height, width)


def blend_with_mask(features: Tensor, masks: Tensor, alpha: float = 0.5) -> Tensor:
    """Blend features within each instance region."""
    if features.ndim == 4:
        features = features.unsqueeze(1)
        masks = masks.unsqueeze(1)
        squeeze_view = True
    elif features.ndim == 5:
        squeeze_view = False
    else:
        raise ValueError("features must be [B,C,H,W] or [B,V,C,H,W]")

    batch_size, num_views, _channels, height, width = features.shape
    mask_h, mask_w = masks.shape[-2:]
    if (mask_h, mask_w) != (height, width):
        masks_reshaped = masks.reshape(batch_size * num_views, 1, mask_h, mask_w).float()
        masks_resized = F.interpolate(masks_reshaped, size=(height, width), mode="nearest")
        masks = masks_resized.long().reshape(batch_size, num_views, height, width)

    blended = torch.empty_like(features)
    for batch_idx in range(batch_size):
        for view_idx in range(num_views):
            blended[batch_idx, view_idx] = _blend_single_view(
                features[batch_idx, view_idx],
                masks[batch_idx, view_idx],
                alpha,
            )

    if squeeze_view:
        return blended.squeeze(1)
    return blended


def resize_instance_mask_to_pixel_grid(
    instance_mask: Tensor,
    *,
    pixel_h: int,
    pixel_w: int,
    device: torch.device,
) -> Tensor:
    """Nearest-neighbor resize of instance ids to ``[pixel_h, pixel_w]``."""
    if instance_mask.ndim == 4:
        instance_mask = instance_mask.squeeze(0)
    if instance_mask.ndim == 3 and instance_mask.shape[0] == 1:
        instance_mask = instance_mask.squeeze(0)
    if instance_mask.ndim != 2:
        raise ValueError("instance_mask must be [H,W], [1,H,W], or [1,1,H,W]")
    mask = instance_mask.to(device=device, dtype=torch.float32)[None, None]
    if mask.shape[-2:] != (pixel_h, pixel_w):
        mask = F.interpolate(mask, size=(pixel_h, pixel_w), mode="nearest")
    return mask.squeeze(0).squeeze(0).long()


def upsample_feature_map_mask_aware(
    feature_map: Tensor,
    instance_mask: Tensor,
    *,
    patch_size: int,
) -> Tensor:
    """Mask-aware bilinear upsample ``[1,C,H',W']`` to patch-aligned pixel resolution."""
    if feature_map.ndim == 3:
        feature_map = feature_map.unsqueeze(0)
    if feature_map.shape[0] != 1:
        raise ValueError("upsample_feature_map_mask_aware expects a single feature map [1,C,H,W]")

    feat_h, feat_w = feature_map.shape[-2:]
    pixel_h = feat_h * patch_size
    pixel_w = feat_w * patch_size
    mask_hr = resize_instance_mask_to_pixel_grid(
        instance_mask,
        pixel_h=pixel_h,
        pixel_w=pixel_w,
        device=feature_map.device,
    )

    # feats_lr must be [C, H_lr, W_lr]; do not pass a single channel [H, W].
    upsampled = mask_aware_bilinear_upsample_hr_mask(
        feature_map[0],
        mask_hr,
        pixel_h,
        pixel_w,
    )
    return upsampled.unsqueeze(0)


def blend_feature_map_with_instance(
    feat_pixel: Tensor,
    instance_mask: Tensor,
    *,
    alpha: float,
    patch_size: int,
) -> Tensor:
    """Apply SnD instance blending on a pixel feature map ``[1,C,H,W]``."""
    if alpha >= 1.0:
        return feat_pixel
    if feat_pixel.ndim == 3:
        feat_pixel = feat_pixel.unsqueeze(0)
    pixel_h, pixel_w = feat_pixel.shape[-2:]
    mask_hr = resize_instance_mask_to_pixel_grid(
        instance_mask,
        pixel_h=pixel_h,
        pixel_w=pixel_w,
        device=feat_pixel.device,
    )
    return blend_with_mask(feat_pixel, mask_hr.unsqueeze(0), alpha=alpha)
