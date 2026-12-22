"""ROMA / dense matcher supervision: confidence filter and cycle consistency."""

from typing import Dict, Optional, Sequence, Tuple

import torch


_DEFAULT_MATCH_ALIGNED_KEYS = (
    "mkpts0",
    "mkpts1",
    "confidence",
    "match_world_points",
    "world_points",
    "instance_ids0",
    "instance_ids1",
    "instance_contrast_valid",
)


def _cdist_min_rows(query: torch.Tensor, reference: torch.Tensor, *, chunk_size: int = 4096) -> Tuple[torch.Tensor, torch.Tensor]:
    """Row-wise min distance/argmin without materializing full [N, M] cdist."""
    if query.numel() == 0 or reference.numel() == 0:
        device = query.device
        empty = torch.zeros(0, dtype=torch.float32, device=device)
        return empty, torch.zeros(0, dtype=torch.long, device=device)
    if query.shape[0] <= chunk_size and reference.shape[0] <= chunk_size:
        dist = torch.cdist(query, reference)
        return dist.min(dim=1)

    best_dist = torch.full((query.shape[0],), float("inf"), device=query.device, dtype=torch.float32)
    best_idx = torch.zeros(query.shape[0], dtype=torch.long, device=query.device)
    for start in range(0, query.shape[0], chunk_size):
        end = min(start + chunk_size, query.shape[0])
        dist = torch.cdist(query[start:end], reference)
        chunk_dist, chunk_idx = dist.min(dim=1)
        replace = chunk_dist < best_dist[start:end]
        if replace.any():
            rows = torch.arange(start, end, device=query.device)[replace]
            best_dist[rows] = chunk_dist[replace]
            best_idx[rows] = chunk_idx[replace]
    return best_dist, best_idx


def filter_matches_by_confidence(
    matches: Dict[str, torch.Tensor],
    *,
    min_confidence: float = 0.0,
) -> Dict[str, torch.Tensor]:
    """Keep inlier matches whose confidence >= min_confidence."""
    if min_confidence <= 0.0 or matches["mkpts0"].numel() == 0:
        return matches
    confidence = matches.get("confidence")
    if confidence is None or confidence.numel() == 0:
        return matches
    device = matches["mkpts0"].device
    confidence = confidence.to(device=device, dtype=torch.float32)
    keep = confidence >= float(min_confidence)
    if not keep.any():
        return {
            **matches,
            "mkpts0": matches["mkpts0"][:0],
            "mkpts1": matches["mkpts1"][:0],
            "confidence": confidence[:0],
        }
    filtered = {
        **matches,
        "mkpts0": matches["mkpts0"][keep],
        "mkpts1": matches["mkpts1"][keep],
        "confidence": confidence[keep],
    }
    if "num_inliers" in matches:
        filtered["num_inliers"] = torch.tensor(int(keep.sum().item()), device=device)
    return filtered


def filter_matches_cycle_consistency(
    matches01: Dict[str, torch.Tensor],
    matches10: Dict[str, torch.Tensor],
    *,
    pixel_threshold: float = 3.0,
) -> Dict[str, torch.Tensor]:
    """Keep forward matches (0->1) that agree with backward matches (1->0)."""
    mkpts0 = matches01["mkpts0"]
    mkpts1 = matches01["mkpts1"]
    if mkpts0.numel() == 0 or matches10["mkpts0"].numel() == 0:
        return matches01

    device = mkpts0.device
    back0 = matches10["mkpts0"].to(device=device, dtype=torch.float32)
    back1 = matches10["mkpts1"].to(device=device, dtype=torch.float32)
    forward1 = mkpts1.float()
    forward0 = mkpts0.float()

    nearest_back0_dist, nearest_back0_idx = _cdist_min_rows(forward1, back0)
    keep = nearest_back0_dist <= float(pixel_threshold)
    if not keep.any():
        empty_conf = matches01.get("confidence", torch.zeros(0, device=device))[:0]
        return {**matches01, "mkpts0": mkpts0[:0], "mkpts1": mkpts1[:0], "confidence": empty_conf}

    recovered0 = back1[nearest_back0_idx[keep]]
    cycle_dist = torch.linalg.norm(recovered0 - forward0[keep], dim=1)
    keep_indices = torch.nonzero(keep, as_tuple=False).flatten()
    keep_indices = keep_indices[cycle_dist <= float(pixel_threshold)]
    if keep_indices.numel() == 0:
        empty_conf = matches01.get("confidence", torch.zeros(0, device=device))[:0]
        return {**matches01, "mkpts0": mkpts0[:0], "mkpts1": mkpts1[:0], "confidence": empty_conf}

    filtered = {
        **matches01,
        "mkpts0": mkpts0[keep_indices],
        "mkpts1": mkpts1[keep_indices],
    }
    if "confidence" in matches01 and matches01["confidence"].numel() == matches01["mkpts0"].numel():
        filtered["confidence"] = matches01["confidence"][keep_indices]
    if "num_inliers" in matches01:
        filtered["num_inliers"] = torch.tensor(int(keep_indices.numel()), device=device)
    return filtered


def sample_random_negative_pixels(
    image_hw: Tuple[int, int],
    num_samples: int,
    *,
    positive_pixels: torch.Tensor,
    exclusion_radius: float = 16.0,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Sample random xy pixels far from positive correspondence locations."""
    image_h, image_w = image_hw
    if num_samples <= 0:
        dev = device or (positive_pixels.device if positive_pixels.numel() else torch.device("cpu"))
        return torch.zeros(0, 2, dtype=torch.float32, device=dev)

    dev = device or positive_pixels.device
    positives = positive_pixels.to(device=dev, dtype=torch.float32)
    collected = []
    attempts = 0
    max_attempts = max(num_samples * 32, 256)
    while len(collected) < num_samples and attempts < max_attempts:
        batch = max(min(num_samples - len(collected), 512), 1)
        xs = torch.randint(0, max(image_w, 1), (batch,), device=dev, dtype=torch.float32)
        ys = torch.randint(0, max(image_h, 1), (batch,), device=dev, dtype=torch.float32)
        candidates = torch.stack([xs, ys], dim=1)
        if positives.numel() == 0 or exclusion_radius <= 0:
            collected.extend(candidates[: num_samples - len(collected)].unbind(0))
            attempts += 1
            continue
        min_dist, _ = _cdist_min_rows(candidates, positives)
        far = min_dist > float(exclusion_radius)
        for point in candidates[far]:
            collected.append(point)
            if len(collected) >= num_samples:
                break
        attempts += 1
    if not collected:
        return torch.zeros(0, 2, dtype=torch.float32, device=dev)
    return torch.stack(collected[:num_samples], dim=0)


def subsample_matches(
    matches: Dict[str, torch.Tensor],
    max_matches: int,
    *,
    confidence: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Uniform subsample or top-by-confidence when ROMA returns too many pairs."""
    mkpts0 = matches["mkpts0"]
    n = int(mkpts0.shape[0])
    if max_matches <= 0 or n <= max_matches:
        return matches
    device = mkpts0.device
    conf = matches.get("confidence")
    if conf is not None and conf.numel() == n:
        order = torch.topk(conf.to(device=device, dtype=torch.float32), k=max_matches, largest=True).indices
    else:
        order = torch.linspace(0, n - 1, max_matches, device=device).long()
    filtered = dict(matches)
    for key, value in matches.items():
        if torch.is_tensor(value) and value.ndim > 0 and value.shape[0] == n:
            filtered[key] = value[order]
    filtered["mkpts0"] = matches["mkpts0"][order]
    filtered["mkpts1"] = matches["mkpts1"][order]
    if conf is not None and conf.numel() == n:
        filtered["confidence"] = conf[order]
    return filtered


def spatially_stratified_subsample_matches(
    matches: Dict[str, torch.Tensor],
    max_matches: int,
    *,
    image_hw0: Tuple[int, int],
    image_hw1: Tuple[int, int],
    grid_rows: int = 12,
    grid_cols: int = 16,
    cell_cap: int = 128,
    match_aligned_keys: Optional[Sequence[str]] = None,
) -> Dict[str, torch.Tensor]:
    """Greedily keep high-confidence matches under source and target cell caps."""
    mkpts0 = matches["mkpts0"]
    mkpts1 = matches["mkpts1"]
    n = min(int(mkpts0.shape[0]), int(mkpts1.shape[0]))
    if n == 0:
        return matches
    if grid_rows <= 0 or grid_cols <= 0:
        raise ValueError("grid_rows and grid_cols must be positive")
    if cell_cap <= 0:
        raise ValueError("cell_cap must be positive")
    if image_hw0[0] <= 0 or image_hw0[1] <= 0 or image_hw1[0] <= 0 or image_hw1[1] <= 0:
        raise ValueError("image heights and widths must be positive")

    limit = n if max_matches <= 0 else min(int(max_matches), n)
    points0 = mkpts0[:n].detach().to(device="cpu", dtype=torch.float32)
    points1 = mkpts1[:n].detach().to(device="cpu", dtype=torch.float32)

    def cell_ids(points: torch.Tensor, image_hw: Tuple[int, int]) -> torch.Tensor:
        image_h, image_w = image_hw
        rows = torch.clamp((points[:, 1] * grid_rows / image_h).floor().long(), 0, grid_rows - 1)
        cols = torch.clamp((points[:, 0] * grid_cols / image_w).floor().long(), 0, grid_cols - 1)
        return rows * grid_cols + cols

    cells0 = cell_ids(points0, image_hw0)
    cells1 = cell_ids(points1, image_hw1)
    confidence = matches.get("confidence")
    if confidence is not None and confidence.numel() >= n:
        scores = confidence[:n].detach().to(device="cpu", dtype=torch.float32)
    else:
        scores = torch.zeros(n, dtype=torch.float32)

    num_cells = grid_rows * grid_cols
    source_degree = torch.bincount(cells0, minlength=num_cells)
    target_degree = torch.bincount(cells1, minlength=num_cells)
    candidate_order = sorted(
        range(n),
        key=lambda idx: (
            int(source_degree[cells0[idx]]) + int(target_degree[cells1[idx]]),
            -float(scores[idx]),
            idx,
        ),
    )
    counts0 = [0] * num_cells
    counts1 = [0] * num_cells
    selected = []
    for idx in candidate_order:
        cell0 = int(cells0[idx])
        cell1 = int(cells1[idx])
        if counts0[cell0] >= cell_cap or counts1[cell1] >= cell_cap:
            continue
        selected.append(idx)
        counts0[cell0] += 1
        counts1[cell1] += 1
        if len(selected) >= limit:
            break

    selected.sort(key=lambda idx: (-float(scores[idx]), idx))
    selected_indices = torch.tensor(selected, dtype=torch.long, device=mkpts0.device)
    filtered = dict(matches)
    keys = _DEFAULT_MATCH_ALIGNED_KEYS if match_aligned_keys is None else match_aligned_keys
    for key in keys:
        value = matches.get(key)
        if not torch.is_tensor(value) or value.ndim == 0 or value.numel() == 0:
            continue
        if value.shape[0] != n:
            raise ValueError(
                f"Declared match-aligned tensor {key!r} has length {value.shape[0]}, expected {n}"
            )
        filtered[key] = value.index_select(0, selected_indices.to(value.device))
    return filtered


def normalize_match_confidence(confidence: torch.Tensor) -> torch.Tensor:
    """Per-batch weights in [0, 1], mean-normalized for stable loss scale."""
    if confidence.numel() == 0:
        return confidence
    weights = confidence.clamp_min(0.0)
    if weights.max() > 0:
        weights = weights / weights.max().clamp_min(1e-6)
    return weights / weights.mean().clamp_min(1e-6)
