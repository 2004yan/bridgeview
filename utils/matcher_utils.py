from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn.functional as F


def filter_matches_by_confidence(matches: Dict[str, torch.Tensor], min_confidence: float) -> Dict[str, torch.Tensor]:
    if "confidence" not in matches:
        return matches
    keep = matches["confidence"] >= min_confidence
    return {key: value[keep] if torch.is_tensor(value) and value.shape[:1] == keep.shape else value for key, value in matches.items()}


def _to_grayscale_batch(image: torch.Tensor) -> torch.Tensor:
    if image.ndim == 3:
        image = image.unsqueeze(0)
    image = image.float()
    if image.shape[1] == 1:
        return image
    weights = torch.tensor([0.299, 0.587, 0.114], dtype=image.dtype, device=image.device).view(1, 3, 1, 1)
    return (image[:, :3] * weights).sum(dim=1, keepdim=True)


class LoFTRMatcher(torch.nn.Module):
    """Thin optional wrapper around Kornia LoFTR."""

    def __init__(self, pretrained: str = "outdoor", min_confidence: float = 0.2, resize_long_edge: Optional[int] = None):
        super().__init__()
        try:
            from kornia.feature import LoFTR
        except ImportError as exc:
            raise ImportError("LoFTRMatcher requires kornia. Install kornia or use --matcher none/cache.") from exc

        self.matcher = LoFTR(pretrained=pretrained)
        self.min_confidence = min_confidence
        self.resize_long_edge = resize_long_edge

    def _prepare(self, image: torch.Tensor):
        gray = _to_grayscale_batch(image)
        original_hw = torch.tensor(gray.shape[-2:], dtype=torch.float32, device=gray.device)
        if self.resize_long_edge is None:
            return gray, torch.ones(2, dtype=torch.float32, device=gray.device)

        height, width = gray.shape[-2:]
        scale = self.resize_long_edge / float(max(height, width))
        new_hw = (int(round(height * scale)), int(round(width * scale)))
        resized = F.interpolate(gray, size=new_hw, mode="bilinear", align_corners=False)
        resized_hw = torch.tensor(new_hw, dtype=torch.float32, device=gray.device)
        return resized, original_hw / resized_hw

    @torch.no_grad()
    def forward(self, image0: torch.Tensor, image1: torch.Tensor) -> Dict[str, torch.Tensor]:
        image0_gray, scale0 = self._prepare(image0)
        image1_gray, scale1 = self._prepare(image1)
        out = self.matcher({"image0": image0_gray, "image1": image1_gray})
        mkpts0 = out["keypoints0"] * scale0.flip(0)
        mkpts1 = out["keypoints1"] * scale1.flip(0)
        confidence = out.get("confidence", torch.ones(mkpts0.shape[0], device=mkpts0.device))
        return filter_matches_by_confidence(
            {"mkpts0": mkpts0, "mkpts1": mkpts1, "confidence": confidence},
            self.min_confidence,
        )


class SuperGlueMatcher(torch.nn.Module):
    """Optional adapter for projects that vendor the official SuperGlue matcher."""

    def __init__(self, min_confidence: float = 0.2):
        super().__init__()
        try:
            from models.matching import Matching
        except ImportError as exc:
            raise ImportError(
                "SuperGlueMatcher requires the official SuperGlue `models.matching` "
                "module on PYTHONPATH. Use --matcher loftr unless you have vendored it."
            ) from exc

        self.matcher = Matching(
            {
                "superpoint": {"nms_radius": 4, "keypoint_threshold": 0.005, "max_keypoints": 2048},
                "superglue": {"weights": "outdoor", "sinkhorn_iterations": 20, "match_threshold": min_confidence},
            }
        ).eval()
        self.min_confidence = min_confidence

    @torch.no_grad()
    def forward(self, image0: torch.Tensor, image1: torch.Tensor) -> Dict[str, torch.Tensor]:
        image0_gray = _to_grayscale_batch(image0)
        image1_gray = _to_grayscale_batch(image1)
        pred = self.matcher({"image0": image0_gray, "image1": image1_gray})
        keypoints0 = pred["keypoints0"][0]
        keypoints1 = pred["keypoints1"][0]
        matches0 = pred["matches0"][0]
        scores0 = pred["matching_scores0"][0]
        valid = (matches0 >= 0) & (scores0 >= self.min_confidence)
        matched_idx1 = matches0[valid].long()
        return {
            "mkpts0": keypoints0[valid],
            "mkpts1": keypoints1[matched_idx1],
            "confidence": scores0[valid],
        }


class CachedMatcher:
    def __init__(self, matcher, cache_dir):
        self.matcher = matcher
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def to(self, device):
        if hasattr(self.matcher, "to"):
            self.matcher.to(device)
        return self

    def eval(self):
        if hasattr(self.matcher, "eval"):
            self.matcher.eval()
        return self

    def _cache_path(self, scene_name: str, image_id0: str, image_id1: str) -> Path:
        return self.cache_dir / scene_name / f"{image_id0}__{image_id1}.pt"

    def __call__(self, scene_name: str, image_id0: str, image_id1: str, image0: torch.Tensor, image1: torch.Tensor):
        cache_path = self._cache_path(scene_name, image_id0, image_id1)
        if cache_path.exists():
            return torch.load(cache_path, map_location=image0.device)

        matches = self.matcher(image0, image1)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({key: value.detach().cpu() if torch.is_tensor(value) else value for key, value in matches.items()}, cache_path)
        return matches


def build_matcher(name: str, *, min_confidence: float, cache_dir: Optional[str] = None, resize_long_edge: Optional[int] = None):
    if name == "loftr":
        matcher = LoFTRMatcher(min_confidence=min_confidence, resize_long_edge=resize_long_edge)
    elif name == "superglue":
        matcher = SuperGlueMatcher(min_confidence=min_confidence)
    elif name in ("none", "disabled"):
        matcher = None
    else:
        raise ValueError(f"Unsupported matcher: {name}")

    if matcher is not None and cache_dir:
        matcher = CachedMatcher(matcher, cache_dir)
    return matcher
