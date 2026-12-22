import importlib.util
import inspect
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

_ROMA_MODELS = {}
_TINY_ROMA_MODELS = {}
_ROMAV2_MODELS = {}
_LOFTR_MATCHERS = {}
MATCHER_BACKENDS = ("pycolmap", "opencv", "roma", "tiny_roma", "romav2", "loftr", "auto")
def _default_romav2_src() -> str:
    """Prefer <package root>/romav2/src, fallback <workspace>/romav2/src."""
    package_root = Path(__file__).resolve().parents[1]
    for base in (package_root, package_root.parent):
        src = base / "romav2" / "src"
        if (src / "romav2" / "__init__.py").is_file():
            return str(src)
    return str(package_root / "romav2" / "src")


_DEFAULT_ROMAV2_SRC = _default_romav2_src()
DINOV2_VITL14_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth"
TINY_ROMA_V1_URL = "https://github.com/Parskatt/storage/releases/download/roma/tiny_roma_v1_outdoor.pth"
XFEAT_WEIGHTS_URL = "https://github.com/verlab/accelerated_features/raw/main/weights/xfeat.pt"
_MATCHER_RUNTIME: Dict[str, str] = {}


def ensure_romav2_matmul_precision() -> None:
    """RoMaV2 forward() requires torch float32 matmul precision 'highest'."""
    if torch.get_float32_matmul_precision() != "highest":
        torch.set_float32_matmul_precision("highest")


def resolve_roma_sample_cap(
    max_matches: int,
    *,
    height0: int,
    width0: int,
    height1: int,
    width1: int,
    pixel_fraction: float = 0.8,
    hard_max: int = 0,
) -> int:
    """Resolve RoMa ``model.sample(..., num=...)`` cap."""
    pixel_cap = int(min(height0 * width0, height1 * width1))
    pixel_cap = max(pixel_cap, 1)
    frac = float(pixel_fraction)
    if not (0.0 < frac <= 1.0):
        frac = 0.8 if int(max_matches) <= 0 else 1.0
    scaled_cap = max(int(pixel_cap * frac), 1)
    if int(max_matches) > 0:
        scaled_cap = min(int(max_matches), scaled_cap)
    if int(hard_max) > 0:
        scaled_cap = min(scaled_cap, int(hard_max))
    return max(scaled_cap, 1)


def kde_gaussian_density_chunked(
    x,
    std: float = 0.1,
    device=None,
    chunk_size: int = 4096,
    auto_cpu_threshold: int = 131072,
):
    """Memory-safe KDE for RoMa balanced sampling (no full [N, N] ``cdist`` buffer)."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x)
    n = int(x.shape[0])
    if n > int(auto_cpu_threshold) and device.type == "cuda":
        density = kde_gaussian_density_chunked(
            x,
            std=std,
            device=torch.device("cpu"),
            chunk_size=chunk_size,
            auto_cpu_threshold=0,
        )
        return density.to(device)
    x = x.to(device=device, dtype=torch.float32)
    if n == 0:
        return torch.zeros(0, device=x.device, dtype=torch.float32)
    inv_two_std2 = 1.0 / (2.0 * float(std) ** 2)
    density = torch.zeros(n, device=x.device, dtype=torch.float32)
    for i in range(0, n, chunk_size):
        end_i = min(i + chunk_size, n)
        xi = x[i:end_i]
        row_sum = torch.zeros(end_i - i, device=x.device, dtype=torch.float32)
        for j in range(0, n, chunk_size):
            end_j = min(j + chunk_size, n)
            dist = torch.cdist(xi, x[j:end_j])
            row_sum += (-(dist**2) * inv_two_std2).exp().sum(dim=1)
        density[i:end_i] = row_sum
    return density


def _sanitize_multinomial_probs(probs: torch.Tensor) -> torch.Tensor:
    """Make RoMa sampling probabilities safe for torch.multinomial."""
    probs = probs.to(dtype=torch.float32)
    probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
    probs = probs.clamp_min(0.0)
    return probs


def roma_balanced_sample(
    model,
    dense_matches: torch.Tensor,
    dense_certainty: torch.Tensor,
    num: int,
    *,
    kde_std: float = 0.1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """BridgeView-owned RoMa ``sample()`` — same logic as DKM, KDE via ``kde_gaussian_density_chunked``."""
    sample_mode = str(getattr(model, "sample_mode", "threshold_balanced"))
    sample_thresh = float(getattr(model, "sample_thresh", 0.05))
    working_certainty = dense_certainty
    if "threshold" in sample_mode:
        working_certainty = dense_certainty.clone()
        working_certainty[working_certainty > sample_thresh] = 1
    elif "pow" in sample_mode:
        working_certainty = dense_certainty ** (1 / 3)
    elif "naive" in sample_mode:
        working_certainty = torch.ones_like(dense_certainty)

    matches = dense_matches.reshape(-1, 4)
    certainty = _sanitize_multinomial_probs(working_certainty.reshape(-1))
    expansion_factor = 4 if "balanced" in sample_mode else 1
    pool_size = min(int(expansion_factor) * int(num), int(certainty.shape[0]))
    if pool_size < 1 or float(certainty.sum().detach().cpu()) <= 0.0:
        return matches[:0], certainty[:0]

    good_samples = torch.multinomial(certainty, num_samples=pool_size, replacement=False)
    good_matches = matches[good_samples]
    good_certainty = certainty[good_samples]
    if "balanced" not in sample_mode:
        return good_matches, good_certainty

    density = kde_gaussian_density_chunked(good_matches, std=kde_std, device=good_matches.device)
    density = torch.nan_to_num(density, nan=float("inf"), posinf=float("inf"), neginf=float("inf")).clamp_min(0.0)
    weights = _sanitize_multinomial_probs(1.0 / (density + 1.0))
    weights[density < 10] = 1e-7
    final_n = min(int(num), int(good_certainty.shape[0]))
    if final_n < 1:
        return good_matches[:0], good_certainty[:0]
    if float(weights.sum().detach().cpu()) <= 0.0:
        weights = torch.ones_like(weights)
    balanced_idx = torch.multinomial(weights, num_samples=final_n, replacement=False)
    return good_matches[balanced_idx], good_certainty[balanced_idx]


def bind_roma_safe_sample(model) -> None:
    """Replace ``model.sample`` so all RoMa paths use BridgeView chunked KDE."""
    if getattr(model, "_bridgeview_safe_sample_bound", False):
        return

    def _sample(dense_matches, dense_certainty, num=10000):
        return roma_balanced_sample(model, dense_matches, dense_certainty, num)

    model.sample = _sample
    model._bridgeview_safe_sample_bound = True


def _patch_dkm_kde_chunked() -> None:
    """Optional: also patch installed ``dkm.utils.kde`` (for code that bypasses ``bind_roma_safe_sample``)."""
    try:
        import dkm.utils.kde as kde_module
    except ImportError:
        return
    if getattr(kde_module, "_bridgeview_chunked_kde", False):
        return
    kde_module.kde = kde_gaussian_density_chunked
    kde_module._bridgeview_chunked_kde = True


def romav2_enabled() -> bool:
    """RoMaV2 is opt-in only (set BRIDGEVIEW_ALLOW_ROMAV2=1). Default training uses RoMa v1."""
    return os.environ.get("BRIDGEVIEW_ALLOW_ROMAV2", "").strip().lower() in ("1", "true", "yes")


def resolve_matcher_backend(
    matcher_backend: str,
    *,
    ransac_model: str = "fundamental",
) -> Tuple[str, str]:
    """Normalize matcher backend/ransac for training. romav2 → roma unless BRIDGEVIEW_ALLOW_ROMAV2=1."""
    backend = str(matcher_backend)
    ransac = str(ransac_model)
    if backend == "romav2" and not romav2_enabled():
        print(
            "BridgeView: matcher_backend=romav2 is disabled (use RoMa v1). "
            "Switching to matcher_backend=roma. "
            "Export BRIDGEVIEW_ALLOW_ROMAV2=1 only if RoMaV2 is fully installed.",
            flush=True,
        )
        backend = "roma"
    if ransac == "essential" and backend != "romav2":
        print(
            f"BridgeView: ransac_model=essential needs romav2; using fundamental with {backend!r}.",
            flush=True,
        )
        ransac = "fundamental"
    return backend, ransac


def validate_matcher_supervision(*, matcher_backend: str, ransac_model: str) -> None:
    matcher_backend, ransac_model = resolve_matcher_backend(matcher_backend, ransac_model=ransac_model)
    if ransac_model == "essential" and matcher_backend != "romav2":
        raise ValueError(
            f"ransac_model='essential' requires --matcher_backend romav2 (got {matcher_backend!r}). "
            "For RoMa v1 use --matcher_backend roma with --ransac_model fundamental."
        )
    if matcher_backend == "romav2" and ransac_model not in {"essential", "none"}:
        raise ValueError(
            f"matcher_backend='romav2' expects --ransac_model essential (got {ransac_model!r})."
        )


def configure_matcher_runtime(
    *,
    tiny_roma_weights_path: str = "",
    xfeat_weights_path: str = "",
    xfeat_repo_dir: str = "",
    roma_weights_path: str = "",
    dinov2_vitl_checkpoint: str = "",
    romav2_src: str = "",
    romav2_setting: str = "",
    dinov3_local_repo: str = "",
    dinov3_local_zip: str = "",
    dinov3_extract_dir: str = "",
    roma_sample_pixel_fraction: float = 0.8,
    roma_sample_hard_max: int = 0,
    roma_sample_mode: str = "threshold_balanced",
):
    """Set matcher weight paths once (used by sift_match_images / get_or_compute)."""
    global _MATCHER_RUNTIME
    _MATCHER_RUNTIME = {
        key: value
        for key, value in {
            "tiny_roma_weights_path": tiny_roma_weights_path,
            "xfeat_weights_path": xfeat_weights_path,
            "xfeat_repo_dir": xfeat_repo_dir,
            "roma_weights_path": roma_weights_path,
            "dinov2_vitl_checkpoint": dinov2_vitl_checkpoint,
            "dinov3_local_repo": dinov3_local_repo,
            "dinov3_local_zip": dinov3_local_zip,
            "dinov3_extract_dir": dinov3_extract_dir,
        }.items()
        if value
    }
    _MATCHER_RUNTIME["romav2_src"] = romav2_src or _DEFAULT_ROMAV2_SRC
    _MATCHER_RUNTIME["romav2_setting"] = romav2_setting or "scannet1500"
    _MATCHER_RUNTIME["roma_sample_pixel_fraction"] = str(float(roma_sample_pixel_fraction))
    _MATCHER_RUNTIME["roma_sample_hard_max"] = str(int(roma_sample_hard_max))
    _MATCHER_RUNTIME["roma_sample_mode"] = str(roma_sample_mode)
    if dinov3_local_repo or dinov3_local_zip or dinov3_extract_dir or romav2_src:
        from utils.local_dinov3_hub import configure_dinov3_local_hub

        configure_dinov3_local_hub(
            local_repo=dinov3_local_repo,
            local_zip=dinov3_local_zip,
            extract_dir=dinov3_extract_dir,
        )
        ensure_romav2_matmul_precision()


def _resolve_matcher_kwarg(name: str, explicit: str) -> str:
    return explicit or _MATCHER_RUNTIME.get(name, "")


def _empty_matches(
    device: torch.device = torch.device("cpu"),
    *,
    num_keypoints0: int = 0,
    num_keypoints1: int = 0,
    num_raw_matches: int = 0,
) -> Dict[str, torch.Tensor]:
    return {
        "mkpts0": torch.zeros(0, 2, dtype=torch.float32, device=device),
        "mkpts1": torch.zeros(0, 2, dtype=torch.float32, device=device),
        "confidence": torch.zeros(0, dtype=torch.float32, device=device),
        "num_keypoints0": torch.tensor(int(num_keypoints0), device=device),
        "num_keypoints1": torch.tensor(int(num_keypoints1), device=device),
        "num_raw_matches": torch.tensor(int(num_raw_matches), device=device),
        "num_inliers": torch.tensor(0, device=device),
    }


def _with_match_stats(
    matches: Dict[str, torch.Tensor],
    *,
    num_keypoints0: int,
    num_keypoints1: int,
    num_raw_matches: int,
    num_inliers: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    matches["num_keypoints0"] = torch.tensor(int(num_keypoints0), device=device)
    matches["num_keypoints1"] = torch.tensor(int(num_keypoints1), device=device)
    matches["num_raw_matches"] = torch.tensor(int(num_raw_matches), device=device)
    matches["num_inliers"] = torch.tensor(int(num_inliers), device=device)
    return matches


def _as_uint8_gray(image) -> np.ndarray:
    if torch.is_tensor(image):
        image = image.detach().cpu()
        if image.ndim == 3:
            image = image.permute(1, 2, 0)
        image = image.numpy()
    image = np.asarray(image)
    if image.ndim == 3 and image.shape[0] in (1, 3) and image.shape[-1] not in (1, 3):
        image = np.transpose(image, (1, 2, 0))
    if image.dtype != np.uint8:
        image = image.astype(np.float32)
        if image.max(initial=0.0) <= 1.0:
            image = image * 255.0
        image = np.clip(image, 0.0, 255.0).astype(np.uint8)
    if image.ndim == 2:
        return image
    if image.shape[-1] == 1:
        return image[..., 0]
    return (0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2]).astype(np.uint8)


def _as_rgb_pil(image):
    if torch.is_tensor(image):
        image = image.detach().cpu()
        if image.ndim == 3:
            image = image.permute(1, 2, 0)
        image = image.numpy()
    image = np.asarray(image)
    if image.ndim == 3 and image.shape[0] in (1, 3) and image.shape[-1] not in (1, 3):
        image = np.transpose(image, (1, 2, 0))
    if image.dtype != np.uint8:
        image = image.astype(np.float32)
        if image.max(initial=0.0) <= 1.0:
            image = image * 255.0
        image = np.clip(image, 0.0, 255.0).astype(np.uint8)
    if image.ndim == 2:
        image = np.stack([image, image, image], axis=-1)
    if image.shape[-1] == 1:
        image = np.repeat(image, 3, axis=-1)
    from PIL import Image

    return Image.fromarray(image[..., :3]).convert("RGB")


def _rootsift(desc: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if desc is None:
        return None
    desc = desc.astype(np.float32)
    desc /= np.maximum(desc.sum(axis=1, keepdims=True), 1e-12)
    return np.sqrt(desc)


def _mutual_ratio_matches(desc0: np.ndarray, desc1: np.ndarray, ratio: float) -> List:
    import cv2

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward = matcher.knnMatch(desc0, desc1, k=2)
    backward = matcher.knnMatch(desc1, desc0, k=2)

    reverse_best = {}
    for pair in backward:
        if len(pair) != 2:
            continue
        first, second = pair
        if first.distance < ratio * second.distance:
            reverse_best[first.queryIdx] = first.trainIdx

    good = []
    seen = set()
    for pair in forward:
        if len(pair) != 2:
            continue
        first, second = pair
        if first.distance >= ratio * second.distance:
            continue
        if reverse_best.get(first.trainIdx) != first.queryIdx:
            continue
        key = (first.queryIdx, first.trainIdx)
        if key in seen:
            continue
        seen.add(key)
        good.append(first)
    return good


def _ransac_mask(
    pts0_np: np.ndarray,
    pts1_np: np.ndarray,
    *,
    reproj_threshold: float,
    min_matches: int,
    ransac_model: str,
) -> Optional[np.ndarray]:
    import cv2

    if ransac_model == "none":
        return np.ones((pts0_np.shape[0],), dtype=bool)
    if ransac_model not in {"fundamental", "homography", "auto", "essential"}:
        raise ValueError(f"Unsupported RANSAC model: {ransac_model}")
    if ransac_model == "essential":
        raise ValueError("ransac_model='essential' requires matcher_backend='romav2' with view metadata.")

    def fundamental_mask():
        if pts0_np.shape[0] < max(8, min_matches):
            return None
        method = getattr(cv2, "USAC_MAGSAC", cv2.FM_RANSAC)
        _, mask = cv2.findFundamentalMat(
            pts0_np,
            pts1_np,
            method=method,
            ransacReprojThreshold=reproj_threshold,
            confidence=0.999,
            maxIters=10000,
        )
        return mask

    def homography_mask():
        if pts0_np.shape[0] < max(4, min_matches):
            return None
        method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
        _, mask = cv2.findHomography(
            pts0_np,
            pts1_np,
            method=method,
            ransacReprojThreshold=reproj_threshold,
            maxIters=10000,
            confidence=0.999,
        )
        return mask

    if ransac_model == "fundamental":
        return fundamental_mask()
    if ransac_model == "homography":
        return homography_mask()
    mask = fundamental_mask()
    if mask is not None and int(mask.sum()) >= min_matches:
        return mask
    return homography_mask()


def _pycolmap_ransac_mask(
    pts0_np: np.ndarray,
    pts1_np: np.ndarray,
    *,
    reproj_threshold: float,
    min_matches: int,
    ransac_model: str,
) -> Optional[np.ndarray]:
    import pycolmap

    options = pycolmap.RANSACOptions(
        max_error=float(reproj_threshold),
        min_inlier_ratio=0.01,
        confidence=0.9999,
        min_num_trials=1000,
        max_num_trials=100000,
    )

    def extract_mask(result) -> Optional[np.ndarray]:
        if result is None:
            return None
        for key in ("inlier_mask", "inliers", "inlier_mask_"):
            if isinstance(result, dict) and key in result:
                return np.asarray(result[key], dtype=bool).reshape(-1)
        return None

    if ransac_model == "none":
        return np.ones((pts0_np.shape[0],), dtype=bool)
    if ransac_model not in {"fundamental", "homography", "auto", "essential"}:
        raise ValueError(f"Unsupported RANSAC model: {ransac_model}")
    if ransac_model == "essential":
        raise ValueError("ransac_model='essential' requires matcher_backend='romav2' with view metadata.")

    if ransac_model in ("fundamental", "auto") and pts0_np.shape[0] >= max(8, min_matches):
        mask = extract_mask(pycolmap.estimate_fundamental_matrix(pts0_np, pts1_np, options))
        if ransac_model == "fundamental" or (mask is not None and int(mask.sum()) >= min_matches):
            return mask
    if ransac_model in ("homography", "auto") and pts0_np.shape[0] >= max(4, min_matches):
        return extract_mask(pycolmap.estimate_homography_matrix(pts0_np, pts1_np, options))
    return None


def _pycolmap_feature_keypoints(pycolmap, keypoints: np.ndarray):
    return pycolmap.FeatureKeypoints(
        pycolmap.FeatureKeypoint(x=float(item[0]), y=float(item[1])) for item in np.asarray(keypoints)
    )


def _pycolmap_feature_descriptors(pycolmap, descriptors: np.ndarray):
    descriptors = np.asarray(descriptors)
    if descriptors.dtype != np.uint8:
        descriptors = descriptors.astype(np.float32)
        if descriptors.size > 0 and descriptors.max(initial=0.0) <= 1.0:
            descriptors = descriptors * 512.0
        descriptors = np.clip(np.rint(descriptors), 0, 255).astype(np.uint8)
    descriptors = np.ascontiguousarray(descriptors)
    return pycolmap.FeatureDescriptors(pycolmap.FeatureExtractorType.SIFT, descriptors)


def _pycolmap_match_images(
    image0,
    image1,
    *,
    ratio: float,
    reproj_threshold: float,
    max_matches: int,
    min_matches: int,
    ransac_model: str,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    import pycolmap

    gray0 = np.ascontiguousarray(_as_uint8_gray(image0))
    gray1 = np.ascontiguousarray(_as_uint8_gray(image1))

    extraction_options = pycolmap.FeatureExtractionOptions()
    extraction_options.sift.max_num_features = int(max(max_matches * 2, 8192))
    extraction_options.sift.peak_threshold = 0.006666666666666667
    extraction_options.sift.edge_threshold = 10.0
    extraction_options.sift.normalization = pycolmap.Normalization.L1_ROOT
    sift = pycolmap.Sift(extraction_options)
    keypoints0, desc0 = sift.extract(gray0)
    keypoints1, desc1 = sift.extract(gray1)
    if desc0 is None or desc1 is None or keypoints0.shape[0] < min_matches or keypoints1.shape[0] < min_matches:
        return _empty_matches(
            device,
            num_keypoints0=0 if desc0 is None else keypoints0.shape[0],
            num_keypoints1=0 if desc1 is None else keypoints1.shape[0],
            num_raw_matches=0,
        )
    matcher_keypoints0 = _pycolmap_feature_keypoints(pycolmap, keypoints0)
    matcher_keypoints1 = _pycolmap_feature_keypoints(pycolmap, keypoints1)
    matcher_desc0 = _pycolmap_feature_descriptors(pycolmap, desc0)
    matcher_desc1 = _pycolmap_feature_descriptors(pycolmap, desc1)

    matching_options = pycolmap.FeatureMatchingOptions()
    matching_options.max_num_matches = int(max_matches)
    matching_options.guided_matching = False
    matching_options.skip_geometric_verification = True
    matching_options.sift.max_ratio = float(ratio)
    matching_options.sift.max_distance = 1.0
    matching_options.sift.cross_check = True
    matcher = pycolmap.FeatureMatcher.create(matching_options)
    matches = np.asarray(
        matcher.match(matcher_keypoints0, matcher_desc0, matcher_keypoints1, matcher_desc1),
        dtype=np.uint32,
    )
    if matches.ndim != 2 or matches.shape[0] < min_matches:
        return _empty_matches(
            device,
            num_keypoints0=keypoints0.shape[0],
            num_keypoints1=keypoints1.shape[0],
            num_raw_matches=0 if matches.ndim != 2 else matches.shape[0],
        )
    if matches.shape[0] > max_matches:
        matches = matches[:max_matches]

    pts0_np = np.asarray(keypoints0[matches[:, 0], :2], dtype=np.float32)
    pts1_np = np.asarray(keypoints1[matches[:, 1], :2], dtype=np.float32)
    mask = _pycolmap_ransac_mask(
        pts0_np,
        pts1_np,
        reproj_threshold=reproj_threshold,
        min_matches=min_matches,
        ransac_model=ransac_model,
    )
    if mask is None or int(mask.sum()) < min_matches:
        return _with_match_stats(
            _empty_matches(device),
            num_keypoints0=keypoints0.shape[0],
            num_keypoints1=keypoints1.shape[0],
            num_raw_matches=matches.shape[0],
            num_inliers=0 if mask is None else int(mask.sum()),
            device=device,
        )

    pts0 = torch.from_numpy(pts0_np[mask]).to(device=device, dtype=torch.float32)
    pts1 = torch.from_numpy(pts1_np[mask]).to(device=device, dtype=torch.float32)
    confidence = torch.ones(pts0.shape[0], dtype=torch.float32, device=device)
    return _with_match_stats(
        {"mkpts0": pts0, "mkpts1": pts1, "confidence": confidence},
        num_keypoints0=keypoints0.shape[0],
        num_keypoints1=keypoints1.shape[0],
        num_raw_matches=matches.shape[0],
        num_inliers=int(mask.sum()),
        device=device,
    )


def ransac_filter_matches(
    mkpts0: torch.Tensor,
    mkpts1: torch.Tensor,
    *,
    confidence: Optional[torch.Tensor] = None,
    reproj_threshold: float = 5.0,
    min_matches: int = 4,
    ransac_model: str = "homography",
) -> Dict[str, torch.Tensor]:
    """Keep only matches that agree with a robust geometric model."""
    device = mkpts0.device
    if mkpts0.shape[0] < min_matches or mkpts1.shape[0] < min_matches:
        return _empty_matches(device)

    pts0_np = mkpts0.detach().cpu().numpy().astype(np.float32)
    pts1_np = mkpts1.detach().cpu().numpy().astype(np.float32)
    mask = _ransac_mask(
        pts0_np,
        pts1_np,
        reproj_threshold=reproj_threshold,
        min_matches=min_matches,
        ransac_model=ransac_model,
    )
    if mask is None:
        return _empty_matches(device)
    keep = torch.from_numpy(mask.reshape(-1).astype(bool)).to(device=device)
    if int(keep.sum().detach().cpu()) < min_matches:
        return _empty_matches(device)
    if confidence is None:
        confidence = torch.ones(mkpts0.shape[0], dtype=torch.float32, device=device)
    confidence = confidence.to(device=device, dtype=torch.float32)
    return {
        "mkpts0": mkpts0[keep].to(dtype=torch.float32),
        "mkpts1": mkpts1[keep].to(dtype=torch.float32),
        "confidence": confidence[keep],
        "num_keypoints0": torch.tensor(int(mkpts0.shape[0]), device=device),
        "num_keypoints1": torch.tensor(int(mkpts1.shape[0]), device=device),
        "num_raw_matches": torch.tensor(int(mkpts0.shape[0]), device=device),
        "num_inliers": torch.tensor(int(keep.sum().detach().cpu()), device=device),
    }


def _dinov2_embed_dim_from_state_dict(state_dict) -> int:
    for key, tensor in state_dict.items():
        if key.endswith("patch_embed.proj.weight") and tensor.ndim == 4:
            return int(tensor.shape[0])
    raise ValueError("Cannot infer DINOv2 embed_dim from state dict")


def _load_romatch_dinov2_vitl_weights(map_location, checkpoint_path: str = ""):
    """RoMa uses ViT-L/14 (1024-dim). Do not feed vits14 (384-dim) weights here."""
    if checkpoint_path:
        checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
        if isinstance(checkpoint, dict):
            for key in ("state_dict", "model", "teacher", "student"):
                if key in checkpoint and isinstance(checkpoint[key], dict):
                    checkpoint = checkpoint[key]
                    break
        weights = checkpoint
        source = checkpoint_path
    else:
        weights = torch.hub.load_state_dict_from_url(
            DINOV2_VITL14_URL,
            map_location=map_location,
            file_name="dinov2_vitl14_pretrain_romatch.pth",
        )
        source = DINOV2_VITL14_URL
    embed_dim = _dinov2_embed_dim_from_state_dict(weights)
    if embed_dim != 1024:
        raise RuntimeError(
            "RoMa matcher needs DINOv2 ViT-L/14 weights (embed_dim=1024), "
            f"but the loaded file has embed_dim={embed_dim} from {source}. "
            "Use dinov2_vitl14_pretrain.pth via --dinov2_vitl_checkpoint, not vits14."
        )
    print(f"BridgeView: RoMa DINO encoder ViT-L/14 from {source}")
    return weights


def _load_roma_matcher_weights(map_location, weights_path: str = ""):
    if not weights_path:
        return None
    path = Path(weights_path)
    if not path.is_file():
        raise FileNotFoundError(f"roma_weights not found: {weights_path}")
    print(f"BridgeView: RoMa matcher weights from {path}")
    return torch.load(path, map_location=map_location, weights_only=False)


def _get_roma_model(
    device: torch.device,
    *,
    roma_weights_path: str = "",
    dinov2_vitl_checkpoint: str = "",
):
    sample_mode = (
        _resolve_matcher_kwarg("roma_sample_mode", "")
        or "threshold_balanced"
    )
    key = f"{device}|{roma_weights_path}|{dinov2_vitl_checkpoint}|{sample_mode}"
    if key not in _ROMA_MODELS:
        try:
            from romatch import roma_outdoor
        except ImportError as exc:
            raise ImportError("matcher_backend='roma' requires RoMa. Install with `pip install romatch`.") from exc
        print(
            "BridgeView: loading RoMa full (DINOv2 ViT-L/14, embed_dim=1024). "
            "For lighter matching use --matcher_backend tiny_roma or pycolmap."
        )
        roma_weights = _load_roma_matcher_weights(device, roma_weights_path)
        dinov2_weights = _load_romatch_dinov2_vitl_weights(device, dinov2_vitl_checkpoint)
        # Full RoMa defaults to fused local_corr (separate CUDA ext). Disable unless installed:
        #   pip install "romatch[fused-local-corr]"  OR  build local_corr from RoMa repo.
        use_custom_corr = False
        try:
            import local_corr  # noqa: F401
            use_custom_corr = True
            print("BridgeView: local_corr found; enabling RoMa fused correlation (faster).")
        except ImportError:
            print(
                "BridgeView: local_corr not installed; RoMa runs with use_custom_corr=False "
                "(PyTorch fallback, slower but no extra build). "
                "For speed: pip install \"romatch[fused-local-corr]\"."
            )
        model = roma_outdoor(
            device=device,
            weights=roma_weights,
            dinov2_weights=dinov2_weights,
            use_custom_corr=use_custom_corr,
        )
        model.sample_mode = sample_mode
        bind_roma_safe_sample(model)
        if "balanced" in sample_mode:
            _patch_dkm_kde_chunked()
            print("BridgeView: RoMa sample() uses kde_gaussian_density_chunked (balanced mode).")
        else:
            print("BridgeView: RoMa sample() skips KDE (threshold mode).")
        model.eval()
        _ROMA_MODELS[key] = model
    return _ROMA_MODELS[key]


def _build_local_xfeat_net(xfeat_repo_dir: str, xfeat_weights_path: str, top_k: int = 4096):
    repo = Path(xfeat_repo_dir)
    if not repo.is_dir():
        raise FileNotFoundError(
            f"XFeat repo not found: {xfeat_repo_dir}. "
            "On a machine with internet: git clone https://github.com/verlab/accelerated_features "
            f"then copy the folder to {xfeat_repo_dir}"
        )
    weights_path = Path(xfeat_weights_path)
    if not weights_path.is_file():
        raise FileNotFoundError(
            f"XFeat weights not found: {xfeat_weights_path}. "
            f"Download {XFEAT_WEIGHTS_URL} on another machine and copy it there."
        )
    repo_str = str(repo.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    from modules.xfeat import XFeat

    weights = torch.load(weights_path, map_location="cpu", weights_only=False)
    return XFeat(weights, top_k=top_k).net


def _load_tiny_roma_matcher_weights(map_location, weights_path: str = ""):
    if weights_path and Path(weights_path).is_file():
        print(f"BridgeView: Tiny-RoMa weights from {weights_path}")
        return torch.load(weights_path, map_location=map_location, weights_only=False)
    print(f"BridgeView: downloading Tiny-RoMa weights from {TINY_ROMA_V1_URL}")
    return torch.hub.load_state_dict_from_url(TINY_ROMA_V1_URL, map_location=map_location)


def _get_tiny_roma_model(
    device: torch.device,
    *,
    tiny_roma_weights_path: str = "",
    xfeat_weights_path: str = "",
    xfeat_repo_dir: str = "",
):
    key = f"{device}|{tiny_roma_weights_path}|{xfeat_weights_path}|{xfeat_repo_dir}"
    if key not in _TINY_ROMA_MODELS:
        try:
            from romatch import tiny_roma_v1_outdoor
        except ImportError as exc:
            raise ImportError(
                "matcher_backend='tiny_roma' requires romatch. Install with `pip install romatch`."
            ) from exc
        print("BridgeView: loading Tiny-RoMa + XFeat (no DINOv2 ViT-L).")
        matcher_weights = _load_tiny_roma_matcher_weights(device, tiny_roma_weights_path)
        if xfeat_repo_dir and xfeat_weights_path:
            xfeat_net = _build_local_xfeat_net(xfeat_repo_dir, xfeat_weights_path)
            model = tiny_roma_v1_outdoor(device=device, weights=matcher_weights, xfeat=xfeat_net)
        else:
            try:
                model = tiny_roma_v1_outdoor(device=device, weights=matcher_weights)
            except (RuntimeError, OSError, TimeoutError) as exc:
                raise RuntimeError(
                    "Tiny-RoMa needs XFeat from GitHub (torch.hub), but this machine cannot reach github.com. "
                    "Offline fix: (1) git clone https://github.com/verlab/accelerated_features to "
                    "third_party/accelerated_features, (2) copy xfeat.pt into checkpoints/, "
                    "(3) pass --xfeat_repo and --xfeat_weights. "
                    "Or use --matcher_backend pycolmap (no extra weights)."
                ) from exc
        model.eval()
        _TINY_ROMA_MODELS[key] = model
    return _TINY_ROMA_MODELS[key]


def _get_loftr_matcher(device: torch.device):
    key = str(device)
    if key not in _LOFTR_MATCHERS:
        try:
            from utils.matcher_utils import LoFTRMatcher
        except ImportError as exc:
            raise ImportError(
                "matcher_backend='loftr' requires kornia. Install with `pip install kornia`."
            ) from exc
        print("BridgeView: loading Kornia LoFTR outdoor (no DINOv2 ViT-L).")
        matcher = LoFTRMatcher(pretrained="outdoor").to(device).eval()
        _LOFTR_MATCHERS[key] = matcher
    return _LOFTR_MATCHERS[key]


def _image_to_bchw(image, device: torch.device) -> torch.Tensor:
    if not isinstance(image, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor image, got {type(image)}")
    tensor = image.detach().to(device=device, dtype=torch.float32)
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    if tensor.shape[1] == 1:
        tensor = tensor.repeat(1, 3, 1, 1)
    elif tensor.shape[1] > 3:
        tensor = tensor[:, :3]
    return tensor


def _romatch_dense_match(
    model,
    image0,
    image1,
    *,
    reproj_threshold: float,
    max_matches: int,
    min_matches: int,
    ransac_model: str,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    image0_pil = _as_rgb_pil(image0)
    image1_pil = _as_rgb_pil(image1)
    width0, height0 = image0_pil.size
    width1, height1 = image1_pil.size
    sample_cap = resolve_roma_sample_cap(
        max_matches,
        height0=height0,
        width0=width0,
        height1=height1,
        width1=width1,
        pixel_fraction=float(
            _resolve_matcher_kwarg("roma_sample_pixel_fraction", "") or 0.8
        ),
        hard_max=int(_resolve_matcher_kwarg("roma_sample_hard_max", "") or 0),
    )
    match_kwargs = {}
    if "device" in inspect.signature(model.match).parameters:
        match_kwargs["device"] = device
    with torch.no_grad():
        warp, certainty = model.match(image0_pil, image1_pil, **match_kwargs)
        if float(certainty.sum().detach().cpu()) <= 0.0:
            return _empty_matches(
                device,
                num_keypoints0=height0 * width0,
                num_keypoints1=height1 * width1,
                num_raw_matches=0,
            )
        matches, confidence = roma_balanced_sample(model, warp, certainty, sample_cap)
        points0, points1 = model.to_pixel_coordinates(matches, height0, width0, height1, width1)
    if points0.shape[0] < min_matches:
        return _empty_matches(
            device,
            num_keypoints0=height0 * width0,
            num_keypoints1=height1 * width1,
            num_raw_matches=points0.shape[0],
        )
    points0 = points0.to(device=device, dtype=torch.float32)
    points1 = points1.to(device=device, dtype=torch.float32)
    confidence = confidence.to(device=device, dtype=torch.float32)

    if ransac_model == "none":
        return _with_match_stats(
            {"mkpts0": points0, "mkpts1": points1, "confidence": confidence},
            num_keypoints0=height0 * width0,
            num_keypoints1=height1 * width1,
            num_raw_matches=points0.shape[0],
            num_inliers=points0.shape[0],
            device=device,
        )
    filtered = ransac_filter_matches(
        points0,
        points1,
        confidence=confidence,
        reproj_threshold=reproj_threshold,
        min_matches=min_matches,
        ransac_model=ransac_model,
    )
    return _with_match_stats(
        filtered,
        num_keypoints0=height0 * width0,
        num_keypoints1=height1 * width1,
        num_raw_matches=points0.shape[0],
        num_inliers=int(filtered["mkpts0"].shape[0]),
        device=device,
    )


def _roma_match_images(
    image0,
    image1,
    *,
    reproj_threshold: float,
    max_matches: int,
    min_matches: int,
    ransac_model: str,
    device: torch.device,
    roma_weights_path: str = "",
    dinov2_vitl_checkpoint: str = "",
) -> Dict[str, torch.Tensor]:
    return _romatch_dense_match(
        _get_roma_model(
            device,
            roma_weights_path=roma_weights_path,
            dinov2_vitl_checkpoint=dinov2_vitl_checkpoint,
        ),
        image0,
        image1,
        reproj_threshold=reproj_threshold,
        max_matches=max_matches,
        min_matches=min_matches,
        ransac_model=ransac_model,
        device=device,
    )


def _import_romav2_class(romav2_src: str = ""):
    try:
        from romav2 import RoMaV2

        return RoMaV2
    except ImportError:
        src = romav2_src or _DEFAULT_ROMAV2_SRC
        src_path = Path(src)
        if src_path.is_dir() and str(src_path) not in sys.path:
            sys.path.insert(0, str(src_path))
        from romav2 import RoMaV2

        return RoMaV2


def _get_romav2_model(device: torch.device, *, setting: str = "scannet1500"):
    if not romav2_enabled():
        raise RuntimeError(
            "RoMaV2 is disabled. Use --matcher_backend roma (RoMa v1), or set BRIDGEVIEW_ALLOW_ROMAV2=1 "
            "after installing romav2 with RoMaV2 class."
        )
    key = f"{device}|{setting}"
    if key not in _ROMAV2_MODELS:
        from utils.local_dinov3_hub import configure_dinov3_local_hub

        configure_dinov3_local_hub(
            local_repo=_resolve_matcher_kwarg("dinov3_local_repo", ""),
            local_zip=_resolve_matcher_kwarg("dinov3_local_zip", ""),
            extract_dir=_resolve_matcher_kwarg("dinov3_extract_dir", ""),
            verbose=False,
        )
        ensure_romav2_matmul_precision()
        romav2_cls = _import_romav2_class(_resolve_matcher_kwarg("romav2_src", ""))
        model = romav2_cls()
        model.apply_setting(setting)
        model.eval()
        _ROMAV2_MODELS[key] = model
    return _ROMAV2_MODELS[key]


def _romav2_match_images(
    image0,
    image1,
    *,
    view0: Optional[Dict] = None,
    view1: Optional[Dict] = None,
    image_hw0: Optional[Tuple[int, int]] = None,
    image_hw1: Optional[Tuple[int, int]] = None,
    reproj_threshold: float,
    max_matches: int,
    min_matches: int,
    ransac_model: str,
    device: torch.device,
    romav2_setting: str = "scannet1500",
) -> Dict[str, torch.Tensor]:
    """RoMaV2 dense match + sample; default ransac_model=essential uses view intrinsics."""
    from utils.geometry_utils import essential_ransac_filter_matches

    image0_pil = _as_rgb_pil(image0)
    image1_pil = _as_rgb_pil(image1)
    width0, height0 = image0_pil.size
    width1, height1 = image1_pil.size
    if image_hw0 is None:
        image_hw0 = (height0, width0)
    if image_hw1 is None:
        image_hw1 = (height1, width1)

    setting = _resolve_matcher_kwarg("romav2_setting", romav2_setting) or "scannet1500"
    model = _get_romav2_model(device, setting=setting)
    sample_cap = resolve_roma_sample_cap(
        max_matches,
        height0=height0,
        width0=width0,
        height1=height1,
        width1=width1,
        pixel_fraction=float(
            _resolve_matcher_kwarg("roma_sample_pixel_fraction", "") or 0.8
        ),
        hard_max=int(_resolve_matcher_kwarg("roma_sample_hard_max", "") or 0),
    )
    with torch.no_grad():
        preds = model.match(image0_pil, image1_pil)
        matches, overlaps, _, _ = model.sample(preds, sample_cap)

    points0, points1 = model.to_pixel_coordinates(
        matches,
        int(image_hw0[0]),
        int(image_hw0[1]),
        int(image_hw1[0]),
        int(image_hw1[1]),
    )
    num_raw = int(points0.shape[0])
    if num_raw < min_matches:
        return _empty_matches(
            device,
            num_keypoints0=height0 * width0,
            num_keypoints1=height1 * width1,
            num_raw_matches=num_raw,
        )

    points0 = points0.to(device=device, dtype=torch.float32)
    points1 = points1.to(device=device, dtype=torch.float32)
    confidence = overlaps.to(device=device, dtype=torch.float32).clamp_min(1e-6)
    if confidence.numel() != points0.shape[0]:
        confidence = torch.ones(points0.shape[0], dtype=torch.float32, device=device)

    if ransac_model == "none":
        return _with_match_stats(
            {"mkpts0": points0, "mkpts1": points1, "confidence": confidence},
            num_keypoints0=height0 * width0,
            num_keypoints1=height1 * width1,
            num_raw_matches=num_raw,
            num_inliers=num_raw,
            device=device,
        )

    if ransac_model == "essential":
        if view0 is None or view1 is None:
            raise ValueError("matcher_backend='romav2' with ransac_model='essential' requires view0 and view1.")
        filtered = essential_ransac_filter_matches(
            points0,
            points1,
            view0,
            view1,
            image_hw0,
            image_hw1,
            confidence=confidence,
            norm_threshold_px=float(reproj_threshold),
            min_matches=min_matches,
        )
        num_inliers = int(filtered["mkpts0"].shape[0])
        return _with_match_stats(
            filtered,
            num_keypoints0=height0 * width0,
            num_keypoints1=height1 * width1,
            num_raw_matches=num_raw,
            num_inliers=num_inliers,
            device=device,
        )

    filtered = ransac_filter_matches(
        points0,
        points1,
        confidence=confidence,
        reproj_threshold=reproj_threshold,
        min_matches=min_matches,
        ransac_model=ransac_model,
    )
    return _with_match_stats(
        filtered,
        num_keypoints0=height0 * width0,
        num_keypoints1=height1 * width1,
        num_raw_matches=num_raw,
        num_inliers=int(filtered["mkpts0"].shape[0]),
        device=device,
    )


def _tiny_roma_match_images(
    image0,
    image1,
    *,
    reproj_threshold: float,
    max_matches: int,
    min_matches: int,
    ransac_model: str,
    device: torch.device,
    tiny_roma_weights_path: str = "",
    xfeat_weights_path: str = "",
    xfeat_repo_dir: str = "",
) -> Dict[str, torch.Tensor]:
    return _romatch_dense_match(
        _get_tiny_roma_model(
            device,
            tiny_roma_weights_path=tiny_roma_weights_path,
            xfeat_weights_path=xfeat_weights_path,
            xfeat_repo_dir=xfeat_repo_dir,
        ),
        image0,
        image1,
        reproj_threshold=reproj_threshold,
        max_matches=max_matches,
        min_matches=min_matches,
        ransac_model=ransac_model,
        device=device,
    )


def _loftr_match_images(
    image0,
    image1,
    *,
    reproj_threshold: float,
    max_matches: int,
    min_matches: int,
    ransac_model: str,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    matcher = _get_loftr_matcher(device)
    batch0 = _image_to_bchw(image0, device)
    batch1 = _image_to_bchw(image1, device)
    height0, width0 = batch0.shape[-2:]
    height1, width1 = batch1.shape[-2:]
    with torch.no_grad():
        out = matcher(batch0, batch1)
    points0 = out["mkpts0"]
    points1 = out["mkpts1"]
    confidence = out.get("confidence", torch.ones(points0.shape[0], device=device))
    if points0.shape[0] > max_matches:
        order = torch.argsort(confidence, descending=True)[:max_matches]
        points0 = points0[order]
        points1 = points1[order]
        confidence = confidence[order]
    if points0.shape[0] < min_matches:
        return _empty_matches(
            device,
            num_keypoints0=height0 * width0,
            num_keypoints1=height1 * width1,
            num_raw_matches=points0.shape[0],
        )
    if ransac_model == "none":
        return _with_match_stats(
            {"mkpts0": points0, "mkpts1": points1, "confidence": confidence},
            num_keypoints0=height0 * width0,
            num_keypoints1=height1 * width1,
            num_raw_matches=points0.shape[0],
            num_inliers=points0.shape[0],
            device=device,
        )
    filtered = ransac_filter_matches(
        points0,
        points1,
        confidence=confidence,
        reproj_threshold=reproj_threshold,
        min_matches=min_matches,
        ransac_model=ransac_model,
    )
    return _with_match_stats(
        filtered,
        num_keypoints0=height0 * width0,
        num_keypoints1=height1 * width1,
        num_raw_matches=points0.shape[0],
        num_inliers=int(filtered["mkpts0"].shape[0]),
        device=device,
    )


def sift_match_images(
    image0,
    image1,
    *,
    ratio: float = 0.75,
    reproj_threshold: float = 5.0,
    max_matches: int = 8000,
    min_matches: int = 8,
    ransac_model: str = "fundamental",
    matcher_backend: str = "pycolmap",
    device: torch.device = torch.device("cpu"),
    tiny_roma_weights_path: str = "",
    xfeat_weights_path: str = "",
    xfeat_repo_dir: str = "",
    roma_weights_path: str = "",
    dinov2_vitl_checkpoint: str = "",
    view0: Optional[Dict] = None,
    view1: Optional[Dict] = None,
    image_hw0: Optional[Tuple[int, int]] = None,
    image_hw1: Optional[Tuple[int, int]] = None,
    romav2_setting: str = "scannet1500",
) -> Dict[str, torch.Tensor]:
    """Extract correspondences and keep the geometrically consistent subset."""
    matcher_backend, ransac_model = resolve_matcher_backend(
        matcher_backend,
        ransac_model=ransac_model,
    )
    tiny_roma_weights_path = _resolve_matcher_kwarg("tiny_roma_weights_path", tiny_roma_weights_path)
    xfeat_weights_path = _resolve_matcher_kwarg("xfeat_weights_path", xfeat_weights_path)
    xfeat_repo_dir = _resolve_matcher_kwarg("xfeat_repo_dir", xfeat_repo_dir)
    roma_weights_path = _resolve_matcher_kwarg("roma_weights_path", roma_weights_path)
    dinov2_vitl_checkpoint = _resolve_matcher_kwarg("dinov2_vitl_checkpoint", dinov2_vitl_checkpoint)
    if matcher_backend not in MATCHER_BACKENDS:
        raise ValueError(f"Unsupported matcher backend: {matcher_backend}. Choose from {MATCHER_BACKENDS}.")
    if matcher_backend == "roma":
        return _roma_match_images(
            image0,
            image1,
            reproj_threshold=reproj_threshold,
            max_matches=max_matches,
            min_matches=min_matches,
            ransac_model=ransac_model,
            device=device,
            roma_weights_path=roma_weights_path,
            dinov2_vitl_checkpoint=dinov2_vitl_checkpoint,
        )
    if matcher_backend == "romav2":
        return _romav2_match_images(
            image0,
            image1,
            view0=view0,
            view1=view1,
            image_hw0=image_hw0,
            image_hw1=image_hw1,
            reproj_threshold=reproj_threshold,
            max_matches=max_matches,
            min_matches=min_matches,
            ransac_model=ransac_model,
            device=device,
            romav2_setting=romav2_setting,
        )
    if matcher_backend == "tiny_roma":
        return _tiny_roma_match_images(
            image0,
            image1,
            reproj_threshold=reproj_threshold,
            max_matches=max_matches,
            min_matches=min_matches,
            ransac_model=ransac_model,
            device=device,
            tiny_roma_weights_path=tiny_roma_weights_path,
            xfeat_weights_path=xfeat_weights_path,
            xfeat_repo_dir=xfeat_repo_dir,
        )
    if matcher_backend == "loftr":
        return _loftr_match_images(
            image0,
            image1,
            reproj_threshold=reproj_threshold,
            max_matches=max_matches,
            min_matches=min_matches,
            ransac_model=ransac_model,
            device=device,
        )
    if matcher_backend in ("pycolmap", "auto"):
        try:
            return _pycolmap_match_images(
                image0,
                image1,
                ratio=ratio,
                reproj_threshold=reproj_threshold,
                max_matches=max_matches,
                min_matches=min_matches,
                ransac_model=ransac_model,
                device=device,
            )
        except ImportError:
            if matcher_backend == "pycolmap":
                raise ImportError("matcher_backend='pycolmap' requires pycolmap. Install pycolmap or pass --matcher_backend opencv/auto.")
        except Exception:
            if matcher_backend == "pycolmap":
                raise

    import cv2

    gray0 = _as_uint8_gray(image0)
    gray1 = _as_uint8_gray(image1)
    sift = cv2.SIFT_create(nfeatures=max(max_matches * 2, 2048), contrastThreshold=0.01)
    keypoints0, desc0 = sift.detectAndCompute(gray0, None)
    keypoints1, desc1 = sift.detectAndCompute(gray1, None)
    if desc0 is None or desc1 is None or len(keypoints0) < min_matches or len(keypoints1) < min_matches:
        return _empty_matches(device)

    desc0 = _rootsift(desc0)
    desc1 = _rootsift(desc1)
    good = _mutual_ratio_matches(desc0, desc1, ratio)
    if len(good) < min_matches:
        return _empty_matches(device)
    good = sorted(good, key=lambda match: match.distance)[:max_matches]
    pts0 = torch.tensor([keypoints0[match.queryIdx].pt for match in good], dtype=torch.float32, device=device)
    pts1 = torch.tensor([keypoints1[match.trainIdx].pt for match in good], dtype=torch.float32, device=device)
    distances = torch.tensor([match.distance for match in good], dtype=torch.float32, device=device)
    confidence = 1.0 / (distances + 1e-6)
    confidence = confidence / confidence.max().clamp_min(1e-6)
    return ransac_filter_matches(
        pts0,
        pts1,
        confidence=confidence,
        reproj_threshold=reproj_threshold,
        min_matches=min_matches,
        ransac_model=ransac_model,
    )


class SiftMatchCache:
    """Small disk cache for expensive CPU SIFT matching."""

    def __init__(self, cache_dir: str = ""):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _path(
        self,
        scene_name: str,
        image_id0: str,
        image_id1: str,
        *,
        ratio: float,
        reproj_threshold: float,
        max_matches: int,
        min_matches: int,
        matcher_backend: str,
        ransac_model: str,
    ) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        setting_tag = _resolve_matcher_kwarg("romav2_setting", "") if matcher_backend == "romav2" else ""
        sampling_tag = ""
        if matcher_backend in {"roma", "romav2"}:
            sample_mode = (
                _resolve_matcher_kwarg("roma_sample_mode", "")
                or "threshold_balanced"
            )
            hard_max = int(
                _resolve_matcher_kwarg("roma_sample_hard_max", "") or 0
            )
            if sample_mode != "threshold_balanced":
                sampling_tag += f"_sample{sample_mode}"
            if hard_max > 0:
                sampling_tag += f"_hard{hard_max}"
        suffix = (
            f"{matcher_backend}_{setting_tag}_ratio{ratio:.3f}_thr{reproj_threshold:.2f}_"
            f"max{max_matches}_min{min_matches}_{ransac_model}{sampling_tag}"
        ).replace(".", "p")
        return self.cache_dir / scene_name / f"{image_id0}__{image_id1}__{suffix}.pt"

    def has_entry(
        self,
        scene_name: str,
        image_id0: str,
        image_id1: str,
        *,
        ratio: float,
        reproj_threshold: float,
        max_matches: int,
        min_matches: int,
        matcher_backend: str,
        ransac_model: str,
    ) -> bool:
        cache_path = self._path(
            scene_name,
            image_id0,
            image_id1,
            ratio=ratio,
            reproj_threshold=reproj_threshold,
            max_matches=max_matches,
            min_matches=min_matches,
            matcher_backend=matcher_backend,
            ransac_model=ransac_model,
        )
        return cache_path is not None and cache_path.exists()

    def get_or_compute(
        self,
        scene_name: str,
        image_id0: str,
        image_id1: str,
        image0,
        image1,
        *,
        ratio: float,
        reproj_threshold: float,
        max_matches: int,
        min_matches: int,
        device: torch.device,
        ransac_model: str = "fundamental",
        matcher_backend: str = "pycolmap",
        view0: Optional[Dict] = None,
        view1: Optional[Dict] = None,
        image_hw0: Optional[Tuple[int, int]] = None,
        image_hw1: Optional[Tuple[int, int]] = None,
        romav2_setting: str = "scannet1500",
    ) -> Dict[str, torch.Tensor]:
        matcher_backend, ransac_model = resolve_matcher_backend(
            matcher_backend,
            ransac_model=ransac_model,
        )
        cache_path = self._path(
            scene_name,
            image_id0,
            image_id1,
            ratio=ratio,
            reproj_threshold=reproj_threshold,
            max_matches=max_matches,
            min_matches=min_matches,
            matcher_backend=matcher_backend,
            ransac_model=ransac_model,
        )
        if cache_path is not None and cache_path.exists():
            try:
                cached = torch.load(cache_path, map_location=device)
                return {key: value.to(device) if torch.is_tensor(value) else value for key, value in cached.items()}
            except (RuntimeError, EOFError, OSError) as exc:
                print(f"BridgeView: removing corrupt match cache {cache_path}: {exc}", flush=True)
                try:
                    cache_path.unlink()
                except FileNotFoundError:
                    pass
                except OSError:
                    if image0 is None or image1 is None:
                        raise RuntimeError(
                            f"Match cache is corrupt and could not be removed: {cache_path}"
                        ) from exc
        if image0 is None or image1 is None:
            raise ValueError(
                "SiftMatchCache miss requires raw images; enable --dataset_minimal_load only when cache is warm."
            )
        matches = sift_match_images(
            image0,
            image1,
            ratio=ratio,
            reproj_threshold=reproj_threshold,
            max_matches=max_matches,
            min_matches=min_matches,
            ransac_model=ransac_model,
            matcher_backend=matcher_backend,
            device=device,
            view0=view0,
            view1=view1,
            image_hw0=image_hw0,
            image_hw1=image_hw1,
            romav2_setting=romav2_setting,
        )
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {key: value.detach().cpu() for key, value in matches.items()}
            tmp_path = cache_path.with_suffix(f"{cache_path.suffix}.{os.getpid()}.tmp")
            torch.save(payload, tmp_path)
            try:
                tmp_path.replace(cache_path)
            except OSError:
                if not cache_path.exists():
                    raise
        return matches


_INSTALLED_DKM_KDE_SOURCE = """
# Patched by BridgeView utils/sift_matching.py (patch_installed_dkm_kde)
import numpy as np
import torch


def kde(x, std=0.1, device=None, chunk_size=4096, auto_cpu_threshold=131072):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x)
    n = int(x.shape[0])
    if n > int(auto_cpu_threshold) and device.type == "cuda":
        density = kde(
            x, std=std, device=torch.device("cpu"), chunk_size=chunk_size, auto_cpu_threshold=0
        )
        return density.to(device)
    x = x.to(device=device, dtype=torch.float32)
    if n == 0:
        return torch.zeros(0, device=x.device, dtype=torch.float32)
    inv_two_std2 = 1.0 / (2.0 * float(std) ** 2)
    density = torch.zeros(n, device=x.device, dtype=torch.float32)
    for i in range(0, n, chunk_size):
        end_i = min(i + chunk_size, n)
        xi = x[i:end_i]
        row_sum = torch.zeros(end_i - i, device=x.device, dtype=torch.float32)
        for j in range(0, n, chunk_size):
            end_j = min(j + chunk_size, n)
            dist = torch.cdist(xi, x[j:end_j])
            row_sum += (-(dist**2) * inv_two_std2).exp().sum(dim=1)
        density[i:end_i] = row_sum
    return density
""".lstrip()


def find_installed_dkm_kde_path() -> Path:
    spec = importlib.util.find_spec("dkm.utils.kde")
    if spec is None or not spec.origin:
        raise RuntimeError("Could not find installed dkm.utils.kde. Is romatch/dkm installed?")
    return Path(spec.origin)


def patch_installed_dkm_kde(*, dry_run: bool = False) -> Path:
    """Overwrite site-packages ``dkm.utils.kde`` with chunked KDE (optional)."""
    target = find_installed_dkm_kde_path()
    print(f"dkm.utils.kde path: {target}")
    if dry_run:
        return target
    backup = target.with_suffix(target.suffix + ".bak_bridgeview")
    if not backup.exists():
        backup.write_text(target.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"Backup written: {backup}")
    target.write_text(_INSTALLED_DKM_KDE_SOURCE, encoding="utf-8")
    print("Patched successfully. Restart Python or re-import dkm to load.")
    return target


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Patch installed dkm.utils.kde (BridgeView utils/sift_matching.py).")
    parser.add_argument("--dry-run", action="store_true", help="Print target path only.")
    args = parser.parse_args()
    patch_installed_dkm_kde(dry_run=args.dry_run)
