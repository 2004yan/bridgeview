"""Shared DINO correspondence feature readout config."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class FeatureReadoutConfig:
    alignment: str = "point_patch"
    patch_size: int = 14
    window_size: int = 4
    token_radius: int = 1
    local_upsample_size: int = 42
    pool: str = "mean"
    feat_blending_coef: float = 0.5
    point_patch_backend: str = "dense"
    instance_point_patch_backend: str = "dense"
    instance_point_patch_fallback: str = "none"

    @staticmethod
    def from_namespace(args: Any) -> "FeatureReadoutConfig":
        alignment = str(getattr(args, "feature_alignment", "point_patch"))
        raw_window = getattr(args, "patch_window_size", None)
        if raw_window is None:
            window_size = 1 if alignment == "instance_point_patch" else 4
        else:
            window_size = int(raw_window)

        patch_size = int(getattr(args, "patch_size", 14))
        token_radius = int(getattr(args, "patch_token_radius", 1))
        local_upsample_size = getattr(args, "patch_local_size", None)
        if local_upsample_size is None:
            local_upsample_size = (2 * token_radius + 1) * patch_size
        else:
            local_upsample_size = int(local_upsample_size)

        return FeatureReadoutConfig(
            alignment=alignment,
            patch_size=patch_size,
            window_size=window_size,
            token_radius=token_radius,
            local_upsample_size=local_upsample_size,
            pool=str(getattr(args, "patch_pool", "mean")),
            feat_blending_coef=float(getattr(args, "feat_blending_coef", 0.5)),
            point_patch_backend=str(
                getattr(args, "point_patch_backend", "dense")
            ),
            instance_point_patch_backend=str(
                getattr(args, "instance_point_patch_backend", "dense")
            ),
            instance_point_patch_fallback=str(
                getattr(args, "instance_point_patch_fallback", "none")
            ),
        )

    def to_readout_kwargs(self, *, center_features: bool = True) -> Dict[str, Any]:
        out = asdict(self)
        out["center_features"] = center_features
        return out


def add_feature_readout_args(parser) -> None:
    parser.add_argument(
        "--feature_alignment",
        default="point_patch",
        choices=["point_patch", "instance_point_patch", "3dce", "coarse"],
        type=str,
        help=(
            "point_patch: BridgeView bicubic pixel-grid readout; use --patch_window_size 1 for single-point "
            "continuous readout. 3dce: strict 3DCorrEnhance/DINO-Tracker patch-center grid_sample. "
            "instance_point_patch: SnD mask-aware upsample + instance blending, then point_patch readout. "
            "coarse: token-grid bilinear baseline."
        ),
    )
    parser.add_argument(
        "--teacher_feature_alignment",
        default="",
        choices=["", "point_patch", "instance_point_patch", "3dce", "coarse"],
        type=str,
        help=(
            "Optional teacher-only readout alignment for teacher_stopgrad losses. "
            "Leave empty to reuse --feature_alignment. This supports asymmetric setups "
            "such as student point_patch + teacher instance_point_patch."
        ),
    )
    parser.add_argument("--patch_size", default=14, type=int)
    parser.add_argument(
        "--patch_window_size",
        default=None,
        type=int,
        help=(
            "Sub-pixel readout window side in pixels on the patch-aligned grid. "
            "Default: 1 for instance_point_patch, 4 for point_patch. "
            "With SnD instance preprocessing, instance_point_patch usually does not need >1."
        ),
    )
    parser.add_argument(
        "--patch_local_size",
        default=None,
        type=int,
        help="Legacy local upsample size; default (2*token_radius+1)*patch_size.",
    )
    parser.add_argument(
        "--patch_token_radius",
        default=1,
        type=int,
        help="Token neighborhood radius (1 => 3x3 tokens).",
    )
    parser.add_argument(
        "--patch_pool",
        default="mean",
        choices=["mean", "max"],
        type=str,
        help="Pooling over the point_patch local window. With --patch_window_size 1 this is a no-op.",
    )
    parser.add_argument(
        "--feat_blending_coef",
        default=0.5,
        type=float,
        help=(
            "SnD-style instance blending for instance_point_patch: "
            "alpha*feat + (1-alpha)*instance_mean on the pixel feature map. "
            "Set 1.0 to disable blending (mask-aware upsample only)."
        ),
    )
    parser.add_argument(
        "--instance_point_patch_fallback",
        default="none",
        choices=("none", "point_patch"),
        help=(
            "Fallback for unsupported sparse instance_point_patch queries. "
            "Use point_patch only for an explicitly audited candidate."
        ),
    )


def add_romav2_matcher_args(parser) -> None:
    parser.add_argument(
        "--matcher_backend",
        default="roma",
        choices=["pycolmap", "opencv", "tiny_roma", "loftr", "roma", "romav2", "auto"],
        type=str,
        help="Default roma (RoMa v1). romav2 requires BRIDGEVIEW_ALLOW_ROMAV2=1.",
    )
    parser.add_argument(
        "--ransac_model",
        default="fundamental",
        choices=["essential", "fundamental", "homography", "auto", "none"],
        type=str,
        help="fundamental for RoMa v1; essential requires romav2 + BRIDGEVIEW_ALLOW_ROMAV2=1.",
    )
    parser.add_argument(
        "--essential_norm_threshold_px",
        default=0.5,
        type=float,
        help="Normalized epipolar threshold (ScanNet-1500 / RoMaV2 style).",
    )
    parser.add_argument("--romav2_src", default="", type=str)
    parser.add_argument(
        "--romav2_setting",
        default="scannet1500",
        choices=["scannet1500", "mega1500", "precise", "fast", "turbo", "base"],
        type=str,
    )
    parser.add_argument(
        "--dinov3_local_zip",
        default="${WORK_ROOT}/Bridgeview/facebookresearch-dinov3-adc2544.zip",
        type=str,
        help="Local dinov3 zipball for RoMaV2 (extracted once; skips GitHub download).",
    )
    parser.add_argument(
        "--dinov3_local_repo",
        default="",
        type=str,
        help="Extracted dinov3 repo with hubconf.py (overrides zip if set).",
    )
    parser.add_argument(
        "--dinov3_extract_dir",
        default="",
        type=str,
        help="Where to unzip --dinov3_local_zip (default: <package root>/dinov3_adc2544_hub).",
    )
