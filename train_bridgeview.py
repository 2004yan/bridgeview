"""BridgeView training."""

import argparse
import datetime
import hashlib
import json
import math
import os
import shutil
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from datasets.scannetpp_pairs import build_pair_dataset
from utils.depth_geometry_cache import DepthGeometryCache
from utils.feature_readout import FeatureReadoutConfig, add_feature_readout_args
from utils.geom_pair_supervision import prepare_depth_supervised_matches
from utils.geometric_consistency import (
    GEOM_TEACHER_STOPGRAD_LOSS_MODES,
    compute_avg_feature_batch_loss,
)
from utils.geometry_utils import warmup_torch_linalg
from utils.misc import (
    get_rank,
    get_world_size,
    init_distributed_mode,
    is_main_process,
    save_on_master,
)
from utils.model_utils import (
    build_2d_model,
    configure_feature_adapter,
    configure_finetuning,
    enable_dense_feature_forward,
    forward_2d_model_batch,
    merged_lora_state_dict,
    resolve_model_name,
)
from utils.online_teacher_feature_cache import (
    OnlineTeacherFeatureCache,
    teacher_view_cache_keys,
)
from utils.overlap_bins import OVERLAP_BIN_NAMES
from utils.overlap_sampler import UniformDistributedSampler
from utils.sift_matching import SiftMatchCache
from utils.stage_timer import StageTimer
from utils.training_metrics_logger import TrainingMetricsLogger


def get_args_parser():
    parser = argparse.ArgumentParser(
        "BridgeView correspondence training", add_help=False
    )
    parser.add_argument("--device", default="cuda", type=str)
    parser.add_argument("--model_name", default="dinov2_small", type=str)
    parser.add_argument("--pretrained_checkpoint", default="", type=str)
    parser.add_argument(
        "--student_initial_checkpoint",
        default="",
        type=str,
        help="Optional student initialization; default is the pretrained teacher weights.",
    )
    parser.add_argument("--dinov3_local_zip", default="", type=str)
    parser.add_argument("--dinov3_local_repo", default="", type=str)
    parser.add_argument("--dinov3_extract_dir", default="", type=str)

    parser.add_argument("--epochs", default=2, type=int)
    parser.add_argument("--batch_size", default=8, type=int)
    parser.add_argument("--grad_accum_steps", default=1, type=int)
    parser.add_argument("--lr", default=2e-5, type=float)
    parser.add_argument("--weight_decay", default=1e-4, type=float)
    parser.add_argument(
        "--lr_schedule", default="constant",
        choices=["constant", "cosine_after_step"], type=str,
    )
    parser.add_argument("--lr_decay_start_step", default=0, type=int)
    parser.add_argument("--min_lr", default=0.0, type=float)
    parser.add_argument("--max_optimizer_steps", default=0, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument(
        "--amp_dtype", default="bf16", choices=["none", "bf16"], type=str
    )
    parser.add_argument(
        "--ddp_accumulation_no_sync",
        default=False,
        action=argparse.BooleanOptionalAction,
    )
    parser.add_argument("--sampler_epoch_offset", default=0, type=int)
    parser.add_argument("--max_no_progress_epochs", default=0, type=int)
    parser.add_argument("--num_workers", default=0, type=int)

    parser.add_argument(
        "--finetune_mode", default="lora",
        choices=["lora", "full", "frozen"], type=str,
    )
    parser.add_argument("--lora_rank", default=8, type=int)
    parser.add_argument("--lora_alpha", default=8.0, type=float)
    parser.add_argument("--lora_last_blocks", default=8, type=int)
    parser.add_argument(
        "--lora_target", default="all",
        choices=["all", "qv", "qkv", "proj"], type=str,
    )
    parser.add_argument(
        "--train_norm", default=False, action=argparse.BooleanOptionalAction
    )
    parser.add_argument("--feature_head", default="none", type=str)
    parser.add_argument("--adapter_hidden_dim", default=256, type=int)
    parser.add_argument("--adapter_scale", default=1.0, type=float)

    parser.add_argument(
        "--loss_mode", default="geom_teacher_stopgrad",
        choices=sorted(GEOM_TEACHER_STOPGRAD_LOSS_MODES), type=str,
    )
    parser.add_argument(
        "--teacher_stopgrad_target", default="cross_view",
        choices=["cross_view", "spherical_consensus"], type=str,
    )
    parser.add_argument(
        "--refine_targets", default=True,
        action=argparse.BooleanOptionalAction,
        help="Refine frozen targets with instance and boundary context.",
    )
    parser.add_argument(
        "--group_gradient_mix", default=0.5, type=float,
        help="Backward mix weight toward the identity-pair group mean gradient.",
    )
    parser.add_argument(
        "--deduplicate_patch_pairs", default=True,
        action=argparse.BooleanOptionalAction,
    )
    parser.add_argument(
        "--center_features", default=False,
        action=argparse.BooleanOptionalAction,
    )
    parser.add_argument("--train_max_matches", default=8192, type=int)
    parser.add_argument("--min_matches", default=8, type=int)
    parser.add_argument("--train_retrieval_max_candidates", default=512, type=int)
    parser.add_argument("--train_retrieval_exclusion_radius", default=14.0, type=float)
    add_feature_readout_args(parser)
    parser.add_argument(
        "--point_patch_backend", default="sparse",
        choices=["dense", "sparse", "auto"], type=str,
    )

    parser.add_argument(
        "--supervision_mode", default="depth", choices=["depth"], type=str
    )
    parser.add_argument("--depth_dir_name", default="render_depth", type=str)
    parser.add_argument("--depth_scale", default=1000.0, type=float)
    parser.add_argument("--geom_query_stride", default=4, type=int)
    parser.add_argument("--max_geom_queries", default=0, type=int)
    parser.add_argument("--max_3d_dist", default=0.05, type=float)
    parser.add_argument("--max_geom_reproj_error", default=2.0, type=float)
    parser.add_argument("--max_geom_depth_error", default=0.01, type=float)
    parser.add_argument(
        "--geom_bidirectional_queries", default=True,
        action=argparse.BooleanOptionalAction,
    )
    parser.add_argument(
        "--geom_token_dedup_before_sampling", default=True,
        action=argparse.BooleanOptionalAction,
    )
    parser.add_argument(
        "--use_geom_instance_mask", default=True,
        action=argparse.BooleanOptionalAction,
        help="Load validity/instance masks; validity masks gate geometry certification.",
    )
    parser.add_argument(
        "--require_geom_instance_consistency", default=False,
        action=argparse.BooleanOptionalAction,
    )
    parser.add_argument("--geom_instance_invalid_id", default=0, type=int)
    parser.add_argument(
        "--geom_instance_filter_scope", default="contrast_only",
        choices=["contrast_only", "global"], type=str,
    )
    parser.add_argument(
        "--skip_missing_instance_pairs", default=False,
        action=argparse.BooleanOptionalAction,
    )
    parser.add_argument(
        "--match_sampling_mode", default="spatial",
        choices=["confidence", "spatial"], type=str,
    )
    parser.add_argument("--spatial_grid_rows", default=12, type=int)
    parser.add_argument("--spatial_grid_cols", default=16, type=int)
    parser.add_argument("--spatial_cell_cap", default=256, type=int)
    parser.add_argument("--depth_geometry_cache_dir", default="", type=str)
    parser.add_argument(
        "--depth_geometry_cache_miss_policy",
        default="read_through",
        choices=["read_through", "strict"],
        type=str,
    )
    parser.add_argument("--sift_cache_dir", default="", type=str)

    parser.add_argument("--dataset_root", required=True, type=str)
    parser.add_argument("--train_list", default="", type=str)
    parser.add_argument("--val_list", default="", type=str)
    parser.add_argument("--train_view_list", default="", type=str)
    parser.add_argument("--val_view_list", default="", type=str)
    parser.add_argument("--offline_pair_list", default="", type=str)
    parser.add_argument("--pair_stride", default=1, type=int)
    parser.add_argument(
        "--pair_sampling", default="offline",
        choices=["offline", "sequence", "covisibility"], type=str,
    )
    parser.add_argument("--min_overlap", default=0.05, type=float)
    parser.add_argument(
        "--offline_pair_sampling", default="uniform",
        choices=["uniform"], type=str,
    )
    parser.add_argument("--offline_pair_samples_per_epoch", default=0, type=int)
    parser.add_argument(
        "--dataset_minimal_load", default=False,
        action=argparse.BooleanOptionalAction,
    )
    parser.add_argument(
        "--allow_missing_view_metadata", default=False,
        action=argparse.BooleanOptionalAction,
    )
    parser.add_argument(
        "--sequence_sort_order", default="metadata",
        choices=["metadata", "filename"], type=str,
    )
    parser.add_argument(
        "--rebuild_pair_cache", default=False, action="store_true"
    )
    parser.add_argument("--pair_cache_dir", default="", type=str)

    parser.add_argument("--online_teacher_cache_dir", default="", type=str)
    parser.add_argument("--online_teacher_cache_memory_gb", default=0.0, type=float)
    parser.add_argument("--online_teacher_cache_disk_gb", default=0.0, type=float)
    parser.add_argument("--online_teacher_cache_verify_batches", default=1, type=int)

    parser.add_argument("--output_dir", default="output_bridgeview", type=str)
    parser.add_argument("--job_name", default="bridgeview", type=str)
    parser.add_argument("--run_id", default="", type=str)
    parser.add_argument("--log_interval", default=20, type=int)
    parser.add_argument(
        "--lightweight_train_diagnostics", default=True,
        action=argparse.BooleanOptionalAction,
    )
    parser.add_argument(
        "--profile_stage_timing", default=False,
        action=argparse.BooleanOptionalAction,
    )
    parser.add_argument("--profile_stage_timing_interval", default=20, type=int)
    parser.add_argument("--train_metrics_log", default="train_metrics.jsonl", type=str)
    parser.add_argument("--no_train_metrics_log", default=False, action="store_true")
    parser.add_argument(
        "--truncate_train_metrics_log", default=False,
        action=argparse.BooleanOptionalAction,
    )
    parser.add_argument("--checkpoint_interval_steps", default=0, type=int)
    parser.add_argument(
        "--checkpoint_save_mode", default="merged_only",
        choices=["merged_only", "full_and_merged"], type=str,
    )
    parser.add_argument("--local_rank", default=0, type=int)
    return parser


def amp_autocast(args, device: torch.device):
    mode = str(getattr(args, "amp_dtype", "none"))
    if mode == "none":
        return nullcontext()
    if mode != "bf16":
        raise ValueError(f"Unsupported amp dtype: {mode}")
    if device.type != "cuda":
        raise ValueError("BF16 training requires a CUDA device")
    if not torch.cuda.is_bf16_supported():
        raise ValueError("Current CUDA device does not support BF16")
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16)


def ensure_local_rank_env(args):
    if "LOCAL_RANK" not in os.environ:
        os.environ["LOCAL_RANK"] = str(getattr(args, "local_rank", 0))


def validate_distributed_cuda_mapping(
    *,
    local_rank: int,
    local_world_size: int,
    visible_device_count: int,
) -> None:
    """Fail before NCCL init when torchrun processes exceed visible GPUs."""
    local_rank = int(local_rank)
    local_world_size = int(local_world_size)
    visible_device_count = int(visible_device_count)
    if visible_device_count < 1:
        raise ValueError(
            "Distributed CUDA launch has no visible GPU. Check "
            "CUDA_VISIBLE_DEVICES."
        )
    if local_world_size < 1:
        raise ValueError("LOCAL_WORLD_SIZE must be positive")
    if local_world_size > visible_device_count:
        raise ValueError(
            f"torchrun requested {local_world_size} local processes but only "
            f"{visible_device_count} CUDA devices are visible. Set "
            "--nproc_per_node equal to the number of entries in "
            "CUDA_VISIBLE_DEVICES."
        )
    if local_rank < 0 or local_rank >= local_world_size:
        raise ValueError(
            f"LOCAL_RANK={local_rank} is outside [0, {local_world_size})."
        )
    if local_rank >= visible_device_count:
        raise ValueError(
            f"LOCAL_RANK={local_rank} cannot address {visible_device_count} "
            "visible CUDA devices."
        )


def pair_batch_collator(batch):
    return [item for item in batch if item is not None]


def update_no_progress_epochs(
    current: int,
    *,
    optimizer_steps: int,
    limit: int,
) -> int:
    """Update the zero-progress streak and fail at a positive configured limit."""
    if int(current) < 0 or int(optimizer_steps) < 0 or int(limit) < 0:
        raise ValueError(
            "current, optimizer_steps, and limit must be non-negative"
        )
    if int(optimizer_steps) > 0:
        return 0
    updated = int(current) + 1
    if int(limit) > 0 and updated >= int(limit):
        raise RuntimeError(
            "Training made no optimizer progress for "
            f"{updated} consecutive epoch(s); limit={int(limit)}"
        )
    return updated


def ddp_consistent_optimizer_steps(
    optimizer_steps: int,
    device: torch.device,
) -> int:
    """Return the common per-rank epoch progress or fail on rank divergence."""
    value = int(optimizer_steps)
    if not dist.is_available() or not dist.is_initialized():
        return value
    minimum = torch.tensor(value, dtype=torch.int64, device=device)
    maximum = minimum.clone()
    dist.all_reduce(minimum, op=dist.ReduceOp.MIN)
    dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
    if int(minimum.item()) != int(maximum.item()):
        raise RuntimeError(
            "DDP ranks reported inconsistent optimizer-step progress: "
            f"min={int(minimum.item())}, max={int(maximum.item())}"
        )
    return int(minimum.item())


def learning_rate_at_step(
    step: int,
    *,
    base_lr: float,
    schedule: str,
    decay_start_step: int,
    total_steps: int,
    min_lr: float,
) -> float:
    """Return the learning rate for a one-based optimizer step."""
    if step < 1:
        raise ValueError("optimizer step must be >= 1")
    if base_lr <= 0.0:
        raise ValueError("base learning rate must be positive")
    if schedule == "constant":
        return float(base_lr)
    if schedule != "cosine_after_step":
        raise ValueError(f"unknown learning-rate schedule: {schedule}")
    if not 0.0 <= min_lr <= base_lr:
        raise ValueError("min_lr must satisfy 0 <= min_lr <= base_lr")
    if decay_start_step < 0 or total_steps <= decay_start_step:
        raise ValueError(
            "cosine_after_step requires 0 <= decay_start_step < total_steps"
        )
    if step <= decay_start_step:
        return float(base_lr)
    progress = min(
        max((step - decay_start_step) / (total_steps - decay_start_step), 0.0),
        1.0,
    )
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_lr + (base_lr - min_lr) * cosine)


def set_optimizer_learning_rate(optimizer, args, *, next_global_step: int) -> float:
    lr = learning_rate_at_step(
        next_global_step,
        base_lr=float(args.lr),
        schedule=str(args.lr_schedule),
        decay_start_step=int(args.lr_decay_start_step),
        total_steps=int(args.max_optimizer_steps),
        min_lr=float(args.min_lr),
    )
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def validate_learning_rate_schedule(args) -> None:
    learning_rate_at_step(
        1,
        base_lr=float(args.lr),
        schedule=str(args.lr_schedule),
        decay_start_step=int(args.lr_decay_start_step),
        total_steps=int(args.max_optimizer_steps),
        min_lr=float(args.min_lr),
    )


def pair_exposure_counts(samples) -> Dict[str, Dict[str, int]]:
    scenes = Counter(str(sample["scene_name"]) for sample in samples)
    bins = Counter(str(sample["pair_overlap_bin"]) for sample in samples)
    return {
        "scene_counts": dict(sorted(scenes.items())),
        "overlap_bin_counts": dict(sorted(bins.items())),
    }


def merge_pair_exposure_counts(payloads) -> Dict[str, Dict[str, int]]:
    scenes = Counter()
    bins = Counter()
    for payload in payloads:
        scenes.update(payload["scene_counts"])
        bins.update(payload["overlap_bin_counts"])
    return {
        "scene_counts": dict(sorted(scenes.items())),
        "overlap_bin_counts": dict(sorted(bins.items())),
    }


def unwrap_model(model):
    """Recursively remove runtime wrappers without changing checkpoint keys."""
    current = model
    seen = set()
    while id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, DDP):
            current = current.module
            continue
        original = getattr(current, "_orig_mod", None)
        if isinstance(original, torch.nn.Module):
            current = original
            continue
        break
    return current


def ddp_find_unused_parameters(args) -> bool:
    """Full finetuning exposes pretrained parameters such as mask_token unused by dense forward."""
    return str(getattr(args, "finetune_mode", "")) == "full"


def minimum_valid_pair_count(local_count: int, device: torch.device) -> int:
    """Return the minimum valid-pair count so every DDP rank weights pairs equally."""
    if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() <= 1:
        return int(local_count)
    flag = torch.tensor(
        int(local_count),
        device=device,
        dtype=torch.int32,
    )
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return int(flag.item())


def pair_average_gradient_scale(accum_steps: int, accumulated_pairs: int) -> float:
    """Rescale pair-weighted micro-batch gradients into one mean over all accumulated pairs."""
    if accumulated_pairs <= 0:
        raise ValueError("accumulated_pairs must be positive")
    return float(max(int(accum_steps), 1)) / float(accumulated_pairs)


def freeze_fixed_teacher(teacher: torch.nn.Module) -> torch.nn.Module:
    """Freeze a separately loaded pretrained teacher and keep it in eval mode."""
    for parameter in teacher.parameters():
        parameter.requires_grad = False
    teacher.eval()
    return teacher


def effective_pair_batch(args) -> int:
    return (
        max(int(args.batch_size), 1)
        * max(int(args.grad_accum_steps), 1)
        * max(get_world_size(), 1)
    )


def view_image_hw(sample: Dict, side: str) -> Tuple[int, int]:
    image = sample.get(f"image{side}")
    if torch.is_tensor(image) and image.ndim >= 2:
        return int(image.shape[-2]), int(image.shape[-1])
    view = sample[f"view{side}"]
    if "image_height" in view and "image_width" in view:
        return int(view["image_height"]), int(view["image_width"])
    raise KeyError(f"Missing image tensor and image size metadata for view{side}")


def save_optimizer_step_checkpoint(
    model,
    optimizer,
    *,
    epoch: int,
    global_step: int,
    args,
) -> None:
    interval = int(getattr(args, "checkpoint_interval_steps", 0))
    if interval <= 0 or int(global_step) % interval != 0:
        return
    output_dir = Path(args.output_dir)
    checkpoint_path = output_dir / f"checkpoint_step{int(global_step):06d}.pth"
    if str(getattr(args, "checkpoint_save_mode", "merged_only")) == "full_and_merged":
        checkpoint = {
            "model": unwrap_model(model).state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": int(epoch),
            "global_step": int(global_step),
            "args": args,
        }
        save_on_master(checkpoint, checkpoint_path)
    if is_main_process() and str(args.finetune_mode) == "lora":
        merged_path = output_dir / f"checkpoint_step{int(global_step):06d}_merged.pth"
        torch.save(merged_lora_state_dict(unwrap_model(model)), merged_path)
        print(
            f"step_checkpoint={global_step} "
            f"save_mode={args.checkpoint_save_mode} merged={merged_path}",
            flush=True,
        )


def link_or_copy_checkpoint(source: Path, destination: Path) -> None:
    """Create a zero-copy checkpoint alias when the filesystem supports it."""
    source = Path(source)
    destination = Path(destination)
    if source.resolve() == destination.resolve():
        return
    if destination.exists():
        destination.unlink()
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def init_stats() -> Dict[str, float]:
    stats = {
        "num_pairs": 0,
        "valid_pairs": 0,
        "matches_after_ransac": 0,
        "matches_after_confidence": 0,
        "matches_before_instance_filter": 0,
        "matches_after_instance_filter": 0,
        "matches_before_contrast_validity": 0,
        "matches_contrast_valid": 0,
        "matches_before_spatial_sampling": 0,
        "matches_after_spatial_sampling": 0,
        "matches_forward_queries": 0,
        "matches_reverse_queries": 0,
        "matches_forward_valid": 0,
        "matches_reverse_valid": 0,
        "matches_bidirectional_before_token_dedup": 0,
        "matches_after_token_dedup": 0,
        "matches_after_endpoint_dedup": 0,
        "matches_endpoint_conflicts_after_spatial": 0,
        "matches_endpoint_conflicts_input": 0,
        "matches_endpoint_conflicts_removed": 0,
        "matches_endpoint_conflicts_survived": 0,
        "token_endpoint_one_to_one_pairs": 0,
        "geom_queries": 0,
        "spatial_used_cells0_sum": 0,
        "spatial_used_cells1_sum": 0,
        "skipped_missing_instance": 0,
        "matches_final_supervision": 0,
        "matches_final_supervision_sum": 0,
        "matches_final_supervision_min": float("inf"),
        "matches_final_supervision_max": 0,
        "num_matches": 0,
        "loss_sum": 0.0,
        "loss_stopgrad_sum": 0.0,
        "similarity_sum": 0.0,
        "anchor_sim_sum": 0.0,
        "teacher_pair_similarity_sum": 0.0,
        "student_consensus_similarity_sum": 0.0,
        "student_pair_gain_sum": 0.0,
        "consensus_baseline_similarity_sum": 0.0,
        "consensus_gain_sum": 0.0,
        "gain_match_count": 0,
        "student_pair_similarity_raw_sum": 0.0,
        "teacher_pair_similarity_raw_sum": 0.0,
        "student_consensus_similarity_raw_sum": 0.0,
        "consensus_baseline_similarity_raw_sum": 0.0,
        "retrieval_num_candidates": 0,
        "retrieval_recall5_sum": 0.0,
        "retrieval_top1_hits": 0.0,
        "retrieval_query_count": 0,
        "hard_negative_valid_sum": 0.0,
        "margin_valid_sum": 0.0,
        "hard_negative_query_count": 0,
        "patch_pairs_before": 0,
        "patch_pairs_after": 0,
        "hard_negative_similarity_sum": 0.0,
        "margin_sum": 0.0,
        "top1_sum": 0.0,
        "teacher_cache_requests": 0,
        "teacher_cache_memory_hits": 0,
        "teacher_cache_disk_hits": 0,
        "teacher_cache_misses": 0,
        "teacher_cache_writes": 0,
        "teacher_cache_evictions": 0,
        "teacher_cache_disk_evictions": 0,
        "timing_steps": 0,
        "optimizer_timing_steps": 0,
    }
    for stage in (
        "supervision",
        "student_forward",
        "teacher_forward",
        "readout_loss",
        "backward",
        "optimizer",
        "student_readout",
        "teacher_readout",
        "teacher_consistency",
        "loss_other",
    ):
        stats[f"time_{stage}_sum"] = 0.0
    for bin_name in OVERLAP_BIN_NAMES:
        stats[f"overlap_{bin_name}_pairs"] = 0
        for key_suffix in (
            "loss_stopgrad_sum",
            "student_pair_gain_raw_sum",
            "consensus_gain_raw_sum",
            "gain_match_count",
            "retrieval_top1_hits",
            "retrieval_recall5_hits",
            "retrieval_query_count",
            "margin_valid_sum",
            "hard_negative_query_count",
        ):
            stats[f"overlap_{bin_name}_{key_suffix}"] = 0.0
    return stats


_RAW_STAT_MIN_KEYS = frozenset({"matches_final_supervision_min"})
_RAW_STAT_MAX_KEYS = frozenset({"matches_final_supervision_max"})


def _raw_stat_reduction(key: str) -> str:
    if key in _RAW_STAT_MIN_KEYS:
        return "min"
    if key in _RAW_STAT_MAX_KEYS:
        return "max"
    return "sum"


def merge_step_stats(target: Dict[str, float], source: Dict[str, float]) -> None:
    """Accumulate raw train-step statistics across a gradient/logging window."""
    if target.keys() != source.keys():
        missing = sorted(set(target) - set(source))
        extra = sorted(set(source) - set(target))
        raise KeyError(
            f"Training stats schema mismatch: missing={missing}, extra={extra}"
        )
    for key, value in source.items():
        reduction = _raw_stat_reduction(key)
        if reduction == "min":
            target[key] = min(target[key], value)
        elif reduction == "max":
            target[key] = max(target[key], value)
        else:
            target[key] = target.get(key, 0.0) + value


def reduce_stats_across_ranks(
    stats: Dict[str, float],
    device: torch.device,
) -> Dict[str, float]:
    """Reduce raw sum/min/max statistics before deriving logged averages."""
    if not dist.is_available() or not dist.is_initialized():
        return dict(stats)
    reduced: Dict[str, float] = {}
    for reduction, op in (
        ("sum", dist.ReduceOp.SUM),
        ("min", dist.ReduceOp.MIN),
        ("max", dist.ReduceOp.MAX),
    ):
        keys = sorted(
            key for key in stats if _raw_stat_reduction(key) == reduction
        )
        if not keys:
            continue
        packed = torch.tensor(
            [float(stats[key]) for key in keys],
            dtype=torch.float64,
            device=device,
        )
        dist.all_reduce(packed, op=op)
        reduced.update(
            {
                key: float(packed[index].item())
                for index, key in enumerate(keys)
            }
        )
    return reduced


def mean_scalar_across_ranks(value, device: torch.device) -> float:
    if torch.is_tensor(value):
        tensor = value.detach().to(device=device, dtype=torch.float64)
    else:
        tensor = torch.tensor(float(value), dtype=torch.float64, device=device)
    if not dist.is_available() or not dist.is_initialized():
        return float(tensor.item())
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return float(tensor.item()) / float(dist.get_world_size())


def finalize_stats(stats: Dict[str, float]) -> Dict[str, float]:
    valid_pairs = max(int(stats["valid_pairs"]), 1)
    num_pairs = max(int(stats["num_pairs"]), 1)
    final_min = stats["matches_final_supervision_min"]
    if final_min == float("inf"):
        final_min = 0
    result = {
        **stats,
        "valid_pair_ratio": float(stats["valid_pairs"]) / num_pairs,
        "spatial_sampling_keep_ratio": (
            float(stats["matches_after_spatial_sampling"])
            / max(float(stats["matches_before_spatial_sampling"]), 1.0)
        ),
        "token_pair_dedup_keep_fraction": (
            float(stats["matches_after_token_dedup"])
            / max(
                float(stats["matches_bidirectional_before_token_dedup"]), 1.0
            )
        ),
        "token_endpoint_dedup_keep_fraction": (
            float(stats["matches_after_endpoint_dedup"])
            / max(
                float(stats["matches_bidirectional_before_token_dedup"]), 1.0
            )
        ),
        "token_endpoint_one_to_one_fraction": (
            float(stats["token_endpoint_one_to_one_pairs"]) / valid_pairs
        ),
        "spatial_used_cells0_mean": float(stats["spatial_used_cells0_sum"]) / num_pairs,
        "spatial_used_cells1_mean": float(stats["spatial_used_cells1_sum"]) / num_pairs,
        "matches_final_supervision_mean": float(stats["matches_final_supervision_sum"]) / num_pairs,
        "matches_final_supervision_min": int(final_min),
        "matches_final_supervision_max": int(stats["matches_final_supervision_max"]),
        "matches_per_valid_pair": float(stats["num_matches"]) / valid_pairs,
        "loss": float(stats["loss_sum"]) / valid_pairs,
        "loss_stopgrad": float(stats["loss_stopgrad_sum"]) / valid_pairs,
        "mean_similarity": (
            float(stats["student_pair_similarity_raw_sum"])
            / max(float(stats["gain_match_count"]), 1.0)
            if stats["gain_match_count"] > 0
            else float(stats["similarity_sum"]) / valid_pairs
        ),
        "mean_anchor_similarity": float(stats["anchor_sim_sum"]) / valid_pairs,
        "teacher_pair_similarity": (
            float(stats["teacher_pair_similarity_raw_sum"])
            / max(float(stats["gain_match_count"]), 1.0)
            if stats["gain_match_count"] > 0
            else float(stats["teacher_pair_similarity_sum"]) / valid_pairs
        ),
        "student_consensus_similarity": (
            float(stats["student_consensus_similarity_raw_sum"])
            / max(float(stats["gain_match_count"]), 1.0)
            if stats["gain_match_count"] > 0
            else float(stats["student_consensus_similarity_sum"]) / valid_pairs
        ),
        "student_pair_gain": (
            float(stats["student_pair_gain_sum"])
            / max(float(stats["gain_match_count"]), 1.0)
        ),
        "consensus_baseline_similarity": (
            float(stats["consensus_baseline_similarity_raw_sum"])
            / max(float(stats["gain_match_count"]), 1.0)
            if stats["gain_match_count"] > 0
            else float(stats["consensus_baseline_similarity_sum"]) / valid_pairs
        ),
        "consensus_gain": (
            float(stats["consensus_gain_sum"])
            / max(float(stats["gain_match_count"]), 1.0)
        ),
        "retrieval_candidates_per_valid_pair": (
            float(stats["retrieval_num_candidates"]) / valid_pairs
        ),
        "retrieval_recall5": (
            float(stats["retrieval_recall5_sum"])
            / max(float(stats["retrieval_query_count"]), 1.0)
        ),
        "patch_pair_keep_ratio": (
            float(stats["patch_pairs_after"])
            / max(float(stats["patch_pairs_before"]), 1.0)
        ),
        "unique_patch_pairs_per_valid_pair": float(stats["patch_pairs_after"]) / valid_pairs,
        "mean_hard_negative_similarity": (
            float(stats["hard_negative_valid_sum"])
            / max(float(stats["hard_negative_query_count"]), 1.0)
        ),
        "mean_margin": (
            float(stats["margin_valid_sum"])
            / max(float(stats["hard_negative_query_count"]), 1.0)
        ),
        "retrieval_top1": (
            float(stats["retrieval_top1_hits"])
            / max(float(stats["retrieval_query_count"]), 1.0)
        ),
    }
    for bin_name in OVERLAP_BIN_NAMES:
        bin_pairs = max(int(stats[f"overlap_{bin_name}_pairs"]), 1)
        result[f"overlap_{bin_name}_pairs"] = int(
            stats[f"overlap_{bin_name}_pairs"]
        )
        gain_count = max(
            float(stats[f"overlap_{bin_name}_gain_match_count"]),
            1.0,
        )
        retrieval_count = max(
            float(stats[f"overlap_{bin_name}_retrieval_query_count"]),
            1.0,
        )
        margin_count = max(
            float(stats[f"overlap_{bin_name}_hard_negative_query_count"]),
            1.0,
        )
        result[f"overlap_{bin_name}_loss_stopgrad"] = (
            float(stats[f"overlap_{bin_name}_loss_stopgrad_sum"]) / bin_pairs
        )
        result[f"overlap_{bin_name}_student_pair_gain"] = (
            float(stats[f"overlap_{bin_name}_student_pair_gain_raw_sum"])
            / gain_count
        )
        result[f"overlap_{bin_name}_consensus_gain"] = (
            float(stats[f"overlap_{bin_name}_consensus_gain_raw_sum"])
            / gain_count
        )
        result[f"overlap_{bin_name}_retrieval_top1"] = (
            float(stats[f"overlap_{bin_name}_retrieval_top1_hits"])
            / retrieval_count
        )
        result[f"overlap_{bin_name}_retrieval_recall5"] = (
            float(stats[f"overlap_{bin_name}_retrieval_recall5_hits"])
            / retrieval_count
        )
        result[f"overlap_{bin_name}_mean_margin"] = (
            float(stats[f"overlap_{bin_name}_margin_valid_sum"])
            / margin_count
        )
    if float(stats["timing_steps"]) > 0:
        timing_steps = float(stats["timing_steps"])
        for stage in (
            "supervision",
            "student_forward",
            "teacher_forward",
            "readout_loss",
            "backward",
            "student_readout",
            "teacher_readout",
            "teacher_consistency",
            "loss_other",
        ):
            result[f"time_{stage}"] = (
                float(stats[f"time_{stage}_sum"]) / timing_steps
            )
    if float(stats["optimizer_timing_steps"]) > 0:
        result["time_optimizer"] = (
            float(stats["time_optimizer_sum"])
            / float(stats["optimizer_timing_steps"])
        )
    return result


def _tensor_metric(value) -> float:
    if torch.is_tensor(value):
        return float(value.detach().cpu())
    return float(value)


def _accumulate_supervision_stats(stats: Dict[str, float], pipeline_stats: Dict[str, float]) -> None:
    after_ransac = int(pipeline_stats.get("matches_after_ransac", 0))
    after_conf = int(pipeline_stats.get("matches_after_confidence", 0))
    final_sup = int(pipeline_stats.get("matches_final_supervision", 0))
    stats["matches_after_ransac"] += after_ransac
    stats["matches_after_confidence"] += after_conf
    stats["matches_final_supervision"] += final_sup
    stats["matches_final_supervision_sum"] += final_sup
    stats["matches_final_supervision_min"] = min(
        stats["matches_final_supervision_min"],
        final_sup,
    )
    stats["matches_final_supervision_max"] = max(
        stats["matches_final_supervision_max"],
        final_sup,
    )
    if "geom_queries" in pipeline_stats:
        stats["geom_queries"] += int(pipeline_stats["geom_queries"])
    for key in (
        "matches_forward_queries",
        "matches_reverse_queries",
        "matches_forward_valid",
        "matches_reverse_valid",
        "matches_bidirectional_before_token_dedup",
        "matches_after_token_dedup",
        "matches_after_endpoint_dedup",
        "matches_endpoint_conflicts_after_spatial",
        "matches_endpoint_conflicts_input",
        "matches_endpoint_conflicts_removed",
        "matches_endpoint_conflicts_survived",
    ):
        if key in pipeline_stats:
            stats[key] += int(pipeline_stats[key])
    if bool(pipeline_stats.get("token_endpoint_one_to_one", False)):
        stats["token_endpoint_one_to_one_pairs"] += 1
    if "matches_before_instance_filter" in pipeline_stats:
        stats["matches_before_instance_filter"] += int(pipeline_stats["matches_before_instance_filter"])
    if "matches_after_instance_filter" in pipeline_stats:
        stats["matches_after_instance_filter"] += int(pipeline_stats["matches_after_instance_filter"])
    if "matches_before_contrast_validity" in pipeline_stats:
        stats["matches_before_contrast_validity"] += int(
            pipeline_stats["matches_before_contrast_validity"]
        )
    if "matches_contrast_valid" in pipeline_stats:
        stats["matches_contrast_valid"] += int(
            pipeline_stats["matches_contrast_valid"]
        )
    if "matches_before_spatial_sampling" in pipeline_stats:
        stats["matches_before_spatial_sampling"] += int(pipeline_stats["matches_before_spatial_sampling"])
    if "matches_after_spatial_sampling" in pipeline_stats:
        stats["matches_after_spatial_sampling"] += int(pipeline_stats["matches_after_spatial_sampling"])
    if "spatial_used_cells0" in pipeline_stats:
        stats["spatial_used_cells0_sum"] += int(pipeline_stats["spatial_used_cells0"])
    if "spatial_used_cells1" in pipeline_stats:
        stats["spatial_used_cells1_sum"] += int(pipeline_stats["spatial_used_cells1"])
    if "skipped_missing_instance" in pipeline_stats:
        stats["skipped_missing_instance"] += int(pipeline_stats["skipped_missing_instance"])


def _accumulate_batch_loss_stats(stats: Dict[str, float], loss_dict: Dict) -> None:
    stats["num_matches"] += int(_tensor_metric(loss_dict["num_matches"]))
    stats["loss_sum"] += _tensor_metric(loss_dict.get("loss_sum", 0.0))
    stats["loss_stopgrad_sum"] += _tensor_metric(loss_dict.get("loss_stopgrad_sum", 0.0))
    for stage in (
        "student_readout",
        "teacher_readout",
        "teacher_consistency",
        "loss_other",
    ):
        stats[f"time_{stage}_sum"] += _tensor_metric(
            loss_dict.get(f"time_{stage}", 0.0)
        )
    stats["similarity_sum"] += _tensor_metric(loss_dict.get("similarity_sum", 0.0))
    stats["anchor_sim_sum"] += _tensor_metric(loss_dict.get("anchor_sim_sum", 0.0))
    stats["teacher_pair_similarity_sum"] += _tensor_metric(
        loss_dict.get("teacher_pair_similarity_sum", 0.0)
    )
    stats["student_consensus_similarity_sum"] += _tensor_metric(
        loss_dict.get("student_consensus_similarity_sum", 0.0)
    )
    stats["student_pair_gain_sum"] += _tensor_metric(
        loss_dict.get("student_pair_gain_sum", 0.0)
    )
    stats["consensus_baseline_similarity_sum"] += _tensor_metric(
        loss_dict.get("consensus_baseline_similarity_sum", 0.0)
    )
    stats["consensus_gain_sum"] += _tensor_metric(
        loss_dict.get("consensus_gain_sum", 0.0)
    )
    stats["gain_match_count"] += int(
        _tensor_metric(loss_dict.get("gain_match_count", 0))
    )
    for key in (
        "student_pair_similarity_raw_sum",
        "teacher_pair_similarity_raw_sum",
        "student_consensus_similarity_raw_sum",
        "consensus_baseline_similarity_raw_sum",
    ):
        stats[key] += _tensor_metric(loss_dict.get(key, 0.0))
    stats["retrieval_num_candidates"] += int(
        _tensor_metric(loss_dict.get("retrieval_num_candidates", 0))
    )
    stats["retrieval_recall5_sum"] += _tensor_metric(
        loss_dict.get("retrieval_recall5_sum", 0.0)
    )
    stats["retrieval_top1_hits"] += _tensor_metric(
        loss_dict.get("retrieval_top1_hits", 0.0)
    )
    stats["retrieval_query_count"] += int(
        _tensor_metric(loss_dict.get("retrieval_query_count", 0))
    )
    stats["hard_negative_valid_sum"] += _tensor_metric(
        loss_dict.get("hard_negative_valid_sum", 0.0)
    )
    stats["margin_valid_sum"] += _tensor_metric(
        loss_dict.get("margin_valid_sum", 0.0)
    )
    stats["hard_negative_query_count"] += int(
        _tensor_metric(loss_dict.get("hard_negative_query_count", 0))
    )
    stats["patch_pairs_before"] += int(_tensor_metric(loss_dict.get("patch_pairs_before", 0)))
    stats["patch_pairs_after"] += int(_tensor_metric(loss_dict.get("patch_pairs_after", 0)))
    stats["hard_negative_similarity_sum"] += _tensor_metric(loss_dict.get("hard_negative_similarity_sum", 0.0))
    stats["margin_sum"] += _tensor_metric(loss_dict.get("margin_sum", 0.0))
    stats["top1_sum"] += _tensor_metric(loss_dict.get("top1_sum", 0.0))
    for bin_name in OVERLAP_BIN_NAMES:
        stats[f"overlap_{bin_name}_pairs"] += int(
            _tensor_metric(loss_dict.get(f"overlap_{bin_name}_pairs", 0))
        )
        for key_suffix in (
            "loss_stopgrad_sum",
            "student_pair_gain_raw_sum",
            "consensus_gain_raw_sum",
            "gain_match_count",
            "retrieval_top1_hits",
            "retrieval_recall5_hits",
            "retrieval_query_count",
            "margin_valid_sum",
            "hard_negative_query_count",
        ):
            key = f"overlap_{bin_name}_{key_suffix}"
            stats[key] += _tensor_metric(loss_dict.get(key, 0.0))


def _depth_geometry_cache_config(args) -> Dict:
    config = {
        "query_stride": int(args.geom_query_stride),
        "max_queries": int(args.max_geom_queries),
        "max_3d_dist": float(args.max_3d_dist),
        "max_reproj_error": float(args.max_geom_reproj_error),
        "max_depth_error": float(args.max_geom_depth_error),
        "use_valid_mask": bool(args.use_geom_instance_mask),
        "depth_source": (
            f"{getattr(args, 'depth_dir_name', 'render_depth')}:"
            f"{float(getattr(args, 'depth_scale', 1000.0))}"
        ),
        "dataset_root": str(getattr(args, "dataset_root", "")),
        "train_list": str(getattr(args, "train_list", "")),
    }
    if bool(getattr(args, "geom_bidirectional_queries", False)):
        config["bidirectional_queries"] = True
    return config


def prepare_pair_supervision(
    match_cache: SiftMatchCache,
    sample: Dict,
    *,
    image0=None,
    image1=None,
    device: torch.device,
    args,
    view0: Dict = None,
    view1: Dict = None,
    image_id0: str = None,
    image_id1: str = None,
    image_hw0: Tuple[int, int] = None,
    image_hw1: Tuple[int, int] = None,
    geometry_cache: Optional[DepthGeometryCache] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, int], Optional[Dict[str, torch.Tensor]]]:
    """Build certified depth+pose supervision for a pair."""
    return prepare_depth_supervised_matches(
        sample,
        device,
        query_stride=int(getattr(args, "geom_query_stride", 4)),
        max_geom_queries=int(getattr(args, "max_geom_queries", 0)),
        max_3d_dist=float(getattr(args, "max_3d_dist", 0.05)),
        max_reproj_error=float(getattr(args, "max_geom_reproj_error", 2.0)),
        max_depth_error=float(getattr(args, "max_geom_depth_error", 0.01)),
        use_instance_mask=bool(getattr(args, "use_geom_instance_mask", True)),
        require_instance_consistency=bool(
            getattr(args, "require_geom_instance_consistency", False)
        ),
        instance_invalid_id=int(getattr(args, "geom_instance_invalid_id", 0)),
        instance_filter_scope=getattr(args, "geom_instance_filter_scope", "contrast_only"),
        match_sampling_mode=str(getattr(args, "match_sampling_mode", "spatial")),
        train_max_matches=int(getattr(args, "train_max_matches", 8192)),
        spatial_grid_rows=int(getattr(args, "spatial_grid_rows", 12)),
        spatial_grid_cols=int(getattr(args, "spatial_grid_cols", 16)),
        spatial_cell_cap=int(getattr(args, "spatial_cell_cap", 256)),
        bidirectional_queries=bool(
            getattr(args, "geom_bidirectional_queries", True)
        ),
        token_dedup_before_sampling=bool(
            getattr(args, "geom_token_dedup_before_sampling", True)
        ),
        token_patch_size=int(getattr(args, "patch_size", 14)),
        geometry_cache=geometry_cache,
        geometry_cache_config=_depth_geometry_cache_config(args),
    )


def _load_supervision_for_sample(
    sample: Dict,
    match_cache: SiftMatchCache,
    device: torch.device,
    args,
    geometry_cache: Optional[DepthGeometryCache] = None,
) -> Tuple[Optional[Tuple[Dict, Dict]], Dict[str, float]]:
    try:
        _matches01, match_pipeline, geom = prepare_pair_supervision(
            match_cache,
            sample,
            image0=sample.get("raw_image0"),
            image1=sample.get("raw_image1"),
            device=device,
            args=args,
            geometry_cache=geometry_cache,
        )
    except FileNotFoundError:
        if (
            bool(getattr(args, "use_geom_instance_mask", False))
            and bool(getattr(args, "skip_missing_instance_pairs", True))
        ):
            return None, {
                "matches_after_ransac": 0,
                "matches_after_confidence": 0,
                "matches_final_supervision": 0,
                "skipped_missing_instance": 1,
            }
        raise
    pipeline_stats = {
        "matches_after_ransac": match_pipeline["matches_after_ransac"],
        "matches_after_confidence": match_pipeline["matches_after_confidence"],
        "matches_final_supervision": match_pipeline["matches_final"],
        "geom_queries": match_pipeline.get("matches_geom_queries", 0),
    }
    for key in (
        "matches_before_instance_filter",
        "matches_after_instance_filter",
        "matches_before_contrast_validity",
        "matches_contrast_valid",
        "matches_before_spatial_sampling",
        "matches_after_spatial_sampling",
        "spatial_used_cells0",
        "spatial_used_cells1",
        "matches_forward_queries",
        "matches_reverse_queries",
        "matches_forward_valid",
        "matches_reverse_valid",
        "matches_bidirectional_before_token_dedup",
        "matches_after_token_dedup",
        "matches_after_endpoint_dedup",
        "matches_endpoint_conflicts_after_spatial",
        "matches_endpoint_conflicts_input",
        "matches_endpoint_conflicts_removed",
        "matches_endpoint_conflicts_survived",
        "token_pair_dedup_keep_fraction",
        "token_endpoint_dedup_keep_fraction",
        "token_endpoint_one_to_one",
    ):
        if key in match_pipeline:
            pipeline_stats[key] = match_pipeline[key]
    supervision = {
        **geom,
        "overlap_bin": str(sample.get("pair_overlap_bin", "")),
        "pair_overlap": float(sample.get("pair_overlap", 0.0)),
    }
    if int(geom["mkpts0"].shape[0]) < args.min_matches:
        return None, pipeline_stats
    return (sample, supervision), pipeline_stats


def _pair_loss_kwargs(args) -> Dict:
    readout = FeatureReadoutConfig.from_namespace(args)
    ro = readout.to_readout_kwargs(center_features=bool(args.center_features))
    teacher_alignment = str(getattr(args, "teacher_feature_alignment", "") or "")
    teacher_ro = None
    if teacher_alignment:
        teacher_readout = FeatureReadoutConfig(
            alignment=teacher_alignment,
            patch_size=readout.patch_size,
            window_size=readout.window_size,
            token_radius=readout.token_radius,
            local_upsample_size=readout.local_upsample_size,
            pool=readout.pool,
            feat_blending_coef=readout.feat_blending_coef,
            point_patch_backend=readout.point_patch_backend,
            instance_point_patch_backend=readout.instance_point_patch_backend,
            instance_point_patch_fallback=readout.instance_point_patch_fallback,
        )
        teacher_ro = teacher_readout.to_readout_kwargs(
            center_features=bool(args.center_features)
        )
    max_matches_per_step = int(getattr(args, "train_max_matches", 0))
    if str(getattr(args, "match_sampling_mode", "")) == "spatial":
        max_matches_per_step = 0
    base = dict(
        loss_mode=args.loss_mode,
        max_matches_per_step=max_matches_per_step,
        use_confidence_weights=str(args.loss_mode).endswith("_weighted"),
        center_features=bool(args.center_features),
        feature_readout=readout,
        readout_kwargs=ro,
        deduplicate_patch_pairs=bool(
            getattr(args, "deduplicate_patch_pairs", False)
        ),
        teacher_stopgrad_target=str(
            getattr(args, "teacher_stopgrad_target", "cross_view")
        ),
        refine_targets=bool(getattr(args, "refine_targets", True)),
        group_gradient_mix=float(getattr(args, "group_gradient_mix", 0.5)),
        train_retrieval_max_candidates=int(
            getattr(args, "train_retrieval_max_candidates", 512)
        ),
        train_retrieval_exclusion_radius=float(
            getattr(args, "train_retrieval_exclusion_radius", 14.0)
        ),
    )
    if teacher_ro is not None:
        base["teacher_readout_kwargs"] = teacher_ro
    return base


def train_step(
    model,
    samples: List[Dict],
    match_cache: SiftMatchCache,
    device: torch.device,
    args,
    *,
    grad_accum_steps: int = 1,
    cross_view_teacher_model=None,
    global_step: int = 0,
    geometry_cache: Optional[DepthGeometryCache] = None,
    collect_diagnostics: bool = True,
    online_teacher_cache: Optional[OnlineTeacherFeatureCache] = None,
):
    """Load batch_size pairs, one GPU forward, mean loss / grad_accum."""
    stats = init_stats()
    timing_interval = max(
        int(getattr(args, "profile_stage_timing_interval", 20)), 1
    )
    timer = StageTimer(
        enabled=bool(getattr(args, "profile_stage_timing", False))
        and int(global_step) % timing_interval == 0,
        device=device,
    )
    pair_items: List[Tuple[Dict, Dict]] = []

    with timer.stage("supervision"):
        prepared = [
            _load_supervision_for_sample(
                sample,
                match_cache,
                device,
                args,
                geometry_cache=geometry_cache,
            )
            for sample in samples
        ]

    for item, pipeline_stats in prepared:
        stats["num_pairs"] += 1
        _accumulate_supervision_stats(stats, pipeline_stats)
        if item is None:
            continue
        pair_items.append(item)
        stats["valid_pairs"] += 1

    shared_pair_count = minimum_valid_pair_count(len(pair_items), device)
    if shared_pair_count <= 0:
        stats["valid_pairs"] = 0
        return None, stats, 0
    if len(pair_items) > shared_pair_count:
        pair_items = pair_items[:shared_pair_count]
        stats["valid_pairs"] = shared_pair_count

    images = []
    for sample, _matches in pair_items:
        images.append(sample["image0"].to(device, non_blocking=True))
        images.append(sample["image1"].to(device, non_blocking=True))
    image_batch = torch.stack(images, dim=0)
    with timer.stage("student_forward"):
        with amp_autocast(args, device):
            featmaps = forward_2d_model_batch(image_batch, model)
    if cross_view_teacher_model is None:
        raise ValueError("A frozen cross-view teacher model is required")
    with timer.stage("teacher_forward"):
        with torch.no_grad(), amp_autocast(args, device):
            teacher_forward = lambda batch: forward_2d_model_batch(
                batch, cross_view_teacher_model
            )
            if online_teacher_cache is not None:
                cache_before = online_teacher_cache.snapshot()
                cross_view_teacher_featmaps = online_teacher_cache.get_or_compute(
                    image_batch,
                    teacher_view_cache_keys(
                        [sample for sample, _supervision in pair_items]
                    ),
                    teacher_forward,
                )
                cache_delta = online_teacher_cache.delta(
                    cache_before, online_teacher_cache.snapshot()
                )
                for name, value in cache_delta.items():
                    stats[f"teacher_cache_{name}"] += int(value)
            else:
                cross_view_teacher_featmaps = teacher_forward(image_batch)

    loss_kw = _pair_loss_kwargs(args)
    loss_kw["profile_loss_stage_timing"] = bool(timer.enabled)
    with timer.stage("readout_loss"):
        with amp_autocast(args, device):
            loss_dict = compute_avg_feature_batch_loss(
                featmaps,
                [supervision for _sample, supervision in pair_items],
                [view_image_hw(sample, "0") for sample, _ in pair_items],
                [view_image_hw(sample, "1") for sample, _ in pair_items],
                teacher_feature_maps=cross_view_teacher_featmaps,
                collect_diagnostics=bool(collect_diagnostics),
                **loss_kw,
            )
    if collect_diagnostics:
        _accumulate_batch_loss_stats(stats, loss_dict)

    batch_loss = loss_dict["loss"]
    pair_weight = float(len(pair_items)) / float(
        max(int(grad_accum_steps), 1)
    )
    backward_loss = batch_loss * pair_weight
    with timer.stage("backward"):
        backward_loss.backward()
    timing_metrics = timer.metrics()
    if timing_metrics:
        stats["timing_steps"] = 1
        for stage in (
            "supervision",
            "student_forward",
            "teacher_forward",
            "readout_loss",
            "backward",
        ):
            stats[f"time_{stage}_sum"] = float(
                timing_metrics.get(f"time_{stage}", 0.0)
            )
    return float(batch_loss.detach().cpu()), stats, len(pair_items)


def train_one_epoch(
    model,
    data_loader,
    optimizer,
    match_cache,
    device,
    epoch,
    args,
    *,
    metrics_logger: TrainingMetricsLogger = None,
    global_step_offset: int = 0,
    cross_view_teacher_model=None,
    geometry_cache: Optional[DepthGeometryCache] = None,
    online_teacher_cache: Optional[OnlineTeacherFeatureCache] = None,
):
    model.train()
    if cross_view_teacher_model is not None:
        cross_view_teacher_model.eval()
    sampler = getattr(data_loader, "sampler", None)
    if sampler is not None and hasattr(sampler, "set_epoch"):
        sampler_epoch = int(epoch) + int(
            getattr(args, "sampler_epoch_offset", 0)
        )
        if sampler_epoch < 0:
            raise ValueError("--sampler_epoch_offset must keep sampler epoch >= 0")
        sampler.set_epoch(sampler_epoch)

    running_loss = 0.0
    step_count = 0
    accum_loss_sum = 0.0
    accum_loss_count = 0
    last_opt_step_loss = None
    optimizer_step_count = 0
    optimizer_window_stats = init_stats()
    optimizer_scene_exposure = Counter()
    optimizer_bin_exposure = Counter()
    log_window_stats = init_stats()
    accum_steps = max(int(args.grad_accum_steps), 1)
    accum_counter = 0
    accum_pair_count = 0
    optimizer.zero_grad(set_to_none=True)
    prev_iter_end = time.perf_counter()
    log_step_time_sum = 0.0
    log_data_time_sum = 0.0
    log_time_count = 0
    defer_ddp_sync = (
        bool(getattr(args, "ddp_accumulation_no_sync", False))
        and isinstance(model, DDP)
        and accum_steps > 1
    )
    deferred_gradients_pending = False
    step_metrics_enabled = not bool(getattr(args, "no_train_metrics_log", False))
    lightweight_diagnostics = bool(
        getattr(args, "lightweight_train_diagnostics", False)
    )

    def global_exposure() -> Dict[str, Dict[str, int]]:
        local = {
            "scene_counts": dict(optimizer_scene_exposure),
            "overlap_bin_counts": dict(optimizer_bin_exposure),
        }
        if not dist.is_available() or not dist.is_initialized():
            return local
        gathered = [None for _ in range(dist.get_world_size())]
        dist.all_gather_object(gathered, local)
        return merge_pair_exposure_counts(gathered)

    for step, samples in enumerate(data_loader):
        if (
            int(getattr(args, "max_optimizer_steps", 0)) > 0
            and global_step_offset + optimizer_step_count
            >= int(args.max_optimizer_steps)
        ):
            break
        iter_start = time.perf_counter()
        if step_metrics_enabled:
            batch_exposure = pair_exposure_counts(samples)
            optimizer_scene_exposure.update(batch_exposure["scene_counts"])
            optimizer_bin_exposure.update(
                batch_exposure["overlap_bin_counts"]
            )
        data_time = iter_start - prev_iter_end
        optimizer_global_step = global_step_offset + optimizer_step_count
        defer_this_backward = defer_ddp_sync and accum_counter + 1 < accum_steps
        collect_step_diagnostics = (
            not lightweight_diagnostics
            or (step + 1) % max(int(args.log_interval), 1) == 0
        )
        sync_context = model.no_sync() if defer_this_backward else nullcontext()
        with sync_context:
            batch_loss, stats, n_valid = train_step(
                model,
                samples,
                match_cache,
                device,
                args,
                grad_accum_steps=accum_steps,
                cross_view_teacher_model=cross_view_teacher_model,
                global_step=optimizer_global_step,
                geometry_cache=geometry_cache,
                collect_diagnostics=collect_step_diagnostics,
                online_teacher_cache=online_teacher_cache,
            )
        if step_metrics_enabled:
            merge_step_stats(optimizer_window_stats, stats)
        if collect_step_diagnostics:
            merge_step_stats(log_window_stats, stats)
        if batch_loss is not None:
            running_loss += batch_loss
            step_count += 1
            accum_loss_sum += batch_loss
            accum_loss_count += 1

        if n_valid > 0:
            accum_counter += 1
            accum_pair_count += int(n_valid)
            deferred_gradients_pending = defer_this_backward

        if accum_counter >= accum_steps:
            if deferred_gradients_pending:
                raise RuntimeError(
                    "DDP accumulation reached an optimizer boundary with "
                    "unsynchronized gradients."
                )
            gradient_scale = pair_average_gradient_scale(
                accum_steps, accum_pair_count
            )
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(gradient_scale)
            optimizer_timer = StageTimer(
                enabled=int(stats.get("timing_steps", 0)) > 0,
                device=device,
            )
            with optimizer_timer.stage("optimizer"):
                set_optimizer_learning_rate(
                    optimizer,
                    args,
                    next_global_step=(
                        global_step_offset + optimizer_step_count + 1
                    ),
                )
                optimizer.step()
            optimizer_elapsed = optimizer_timer.metrics().get(
                "time_optimizer", 0.0
            )
            if step_metrics_enabled:
                optimizer_window_stats["time_optimizer_sum"] += optimizer_elapsed
                optimizer_window_stats["optimizer_timing_steps"] += int(
                    optimizer_elapsed > 0
                )
            log_window_stats["time_optimizer_sum"] += optimizer_elapsed
            log_window_stats["optimizer_timing_steps"] += int(
                optimizer_elapsed > 0
            )
            optimizer_step_count += 1
            completed_global_step = global_step_offset + optimizer_step_count
            save_optimizer_step_checkpoint(
                model,
                optimizer,
                epoch=epoch,
                global_step=completed_global_step,
                args=args,
            )
            optimizer.zero_grad(set_to_none=True)
            accum_counter = 0
            accum_pair_count = 0
            local_opt_step_loss = accum_loss_sum / max(accum_loss_count, 1)
            accum_loss_sum = 0.0
            accum_loss_count = 0
            epoch_avg_loss = running_loss / max(step_count, 1)
            if step_metrics_enabled:
                reduced_optimizer_stats = reduce_stats_across_ranks(
                    optimizer_window_stats,
                    device,
                )
                finalized_optimizer_stats = finalize_stats(reduced_optimizer_stats)
                exposure = global_exposure()
                last_opt_step_loss = finalized_optimizer_stats["loss"]
                global_epoch_avg_loss = mean_scalar_across_ranks(
                    epoch_avg_loss, device
                )
                if metrics_logger is not None and is_main_process():
                    metrics_logger.record(
                        global_step=completed_global_step,
                        epoch=epoch,
                        step_in_epoch=step + 1,
                        stats=finalized_optimizer_stats,
                        batch_loss=finalized_optimizer_stats["loss"],
                        avg_loss=global_epoch_avg_loss,
                        exposure=exposure,
                    )
            else:
                last_opt_step_loss = local_opt_step_loss
            if step_metrics_enabled:
                optimizer_window_stats = init_stats()
                optimizer_scene_exposure.clear()
                optimizer_bin_exposure.clear()

        iter_end = time.perf_counter()
        step_time = iter_end - iter_start
        prev_iter_end = iter_end
        log_step_time_sum += step_time
        log_data_time_sum += data_time
        log_time_count += 1
        should_log = (step + 1) % args.log_interval == 0
        reduced_log_stats = (
            reduce_stats_across_ranks(log_window_stats, device)
            if should_log
            else None
        )
        global_epoch_avg_loss = (
            mean_scalar_across_ranks(
                running_loss / max(step_count, 1),
                device,
            )
            if should_log
            else None
        )
        if is_main_process() and should_log:
            epoch_avg_loss = global_epoch_avg_loss
            window_step_time = log_step_time_sum / max(log_time_count, 1)
            window_data_time = log_data_time_sum / max(log_time_count, 1)
            opt_step_loss = last_opt_step_loss if last_opt_step_loss is not None else 0.0
            log_stats = finalize_stats(reduced_log_stats)
            window_loss = log_stats["loss"]
            geom_suffix = f" geom_q={log_stats.get('geom_queries', 0)}"
            if log_stats.get("matches_before_contrast_validity", 0) > 0:
                geom_suffix += (
                    f" contrast_valid={int(log_stats['matches_contrast_valid'])}/"
                    f"{int(log_stats['matches_before_contrast_validity'])}"
                )
            if log_stats.get("skipped_missing_instance", 0) > 0:
                geom_suffix += f" skip_inst={int(log_stats['skipped_missing_instance'])}"
            patch_suffix = ""
            if bool(getattr(args, "deduplicate_patch_pairs", False)):
                patch_suffix = (
                    f" patch_unique={log_stats['unique_patch_pairs_per_valid_pair']:.1f}"
                    f" patch_keep={log_stats['patch_pair_keep_ratio']:.3f}"
                )
            accum_suffix = ""
            if accum_steps > 1:
                accum_suffix = (
                    f" opt_step={optimizer_step_count} "
                    f"accum={min(accum_counter, accum_steps)}/{accum_steps}"
                )
            timing_suffix = ""
            if int(log_stats.get("timing_steps", 0)) > 0:
                timing_suffix = (
                    f" stages_sup/sf/tf/loss/bw/opt="
                    f"{log_stats['time_supervision']:.3f}/"
                    f"{log_stats['time_student_forward']:.3f}/"
                    f"{log_stats['time_teacher_forward']:.3f}/"
                    f"{log_stats['time_readout_loss']:.3f}/"
                    f"{log_stats['time_backward']:.3f}/"
                    f"{log_stats.get('time_optimizer', 0.0):.3f}s"
                )
            cache_suffix = ""
            cache_requests = int(log_stats.get("teacher_cache_requests", 0))
            if cache_requests > 0:
                cache_hits = int(log_stats.get("teacher_cache_memory_hits", 0)) + int(
                    log_stats.get("teacher_cache_disk_hits", 0)
                )
                cache_suffix = (
                    f" teacher_cache_hit={cache_hits}/{cache_requests}"
                    f" miss={int(log_stats.get('teacher_cache_misses', 0))}"
                )
            print(
                f"epoch={epoch} step={step + 1} avg_loss={epoch_avg_loss:.6f} "
                f"window_loss={window_loss:.6f} opt_step_loss={opt_step_loss:.6f} "
                f"lr={optimizer.param_groups[0]['lr']:.8g} "
                f"step_time={window_step_time:.3f}s data_time={window_data_time:.3f}s"
                f"{timing_suffix} "
                f"loss_mode={args.loss_mode} "
                f"valid={int(log_stats['valid_pairs'])}/{int(log_stats['num_pairs'])} "
                f"matches={log_stats['matches_per_valid_pair']:.1f}"
                f"{geom_suffix}{patch_suffix}{accum_suffix}{cache_suffix} "
                f"cos={log_stats['mean_similarity']:.4f} "
                f"anchor_cos={log_stats['mean_anchor_similarity']:.4f} "
                f"top1={log_stats['retrieval_top1']:.4f} "
                f"recall5={log_stats['retrieval_recall5']:.4f}",
                flush=True,
            )
            log_window_stats = init_stats()
            log_step_time_sum = 0.0
            log_data_time_sum = 0.0
            log_time_count = 0

    optimizer_steps = ddp_consistent_optimizer_steps(optimizer_step_count, device)
    return running_loss / max(step_count, 1), optimizer_steps


def main(args):
    if getattr(args, "distributed", False):
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
    else:
        device = torch.device(args.device)
    with amp_autocast(args, device):
        pass

    torch.manual_seed(args.seed + get_rank())
    warmup_torch_linalg(device)

    output_dir = Path(args.output_dir)
    if is_main_process():
        output_dir.mkdir(parents=True, exist_ok=True)
    if getattr(args, "distributed", False):
        dist.barrier(device_ids=[int(args.gpu)])

    student_checkpoint = (
        str(getattr(args, "student_initial_checkpoint", "")).strip()
        or str(args.pretrained_checkpoint).strip()
    )
    model_name = resolve_model_name(args.model_name, student_checkpoint)
    if is_main_process():
        print(
            "model_initialization_protocol: "
            f"student={student_checkpoint or 'timm_pretrained'} "
            f"fixed_teacher={args.pretrained_checkpoint or 'timm_pretrained'}",
            flush=True,
        )
    model = build_2d_model(
        model_name=model_name,
        checkpoint_path=student_checkpoint or None,
        dinov3_local_repo=args.dinov3_local_repo,
        dinov3_local_zip=args.dinov3_local_zip,
        dinov3_extract_dir=args.dinov3_extract_dir,
    ).to(device)
    configure_finetuning(
        model,
        mode=args.finetune_mode,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        last_blocks=args.lora_last_blocks,
        lora_target=args.lora_target,
        train_norm=args.train_norm,
    )
    configure_feature_adapter(
        model,
        feature_head=args.feature_head,
        hidden_dim=args.adapter_hidden_dim,
        scale=args.adapter_scale,
    )
    enable_dense_feature_forward(model)
    model.to(device)

    if getattr(args, "distributed", False):
        model = DDP(
            model,
            device_ids=[args.gpu],
            output_device=args.gpu,
            find_unused_parameters=ddp_find_unused_parameters(args),
        )

    cross_view_teacher_model = freeze_fixed_teacher(
        build_2d_model(
            model_name=model_name,
            checkpoint_path=args.pretrained_checkpoint or None,
            dinov3_local_repo=args.dinov3_local_repo,
            dinov3_local_zip=args.dinov3_local_zip,
            dinov3_extract_dir=args.dinov3_extract_dir,
        ).to(device)
    )
    enable_dense_feature_forward(cross_view_teacher_model)

    online_teacher_cache = None
    online_teacher_cache_dir = str(
        getattr(args, "online_teacher_cache_dir", "")
    ).strip()
    if online_teacher_cache_dir:
        checkpoint_path = Path(str(args.pretrained_checkpoint)).resolve()
        checkpoint_stat = checkpoint_path.stat()
        cache_signature_payload = {
            "schema": 1,
            "model_name": str(args.model_name),
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_size": int(checkpoint_stat.st_size),
            "checkpoint_mtime_ns": int(checkpoint_stat.st_mtime_ns),
            "amp_dtype": str(args.amp_dtype),
            "input_normalization": "ADE_MEAN_STD_v1",
            "dense_resize": "floor_to_patch_stride_bilinear_align_corners_default",
            "feature_layer": "last_intermediate_feature_map",
            "patch_size": int(args.patch_size),
        }
        cache_signature = hashlib.sha256(
            json.dumps(
                cache_signature_payload, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()
        online_teacher_cache = OnlineTeacherFeatureCache(
            online_teacher_cache_dir,
            signature=cache_signature,
            memory_limit_bytes=int(
                float(args.online_teacher_cache_memory_gb) * (1024**3)
            ),
            disk_limit_bytes=int(
                float(args.online_teacher_cache_disk_gb) * (1024**3)
            ),
            verification_batches=int(args.online_teacher_cache_verify_batches),
            rank=get_rank(),
        )

    trainable_parameters = sum(parameter.numel() for parameter in unwrap_model(model).parameters() if parameter.requires_grad)
    total_parameters = sum(parameter.numel() for parameter in unwrap_model(model).parameters())
    readout = FeatureReadoutConfig.from_namespace(args)
    if is_main_process():
        print(
            f"supervision=depth loss={args.loss_mode} "
            f"readout={readout.alignment} "
            f"finetune_mode={args.finetune_mode} "
            f"lora_rank={args.lora_rank} lora_alpha={args.lora_alpha} "
            f"lora_target={args.lora_target} "
            f"trainable={trainable_parameters} total={total_parameters}"
        )
        print(
            f"teacher_stopgrad: target_mode={args.teacher_stopgrad_target} "
            "teacher=fixed_pretrained"
        )
        print(
            f"batch_size={args.batch_size} epochs={args.epochs} "
            f"checkpoint_save_mode={args.checkpoint_save_mode} "
            f"lightweight_train_diagnostics={args.lightweight_train_diagnostics} "
            f"offline_pair_sampling={args.offline_pair_sampling} "
            f"offline_pair_samples_per_epoch={args.offline_pair_samples_per_epoch} "
            f"grad_accum_steps={args.grad_accum_steps} world_size={get_world_size()} "
            f"effective_pair_batch≈{effective_pair_batch(args)}"
        )

    dataset_train = build_pair_dataset("train", args)
    train_sampler = None
    if (
        str(args.offline_pair_sampling) == "uniform"
        and int(args.offline_pair_samples_per_epoch) > 0
    ):
        train_sampler = UniformDistributedSampler(
            len(dataset_train),
            num_replicas=get_world_size(),
            rank=get_rank(),
            seed=args.seed,
            samples_per_epoch=args.offline_pair_samples_per_epoch,
        )
    elif getattr(args, "distributed", False):
        train_sampler = DistributedSampler(dataset_train, shuffle=True)
    data_loader_train = DataLoader(
        dataset_train,
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=args.num_workers,
        collate_fn=pair_batch_collator,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    requested_epoch_samples = int(args.offline_pair_samples_per_epoch)
    if requested_epoch_samples > 0:
        rank_samples = requested_epoch_samples // get_world_size()
        expected_steps_per_epoch = math.ceil(rank_samples / args.batch_size)
        if len(data_loader_train) != expected_steps_per_epoch:
            raise RuntimeError(
                "offline_pair_samples_per_epoch was not honored: "
                f"requested_global_samples={requested_epoch_samples}, "
                f"expected_steps={expected_steps_per_epoch}, "
                f"actual_steps={len(data_loader_train)}"
            )

    validate_learning_rate_schedule(args)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in unwrap_model(model).parameters() if parameter.requires_grad),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    if is_main_process():
        print(
            "learning_rate_schedule="
            f"{args.lr_schedule} base_lr={args.lr:.8g} "
            f"decay_start_step={args.lr_decay_start_step} "
            f"total_steps={args.max_optimizer_steps} min_lr={args.min_lr:.8g}",
            flush=True,
        )
    match_cache = SiftMatchCache(args.sift_cache_dir)
    geometry_cache = DepthGeometryCache(
        args.depth_geometry_cache_dir,
        miss_policy=args.depth_geometry_cache_miss_policy,
    )

    metrics_logger = TrainingMetricsLogger(
        output_dir,
        enabled=is_main_process() and not args.no_train_metrics_log,
        log_filename=args.train_metrics_log,
        truncate_existing=args.truncate_train_metrics_log,
    )

    start_time = time.time()
    global_step = 0
    no_progress_epochs = 0
    epoch = 0
    try:
        for epoch in range(args.epochs):
            train_loss, optimizer_steps = train_one_epoch(
                model,
                data_loader_train,
                optimizer,
                match_cache,
                device,
                epoch,
                args,
                metrics_logger=metrics_logger if metrics_logger.enabled else None,
                global_step_offset=global_step,
                cross_view_teacher_model=cross_view_teacher_model,
                geometry_cache=geometry_cache,
                online_teacher_cache=online_teacher_cache,
            )
            optimizer_steps = ddp_consistent_optimizer_steps(
                optimizer_steps,
                device,
            )
            no_progress_epochs = update_no_progress_epochs(
                no_progress_epochs,
                optimizer_steps=optimizer_steps,
                limit=args.max_no_progress_epochs,
            )
            global_step += optimizer_steps
            checkpoint_path = output_dir / f"checkpoint{epoch:04}.pth"
            if str(args.checkpoint_save_mode) == "full_and_merged":
                checkpoint = {
                    "model": unwrap_model(model).state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch,
                    "global_step": global_step,
                    "args": args,
                }
                save_on_master(checkpoint, checkpoint_path)
            if is_main_process():
                merged_path = output_dir / f"checkpoint{epoch:04}_merged.pth"
                if args.finetune_mode == "lora":
                    step_merged_path = (
                        output_dir / f"checkpoint_step{int(global_step):06d}_merged.pth"
                    )
                    if step_merged_path.is_file():
                        link_or_copy_checkpoint(step_merged_path, merged_path)
                    else:
                        torch.save(
                            merged_lora_state_dict(unwrap_model(model)),
                            merged_path,
                        )
                    print(
                        f"epoch={epoch} optimizer_steps={optimizer_steps} "
                        f"global_step={global_step} train_loss={train_loss:.6f} "
                        f"save_mode={args.checkpoint_save_mode} merged={merged_path}"
                    )
                else:
                    print(
                        f"epoch={epoch} optimizer_steps={optimizer_steps} "
                        f"global_step={global_step} train_loss={train_loss:.6f} "
                        f"save_mode={args.checkpoint_save_mode} saved={checkpoint_path}"
                    )
            if int(args.max_optimizer_steps) > 0 and global_step >= int(
                args.max_optimizer_steps
            ):
                break
        if is_main_process() and args.finetune_mode == "lora":
            final_path = output_dir / "checkpoint_final_merged.pth"
            epoch_path = output_dir / f"checkpoint{epoch:04}_merged.pth"
            step_path = output_dir / f"checkpoint_step{int(global_step):06d}_merged.pth"
            if epoch_path.is_file():
                link_or_copy_checkpoint(epoch_path, final_path)
            elif step_path.is_file():
                link_or_copy_checkpoint(step_path, final_path)
            else:
                torch.save(
                    merged_lora_state_dict(unwrap_model(model)), final_path
                )
    finally:
        metrics_logger.close()
    if is_main_process():
        print(f"TRAINING_GLOBAL_STEP={global_step}")
        print(f"Training time {datetime.timedelta(seconds=int(time.time() - start_time))}")


if __name__ == "__main__":
    import sys

    parser = argparse.ArgumentParser(
        "BridgeView correspondence training", parents=[get_args_parser()]
    )
    cli_argv = sys.argv[1:]
    parsed_args = parser.parse_args(cli_argv)
    ensure_local_rank_env(parsed_args)

    try:
        if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
            validate_distributed_cuda_mapping(
                local_rank=int(os.environ["LOCAL_RANK"]),
                local_world_size=int(
                    os.environ.get(
                        "LOCAL_WORLD_SIZE", str(torch.cuda.device_count())
                    )
                ),
                visible_device_count=torch.cuda.device_count(),
            )
        init_distributed_mode(parsed_args)
        run_id = (
            str(parsed_args.run_id).strip()
            or datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        )
        output_dir = os.path.join(
            parsed_args.output_dir, f"{run_id}_{parsed_args.job_name}"
        )
        output_dir_holder = [output_dir if is_main_process() else None]
        if getattr(parsed_args, "distributed", False):
            dist.broadcast_object_list(output_dir_holder, src=0)
        parsed_args.output_dir = output_dir_holder[0]
        main(parsed_args)
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()