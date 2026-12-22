"""Append-only JSONL training metrics (no matplotlib)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Mapping, Optional


class TrainingMetricsLogger:
    """Write one JSON object per line for each training step with a valid loss."""

    METRIC_KEYS = (
        "num_pairs",
        "valid_pairs",
        "matches_after_ransac",
        "matches_after_confidence",
        "matches_before_instance_filter",
        "matches_after_instance_filter",
        "matches_before_contrast_validity",
        "matches_contrast_valid",
        "matches_before_spatial_sampling",
        "matches_after_spatial_sampling",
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
        "geom_queries",
        "skipped_missing_instance",
        "matches_final_supervision_min",
        "matches_final_supervision_max",
        "num_matches",
        "patch_pairs_before",
        "patch_pairs_after",
        "teacher_cache_requests",
        "teacher_cache_misses",
        "teacher_cache_writes",
        "teacher_cache_evictions",
        "teacher_cache_disk_evictions",
        "timing_steps",
        "optimizer_timing_steps",
        "overlap_low_pairs",
        "overlap_mid_pairs",
        "overlap_high_pairs",
        "valid_pair_ratio",
        "spatial_sampling_keep_ratio",
        "token_pair_dedup_keep_fraction",
        "token_endpoint_dedup_keep_fraction",
        "token_endpoint_one_to_one_fraction",
        "spatial_used_cells0_mean",
        "spatial_used_cells1_mean",
        "matches_final_supervision_mean",
        "matches_per_valid_pair",
        "loss",
        "loss_stopgrad",
        "mean_similarity",
        "mean_anchor_similarity",
        "teacher_pair_similarity",
        "student_consensus_similarity",
        "student_pair_gain",
        "consensus_baseline_similarity",
        "consensus_gain",
        "retrieval_candidates_per_valid_pair",
        "retrieval_recall5",
        "patch_pair_keep_ratio",
        "unique_patch_pairs_per_valid_pair",
        "mean_hard_negative_similarity",
        "mean_margin",
        "retrieval_top1",
        "overlap_low_loss_stopgrad",
        "overlap_low_student_pair_gain",
        "overlap_low_consensus_gain",
        "overlap_low_retrieval_top1",
        "overlap_low_retrieval_recall5",
        "overlap_low_mean_margin",
        "overlap_mid_loss_stopgrad",
        "overlap_mid_student_pair_gain",
        "overlap_mid_consensus_gain",
        "overlap_mid_retrieval_top1",
        "overlap_mid_retrieval_recall5",
        "overlap_mid_mean_margin",
        "overlap_high_loss_stopgrad",
        "overlap_high_student_pair_gain",
        "overlap_high_consensus_gain",
        "overlap_high_retrieval_top1",
        "overlap_high_retrieval_recall5",
        "overlap_high_mean_margin",
        "time_supervision",
        "time_student_forward",
        "time_teacher_forward",
        "time_readout_loss",
        "time_backward",
        "time_student_readout",
        "time_teacher_readout",
        "time_teacher_consistency",
        "time_loss_other",
        "time_optimizer",
    )

    def __init__(
        self,
        output_dir: Path,
        *,
        enabled: bool = True,
        log_filename: str = "train_metrics.jsonl",
        truncate_existing: bool = False,
    ):
        self.enabled = enabled
        self.output_dir = Path(output_dir)
        self.log_path = self.output_dir / log_filename
        if not self.enabled:
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if truncate_existing or not self.log_path.exists():
            self.log_path.write_text("", encoding="utf-8")
        print(f"Training metrics log: {self.log_path}")

    def record(
        self,
        *,
        global_step: int,
        epoch: int,
        step_in_epoch: int,
        stats: Dict[str, float],
        batch_loss: Optional[float] = None,
        avg_loss: Optional[float] = None,
        exposure: Optional[Mapping[str, Mapping[str, int]]] = None,
    ) -> None:
        if not self.enabled:
            return
        row = {
            "global_step": int(global_step),
            "epoch": int(epoch),
            "step_in_epoch": int(step_in_epoch),
        }
        if batch_loss is not None:
            row["batch_loss"] = float(batch_loss)
        if avg_loss is not None:
            row["avg_loss"] = float(avg_loss)
        for key in self.METRIC_KEYS:
            if key in stats:
                row[key] = float(stats[key])
        if exposure is not None:
            row["scene_exposure_counts"] = {
                str(name): int(count)
                for name, count in exposure.get("scene_counts", {}).items()
            }
            row["overlap_bin_exposure_counts"] = {
                str(name): int(count)
                for name, count in exposure.get(
                    "overlap_bin_counts", {}
                ).items()
            }
        with open(self.log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    def close(self) -> None:
        pass
