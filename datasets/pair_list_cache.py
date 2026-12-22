"""JSONL cache for covisibility pair lists built by ScanNetPPPairs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def pair_cache_enabled(args, *, image_set: str) -> bool:
    del image_set
    return (
        str(getattr(args, "pair_sampling", "sequence")) == "covisibility"
        and bool(getattr(args, "pair_cache_dir", ""))
    )


def pair_cache_path(args, *, image_set: str, sample_list: str) -> Path:
    cache_dir = Path(args.pair_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{image_set}_{Path(sample_list).stem}.jsonl"


def pair_cache_meta(args, *, image_set: str, sample_list: str) -> Dict[str, Any]:
    return {
        "type": "meta",
        "image_set": image_set,
        "sample_list": str(sample_list),
        "dataset_root": str(args.dataset_root),
        "pair_sampling": getattr(args, "pair_sampling", "covisibility"),
        "pair_stride": int(getattr(args, "pair_stride", 1)),
        "pair_candidate_count": int(getattr(args, "pair_candidate_count", 20)),
        "pair_topk": int(getattr(args, "pair_topk", 1)),
        "num_positive_views": int(getattr(args, "num_positive_views", 1)),
        "min_overlap": float(getattr(args, "min_overlap", 0.05)),
        "overlap_stride": int(getattr(args, "overlap_stride", 32)),
        "depth_consistency": float(getattr(args, "depth_consistency", 0.05)),
        "depth_dir_name": str(getattr(args, "depth_dir_name", "render_depth")),
        "sequence_sort_order": str(getattr(args, "sequence_sort_order", "metadata")),
    }


def _sample_record(sample: Dict[str, Any]) -> Dict[str, Any]:
    record = {
        "scene_name": str(sample["scene_name"]),
        "image_id": str(sample["image_id"]),
        "rgb_path": str(sample["rgb_path"]),
        "depth_path": str(sample["depth_path"]),
    }
    if "overlap" in sample:
        record["overlap"] = float(sample["overlap"])
    return record


def _sample_from_record(record: Dict[str, Any], root: Path) -> Dict[str, Any]:
    rgb_path = Path(record["rgb_path"])
    depth_path = Path(record["depth_path"])
    if not rgb_path.is_absolute():
        rgb_path = root / rgb_path
    if not depth_path.is_absolute():
        depth_path = root / depth_path
    sample = {
        "scene_name": str(record["scene_name"]),
        "image_id": str(record["image_id"]),
        "rgb_path": rgb_path,
        "depth_path": depth_path,
    }
    if "overlap" in record:
        sample["overlap"] = float(record["overlap"])
    return sample


def save_pairs_to_cache(
    pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]],
    cache_path: Path,
    meta: Optional[Dict[str, Any]],
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as handle:
        if meta is not None:
            handle.write(json.dumps(meta, ensure_ascii=False) + "\n")
        for source, target in pairs:
            positive_targets = []
            for positive in source.get("positive_targets", [target]):
                positive_targets.append(_sample_record(positive))
            record = {
                "type": "pair",
                "source": _sample_record(source),
                "target": _sample_record(target),
                "positive_targets": positive_targets,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_pairs_from_cache(
    cache_path: Path,
    root: Path,
    meta: Optional[Dict[str, Any]] = None,
) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    del meta
    pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    with open(cache_path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("type") != "pair":
                continue
            source = _sample_from_record(row["source"], root)
            target = _sample_from_record(row["target"], root)
            positive_targets = [
                _sample_from_record(positive, root) for positive in row.get("positive_targets", [row["target"]])
            ]
            source["positive_targets"] = positive_targets
            pairs.append((source, target))
    return pairs
