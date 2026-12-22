import json
import math
import re
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import albumentations as A
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from utils.overlap_bins import overlap_bin_name

ADE_MEAN = np.array([123.675, 116.280, 103.530]) / 255
ADE_STD = np.array([58.395, 57.120, 57.375]) / 255

# ScanNet++ scene layouts use different depth folder names.
COMMON_DEPTH_DIR_NAMES = (
    "depths",
    "render_depth",
    "dslr_depth_sem_undistorted_d2",
    "undistorted_depth_d2",
)


def _read_sample_lines(sample_list) -> List[List[str]]:
    lines = []
    with open(sample_list, "r") as f:
        for line in f:
            parts = line.strip().split()
            if parts:
                lines.append(parts)
    return lines


def _scene_and_image_from_rgb_path(rgb_path: Path) -> Tuple[str, str]:
    parts = rgb_path.parts
    if "scenes" in parts:
        idx = parts.index("scenes")
        return parts[idx + 1], rgb_path.stem
    if "dslr_depth_sem_undistorted_d2" in parts:
        idx = parts.index("dslr_depth_sem_undistorted_d2")
        return parts[idx + 1], rgb_path.stem
    if len(parts) >= 3 and parts[-2] in ("images", "undistorted_images_d2"):
        return parts[-3], rgb_path.stem
    raise ValueError(f"Cannot parse scene/image id from path: {rgb_path}")


def _first_existing_path(candidates: Sequence[Path]) -> Optional[Path]:
    for path in candidates:
        if path.exists():
            return path
    return None


def _resolve_existing_file(directory: Path, stem: str, suffixes: Sequence[str]) -> Path:
    for suffix in suffixes:
        candidate = directory / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not find {stem} in {directory}")


def _resolve_instance_file(directory: Path, image_name: str, suffixes: Sequence[str]) -> Path:
    """Resolve legacy and SnD-style instance mask names."""
    stems = [image_name]
    if Path(image_name).suffix == "":
        stems.extend([f"{image_name}.JPG", f"{image_name}.jpg", f"{image_name}.png"])
    for stem in dict.fromkeys(stems):
        for suffix in suffixes:
            candidate = directory / f"{stem}{suffix}"
            if candidate.exists():
                return candidate
    raise FileNotFoundError(f"Could not find {image_name} in {directory}")


def make_pair_transforms():
    return A.Compose([A.Normalize(mean=list(ADE_MEAN), std=list(ADE_STD))])


def _natural_sort_key(text: str):
    """Sort DSC04810 after DSC04809 (not lexicographic DSC048100)."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", str(text))]


def _sort_scene_samples(
    scene_name: str,
    samples: List[Dict],
    *,
    sequence_sort_order: str,
    scene_metadata_loader,
) -> List[Dict]:
    order = str(sequence_sort_order).lower()
    if order == "image_id":
        return sorted(samples, key=lambda item: item["image_id"])
    if order == "natural":
        return sorted(samples, key=lambda item: _natural_sort_key(item["image_id"]))
    # Default: transforms_train.json frame list order (capture sequence in ScanNet++).
    try:
        metadata = scene_metadata_loader(scene_name)
        frame_order = metadata.get("_frame_order", [])
    except FileNotFoundError:
        frame_order = []
    order_index = {stem: idx for idx, stem in enumerate(frame_order)}
    unknown = [item for item in samples if item["image_id"] not in order_index]
    known = [item for item in samples if item["image_id"] in order_index]
    known.sort(key=lambda item: order_index[item["image_id"]])
    unknown.sort(key=lambda item: _natural_sort_key(item["image_id"]))
    if unknown and frame_order:
        print(
            f"warning: scene {scene_name} has {len(unknown)} frames absent from "
            f"transforms_train.json; appending after metadata-ordered frames"
        )
    return known + unknown


def load_raw_rgb_tensor(image_path) -> torch.Tensor:
    image = np.array(Image.open(image_path).convert("RGB"))
    return torch.tensor(image, dtype=torch.float32).permute(2, 0, 1) / 255.0


class ScanNetPPPairs(Dataset):
    """ScanNet++ pair dataset for geometry-supervised DINO fine-tuning."""

    def __init__(
        self,
        root,
        sample_list,
        view_list=None,
        transforms=None,
        *,
        depth_dir_name: str = "render_depth",
        depth_scale: float = 1000.0,
        pair_stride: int = 1,
        pair_sampling: str = "covisibility",
        pair_candidate_count: int = 20,
        pair_topk: int = 1,
        num_positive_views: int = 1,
        min_overlap: float = 0.05,
        overlap_stride: int = 32,
        depth_consistency: float = 0.05,
        allow_missing_view_metadata: bool = False,
        preview_output_dir: str = "",
        preview_per_scene: int = 0,
        minimal_load: bool = False,
        sequence_sort_order: str = "metadata",
        offline_pair_list: str = "",
        image_suffixes: Sequence[str] = (".JPG", ".jpg", ".png"),
        depth_suffixes: Sequence[str] = (".png", ".npy"),
        instance_suffixes: Sequence[str] = (".png", ".npy"),
        load_instance_masks: bool = True,
        skip_missing_instance_pairs: bool = True,
        load_valid_masks: bool = True,
        load_depths: bool = True,
        load_raw_images: bool = True,
        depth_cache_max_items: int = 0,
        prebuilt_pairs: Optional[List[Tuple[Dict, Dict]]] = None,
    ):
        super().__init__()
        self.root = Path(root)
        self.transforms = transforms if transforms is not None else make_pair_transforms()
        self.depth_dir_name = depth_dir_name
        self.depth_scale = depth_scale
        self.pair_stride = pair_stride
        self.image_suffixes = image_suffixes
        self.depth_suffixes = depth_suffixes
        self.instance_suffixes = instance_suffixes
        self.load_instance_masks = bool(load_instance_masks)
        self.skip_missing_instance_pairs = bool(skip_missing_instance_pairs)
        self.load_valid_masks = bool(load_valid_masks)
        self.load_depths = bool(load_depths)
        self.load_raw_images = bool(load_raw_images)
        self.depth_cache_max_items = max(int(depth_cache_max_items), 0)
        self.pair_sampling = pair_sampling
        self.pair_candidate_count = pair_candidate_count
        self.pair_topk = pair_topk
        self.num_positive_views = max(1, num_positive_views)
        self.min_overlap = min_overlap
        self.overlap_stride = overlap_stride
        self.depth_consistency = depth_consistency
        self.allow_missing_view_metadata = allow_missing_view_metadata
        self.preview_output_dir = Path(preview_output_dir) if preview_output_dir else None
        self.preview_per_scene = max(0, int(preview_per_scene))
        self.minimal_load = minimal_load
        self.sequence_sort_order = str(sequence_sort_order).lower()
        self.offline_pair_list = str(offline_pair_list or "")
        self.preview_global_index = 0
        if self.preview_output_dir is not None:
            (self.preview_output_dir / "pair_preview").mkdir(parents=True, exist_ok=True)
            self.preview_summary_path = self.preview_output_dir / "pair_summary.jsonl"
            self.preview_summary_path.write_text("", encoding="utf-8")
        else:
            self.preview_summary_path = None
        self.view_dict: Optional[Dict] = None
        if view_list:
            self.view_dict = np.load(view_list, allow_pickle=True).tolist()
        self.scene_metadata: Dict[str, Dict] = {}
        self.depth_cache: OrderedDict[Path, np.ndarray] = OrderedDict()

        if prebuilt_pairs is not None:
            self.pairs = list(prebuilt_pairs)
            return

        grouped: Dict[str, List[Dict]] = defaultdict(list)
        for parts in _read_sample_lines(sample_list):
            sample = self._parse_sample(parts)
            grouped[sample["scene_name"]].append(sample)

        self.pairs: List[Tuple[Dict, Dict]] = []
        if self.pair_sampling == "offline":
            if not self.offline_pair_list:
                raise ValueError("--pair_sampling offline requires --offline_pair_list")
            self.pairs = self._load_offline_pairs(grouped)
            return
        for scene_name, samples in grouped.items():
            samples = _sort_scene_samples(
                scene_name,
                samples,
                sequence_sort_order=self.sequence_sort_order,
                scene_metadata_loader=self._load_scene_metadata,
            )
            if self.pair_sampling == "covisibility":
                scene_pairs = self._build_covisible_pairs(scene_name, samples)
                self.pairs.extend(scene_pairs)
                self._save_scene_pair_preview(scene_name, scene_pairs)
            else:
                scene_pairs = []
                for idx in range(0, max(0, len(samples) - pair_stride)):
                    positive_targets = [
                        samples[target_idx]
                        for target_idx in range(idx + pair_stride, min(len(samples), idx + pair_stride + self.num_positive_views))
                    ]
                    anchor = {**samples[idx], "positive_targets": positive_targets}
                    scene_pairs.append((anchor, positive_targets[0]))
                self.pairs.extend(scene_pairs)
                self._save_scene_pair_preview(scene_name, scene_pairs)
            self.depth_cache.clear()

    @staticmethod
    def _offline_pair_files(path_like: str) -> List[Path]:
        path = Path(path_like)
        if path.is_file():
            if path.name == "manifest.jsonl":
                pair_files = []
                with open(path, "r", encoding="utf-8") as handle:
                    for line in handle:
                        line = line.strip()
                        if not line:
                            continue
                        row = json.loads(line)
                        if row.get("type") != "scene" or not row.get("pair_file"):
                            continue
                        pair_file = Path(str(row["pair_file"]))
                        if not pair_file.is_absolute():
                            pair_file = path.parent / pair_file
                        pair_files.append(pair_file)
                if not pair_files:
                    raise ValueError(f"Offline pair manifest contains no scene pair files: {path}")
                return pair_files
            return [path]
        if path.is_dir():
            files = sorted(file for file in path.glob("*.jsonl") if file.name != "manifest.jsonl")
            if files:
                return files
        raise FileNotFoundError(f"No offline pair JSONL files found at {path}")

    def _load_offline_pairs(self, grouped: Dict[str, List[Dict]]) -> List[Tuple[Dict, Dict]]:
        lookup = {}
        for scene_name, samples in grouped.items():
            for sample in samples:
                lookup[(scene_name, sample["image_id"])] = sample

        pairs: List[Tuple[Dict, Dict]] = []
        for pair_file in self._offline_pair_files(self.offline_pair_list):
            with open(pair_file, "r", encoding="utf-8") as handle:
                for line_no, line in enumerate(handle, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    row_type = row.get("type", "pair")
                    if row_type != "pair":
                        continue
                    scene_name = str(row["scene_name"])
                    source_id = str(row["source_image_id"])
                    target_id = str(row["target_image_id"])
                    overlap = float(row.get("overlap", 0.0))
                    expected_bin = overlap_bin_name(overlap)
                    declared_bin = str(row.get("overlap_bin", "") or expected_bin)
                    if declared_bin != expected_bin:
                        raise ValueError(
                            f"Offline pair {pair_file}:{line_no} has overlap={overlap:.6f} "
                            f"but overlap_bin={declared_bin!r}; expected {expected_bin!r}"
                        )
                    try:
                        source = lookup[(scene_name, source_id)]
                        target = lookup[(scene_name, target_id)]
                    except KeyError as exc:
                        raise KeyError(
                            f"Offline pair {pair_file}:{line_no} references a view absent from sample_list: {exc}"
                        ) from exc

                    target_payload = {
                        **target,
                        "overlap": overlap,
                        "overlap_bin": expected_bin,
                        "temporal_delta": int(row.get("temporal_delta", 0)),
                        "translation_m": float(row.get("translation_m", 0.0)),
                        "rotation_deg": float(row.get("rotation_deg", 0.0)),
                        "score": float(row.get("score", 0.0)),
                    }
                    positive_targets = []
                    for positive_id in row.get("positive_target_ids", [target_id]):
                        positive = lookup.get((scene_name, str(positive_id)))
                        if positive is not None:
                            positive_targets.append(
                                {
                                    **positive,
                                    "overlap": overlap,
                                    "overlap_bin": expected_bin,
                                    "temporal_delta": int(row.get("temporal_delta", 0)),
                                    "translation_m": float(row.get("translation_m", 0.0)),
                                    "rotation_deg": float(row.get("rotation_deg", 0.0)),
                                    "score": float(row.get("score", 0.0)),
                                }
                            )
                    if not positive_targets:
                        positive_targets = [target_payload]
                    anchor = {
                        **source,
                        "overlap": overlap,
                        "overlap_bin": expected_bin,
                        "temporal_delta": int(row.get("temporal_delta", 0)),
                        "positive_targets": positive_targets,
                    }
                    pairs.append((anchor, target_payload))
        print(f"Loaded {len(pairs)} offline view pairs from {self.offline_pair_list}")
        return pairs

    def _parse_sample(self, parts: List[str]) -> Dict:
        if len(parts) >= 2:
            rgb_rel = Path(parts[0])
            depth_rel = Path(parts[1])
            scene_name, image_id = _scene_and_image_from_rgb_path(rgb_rel)
            return {
                "scene_name": scene_name,
                "image_id": image_id,
                "rgb_path": self.root / rgb_rel,
                "depth_path": self.root / depth_rel,
            }

        sample_id = parts[0]
        scene_name, image_id = sample_id.split("_", 1)
        return {
            "scene_name": scene_name,
            "image_id": image_id,
            "rgb_path": _resolve_existing_file(
                self._scene_images_dir(scene_name),
                image_id,
                self.image_suffixes,
            ),
            "depth_path": _resolve_existing_file(
                self._scene_depth_dir(scene_name),
                image_id,
                self.depth_suffixes,
            ),
        }

    def _scene_images_dir(self, scene_name: str) -> Path:
        candidates = [
            self.root / "scenes" / scene_name / "images",
            self.root / scene_name / "images",
        ]
        return _first_existing_path(candidates) or candidates[0]

    def _scene_depth_dir(self, scene_name: str) -> Path:
        dir_names = [self.depth_dir_name]
        for name in COMMON_DEPTH_DIR_NAMES:
            if name not in dir_names:
                dir_names.append(name)

        for dir_name in dir_names:
            candidates = [
                self.root / "scenes" / scene_name / dir_name,
                self.root / scene_name / dir_name,
                self.root / dir_name / scene_name,
            ]
            found = _first_existing_path(candidates)
            if found is not None:
                return found
        return self.root / "scenes" / scene_name / self.depth_dir_name

    def __len__(self):
        return len(self.pairs)

    def pair_overlaps(self) -> List[float]:
        return [float(source.get("overlap", 0.0)) for source, _target in self.pairs]

    def pair_scene_names(self) -> List[str]:
        """Return the scene aligned with each pair index."""
        return [str(source["scene_name"]) for source, _target in self.pairs]

    def _load_image(self, image_path: Path) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        image = np.array(Image.open(image_path).convert("RGB"))
        raw_image = (
            None
            if self.minimal_load or not self.load_raw_images
            else torch.tensor(image, dtype=torch.float32).permute(2, 0, 1) / 255.0
        )
        if self.transforms is not None:
            image = self.transforms(image=image)["image"]
        return torch.tensor(image, dtype=torch.float32).permute(2, 0, 1), raw_image

    def _load_mask(self, scene_name: str, image_name: str) -> torch.Tensor:
        candidate_dirs = [
            self.root / scene_name / "masks",
            self.root / "scenes" / scene_name / "masks",
        ]
        mask_dir = next((path for path in candidate_dirs if path.exists()), None)
        if mask_dir is None:
            return torch.ones(1, 1, 1, dtype=torch.float32)
        mask_path = _resolve_existing_file(mask_dir, image_name, (".png", ".jpg", ".JPG"))
        mask = np.array(Image.open(mask_path).convert("L"), dtype=np.float32) / 255.0
        return torch.tensor(mask, dtype=torch.float32).unsqueeze(0)

    def _load_instance_mask(self, scene_name: str, image_name: str) -> torch.Tensor:
        candidate_dirs = [
            self.root / scene_name / "instance_segmentation",
            self.root / "scenes" / scene_name / "instance_segmentation",
            self.root / scene_name / "instance_segmentation_anon_backup",
            self.root / "scenes" / scene_name / "instance_segmentation_anon_backup",
            self.root / scene_name / "instance_segmentation_link_backup",
            self.root / "scenes" / scene_name / "instance_segmentation_link_backup",
        ]
        mask_dir = next((path for path in candidate_dirs if path.exists()), None)
        if mask_dir is None:
            raise FileNotFoundError(
                f"Could not find an instance-mask directory for "
                f"{scene_name}/{image_name}"
            )
        mask_path = _resolve_instance_file(mask_dir, image_name, self.instance_suffixes)
        if mask_path.suffix == ".npy":
            instance = np.load(mask_path)
        else:
            instance = np.array(Image.open(mask_path))
        if instance.ndim == 3:
            instance = instance[..., 0]
        return torch.tensor(instance.astype(np.int64), dtype=torch.long).unsqueeze(0)

    def _read_depth_numpy(self, depth_path: Path) -> np.ndarray:
        if depth_path.suffix == ".npy":
            depth = np.load(depth_path).astype(np.float32)
        else:
            depth = np.array(Image.open(depth_path), dtype=np.float32)
        if self.depth_scale > 0:
            depth = depth / self.depth_scale
        return depth

    def _load_depth(self, depth_path: Path) -> torch.Tensor:
        # Training workers should not retain every depth map across epochs.
        return torch.tensor(self._read_depth_numpy(depth_path), dtype=torch.float32)

    def _load_depth_numpy(self, depth_path: Path) -> np.ndarray:
        if depth_path in self.depth_cache:
            depth = self.depth_cache.pop(depth_path)
            self.depth_cache[depth_path] = depth
            return depth
        depth = self._read_depth_numpy(depth_path)
        self.depth_cache[depth_path] = depth
        cache_limit = max(int(getattr(self, "depth_cache_max_items", 0)), 0)
        while cache_limit > 0 and len(self.depth_cache) > cache_limit:
            self.depth_cache.popitem(last=False)
        return depth

    @staticmethod
    def _resize_for_preview(image: Image.Image, height: int = 180) -> Image.Image:
        scale = height / max(float(image.height), 1.0)
        width = max(1, int(image.width * scale))
        return image.resize((width, height))

    def _save_scene_pair_preview(self, scene_name: str, scene_pairs: List[Tuple[Dict, Dict]]):
        if self.preview_output_dir is None or self.preview_summary_path is None or not scene_pairs:
            return

        preview_dir = self.preview_output_dir / "pair_preview"
        count = min(self.preview_per_scene, len(scene_pairs))
        with open(self.preview_summary_path, "a", encoding="utf-8") as f:
            for idx, (source, target) in enumerate(scene_pairs):
                positives = source.get("positive_targets", [target])
                record = {
                    "global_index": self.preview_global_index,
                    "scene_index": idx,
                    "scene_name": scene_name,
                    "source_image_id": source["image_id"],
                    "target_image_id": target["image_id"],
                    "overlap": float(source.get("overlap", 0.0)),
                    "source_rgb_path": str(source["rgb_path"]),
                    "target_rgb_path": str(target["rgb_path"]),
                    "positive_target_ids": [item["image_id"] for item in positives],
                    "positive_overlaps": [float(item.get("overlap", 0.0)) for item in positives],
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

                if idx < count:
                    with Image.open(source["rgb_path"]) as source_image:
                        images = [self._resize_for_preview(source_image.convert("RGB"))]
                    for item in positives:
                        with Image.open(item["rgb_path"]) as positive_image:
                            images.append(self._resize_for_preview(positive_image.convert("RGB")))
                    width = sum(image.width for image in images)
                    height = max(image.height for image in images)
                    canvas = Image.new("RGB", (width, height), (0, 0, 0))
                    x_offset = 0
                    for image in images:
                        canvas.paste(image, (x_offset, 0))
                        x_offset += image.width
                    filename = f"{self.preview_global_index:06d}_{scene_name}_{source['image_id']}_to_{target['image_id']}.jpg"
                    canvas.save(preview_dir / filename, quality=90)
                self.preview_global_index += 1

        print(f"Saved {count} live pair previews for scene {scene_name} to {preview_dir}")

    def _load_scene_metadata(self, scene_name: str) -> Dict:
        if scene_name in self.scene_metadata:
            return self.scene_metadata[scene_name]

        transforms_path = self.root / "scenes" / scene_name / "transforms_train.json"
        if not transforms_path.exists():
            transforms_path = self.root / scene_name / "transforms_train.json"
        if not transforms_path.exists():
            raise FileNotFoundError(f"Missing transforms_train.json for scene {scene_name}")

        with open(transforms_path, "r") as f:
            metadata = json.load(f)

        frames = {}
        frame_order: List[str] = []
        for frame in metadata.get("frames", []) + metadata.get("test_frames", []):
            frame_path = Path(frame["file_path"])
            stem = frame_path.stem
            frames[stem] = frame
            frame_order.append(stem)

        metadata["_frames_by_stem"] = frames
        metadata["_frame_order"] = frame_order
        self.scene_metadata[scene_name] = metadata
        return metadata

    @staticmethod
    def _nerfstudio_to_bridgeview_cam_to_world(transform_matrix) -> np.ndarray:
        c2w = np.array(transform_matrix, dtype=np.float32)
        c2w[2, :] *= -1
        c2w = c2w[np.array([1, 0, 2, 3]), :]
        c2w[0:3, 1:3] *= -1
        return c2w.astype(np.float32)

    def _view_for(self, scene_name: str, image_name: str) -> Dict:
        if self.view_dict is not None:
            sample_id = f"{scene_name}_{image_name}"
            if sample_id not in self.view_dict:
                raise KeyError(f"Missing view metadata for {sample_id}")
            return self.view_dict[sample_id]

        metadata = self._load_scene_metadata(scene_name)
        frames = metadata["_frames_by_stem"]
        if image_name not in frames:
            if self.allow_missing_view_metadata:
                image_path = _resolve_existing_file(
                    self._scene_images_dir(scene_name),
                    image_name,
                    self.image_suffixes,
                )
                with Image.open(image_path) as image:
                    width, height = image.size
                return {
                    "fx": float(width),
                    "fy": float(height),
                    "cx": width / 2.0,
                    "cy": height / 2.0,
                    "FoVx": 1.0,
                    "FoVy": 1.0,
                    "image_width": int(width),
                    "image_height": int(height),
                    "cam_to_world": np.eye(4, dtype=np.float32),
                }
            raise KeyError(f"Missing frame {image_name} in scene {scene_name} transforms_train.json")

        frame = frames[image_name]
        width = int(metadata["w"])
        height = int(metadata["h"])
        fx = float(metadata["fl_x"])
        fy = float(metadata["fl_y"])
        cx = float(metadata.get("cx", width / 2.0))
        cy = float(metadata.get("cy", height / 2.0))
        return {
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
            "FoVx": 2.0 * math.atan(width / (2.0 * fx)),
            "FoVy": 2.0 * math.atan(height / (2.0 * fy)),
            "image_width": width,
            "image_height": height,
            "cam_to_world": self._nerfstudio_to_bridgeview_cam_to_world(frame["transform_matrix"]),
        }

    def _camera_center(self, sample: Dict) -> np.ndarray:
        view = self._view_for(sample["scene_name"], sample["image_id"])
        cam_to_world = np.asarray(view["cam_to_world"], dtype=np.float32)
        return cam_to_world[:3, 3]

    @staticmethod
    def _intrinsics_np(view: Dict, image_hw: Tuple[int, int]) -> np.ndarray:
        matrix = np.array(
            [
                [float(view["fx"]), 0.0, float(view["cx"])],
                [0.0, float(view["fy"]), float(view["cy"])],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        height, width = image_hw
        view_height = int(view.get("image_height", height))
        view_width = int(view.get("image_width", width))
        if (height, width) != (view_height, view_width):
            scale_x = width / max(view_width, 1)
            scale_y = height / max(view_height, 1)
            matrix[0, 0] *= scale_x
            matrix[0, 2] *= scale_x
            matrix[1, 1] *= scale_y
            matrix[1, 2] *= scale_y
        return matrix

    def _project_depth_points(self, source: Dict, target: Dict) -> float:
        source_view = self._view_for(source["scene_name"], source["image_id"])
        target_view = self._view_for(target["scene_name"], target["image_id"])
        source_depth = self._load_depth_numpy(source["depth_path"])
        target_depth = self._load_depth_numpy(target["depth_path"])

        height, width = source_depth.shape
        ys = np.arange(self.overlap_stride // 2, height, self.overlap_stride)
        xs = np.arange(self.overlap_stride // 2, width, self.overlap_stride)
        if len(xs) == 0 or len(ys) == 0:
            return 0.0
        grid_x, grid_y = np.meshgrid(xs, ys)
        pixels = np.stack([grid_x.reshape(-1), grid_y.reshape(-1)], axis=1).astype(np.float32)
        z = source_depth[pixels[:, 1].astype(np.int64), pixels[:, 0].astype(np.int64)]
        valid_source = z > 1e-6
        if not np.any(valid_source):
            return 0.0

        pixels = pixels[valid_source]
        z = z[valid_source]
        source_k = self._intrinsics_np(source_view, source_depth.shape)
        target_k = self._intrinsics_np(target_view, target_depth.shape)
        source_c2w = np.asarray(source_view["cam_to_world"], dtype=np.float32)
        target_w2c = np.linalg.inv(np.asarray(target_view["cam_to_world"], dtype=np.float32))

        x = (pixels[:, 0] - source_k[0, 2]) / source_k[0, 0] * z
        y = (pixels[:, 1] - source_k[1, 2]) / source_k[1, 1] * z
        points_cam = np.stack([x, y, z, np.ones_like(z)], axis=1)
        points_world = (source_c2w @ points_cam.T).T
        points_target = (target_w2c @ points_world.T).T[:, :3]

        zt = points_target[:, 2]
        positive_z = zt > 1e-6
        u = target_k[0, 0] * (points_target[:, 0] / np.maximum(zt, 1e-6)) + target_k[0, 2]
        v = target_k[1, 1] * (points_target[:, 1] / np.maximum(zt, 1e-6)) + target_k[1, 2]
        target_h, target_w = target_depth.shape
        in_bounds = positive_z & (u >= 0) & (u < target_w) & (v >= 0) & (v < target_h)
        if not np.any(in_bounds):
            return 0.0

        ui = np.round(u[in_bounds]).astype(np.int64).clip(0, target_w - 1)
        vi = np.round(v[in_bounds]).astype(np.int64).clip(0, target_h - 1)
        sampled_depth = target_depth[vi, ui]
        depth_valid = sampled_depth > 1e-6
        depth_close = np.abs(sampled_depth - zt[in_bounds]) <= np.maximum(
            self.depth_consistency,
            self.depth_consistency * zt[in_bounds],
        )
        return float(np.count_nonzero(depth_valid & depth_close) / max(len(z), 1))

    def _estimate_overlap(self, sample0: Dict, sample1: Dict) -> float:
        forward = self._project_depth_points(sample0, sample1)
        backward = self._project_depth_points(sample1, sample0)
        return 0.5 * (forward + backward)

    def _build_covisible_pairs(self, scene_name: str, samples: List[Dict]) -> List[Tuple[Dict, Dict]]:
        if len(samples) <= self.pair_stride:
            return []

        centers = np.stack([self._camera_center(sample) for sample in samples], axis=0)
        pairs = []
        seen = set()
        for anchor_idx, anchor in enumerate(samples):
            distances = np.linalg.norm(centers - centers[anchor_idx], axis=1)
            candidate_order = np.argsort(distances)
            candidates = [idx for idx in candidate_order if idx != anchor_idx][: self.pair_candidate_count]
            scored = []
            for candidate_idx in candidates:
                overlap = self._estimate_overlap(anchor, samples[candidate_idx])
                if overlap >= self.min_overlap:
                    scored.append((overlap, candidate_idx))
            scored.sort(reverse=True)
            scored_for_positives = scored[: max(self.pair_topk, self.num_positive_views)]
            for overlap, candidate_idx in scored[: self.pair_topk]:
                key = tuple(sorted((anchor_idx, candidate_idx)))
                if key in seen:
                    continue
                seen.add(key)
                primary = {**samples[candidate_idx], "overlap": overlap}
                positive_targets = [primary]
                for positive_overlap, positive_idx in scored_for_positives:
                    if positive_idx == candidate_idx:
                        continue
                    positive_targets.append({**samples[positive_idx], "overlap": positive_overlap})
                    if len(positive_targets) >= self.num_positive_views:
                        break
                pair = (
                    {**anchor, "overlap": overlap, "positive_targets": positive_targets},
                    primary,
                )
                pairs.append(pair)

        if pairs:
            print(f"Built {len(pairs)} covisible pairs for scene {scene_name}")
            return pairs

        print(f"No covisible pairs found for scene {scene_name}; falling back to sequential pairs")
        fallback_pairs = []
        for idx in range(0, len(samples) - self.pair_stride):
            positive_targets = [
                samples[target_idx]
                for target_idx in range(idx + self.pair_stride, min(len(samples), idx + self.pair_stride + self.num_positive_views))
            ]
            anchor = {**samples[idx], "positive_targets": positive_targets}
            fallback_pairs.append((anchor, positive_targets[0]))
        return fallback_pairs

    def _load_target_payload(self, sample: Dict) -> Dict:
        image, raw_image = self._load_image(sample["rgb_path"])
        payload = {
            "image_id": sample["image_id"],
            "pair_overlap": sample.get("overlap", 0.0),
            "image": image,
            "raw_image": raw_image,
            "rgb_path": sample["rgb_path"],
            "view": self._view_for(sample["scene_name"], sample["image_id"]),
        }
        if self.minimal_load:
            return payload
        if self.load_valid_masks:
            payload["mask"] = self._load_mask(sample["scene_name"], sample["image_id"])
        if self.load_instance_masks:
            try:
                payload["instance"] = self._load_instance_mask(sample["scene_name"], sample["image_id"])
            except FileNotFoundError:
                if getattr(self, "skip_missing_instance_pairs", True):
                    return None
                raise
        if self.load_depths:
            payload["depth"] = self._load_depth(sample["depth_path"])
        return payload

    def __getitem__(self, index):
        sample0, sample1 = self.pairs[index]
        image0, raw_image0 = self._load_image(sample0["rgb_path"])
        primary_target = self._load_target_payload(sample1)
        if primary_target is None:
            return None
        extra_targets = []
        if not self.minimal_load:
            for positive_sample in sample0.get("positive_targets", [])[1:]:
                extra_target = self._load_target_payload(positive_sample)
                if extra_target is not None:
                    extra_targets.append(extra_target)
        item = {
            "scene_name": sample0["scene_name"],
            "image_id0": sample0["image_id"],
            "image_id1": sample1["image_id"],
            "pair_overlap": sample0.get("overlap", 0.0),
            "pair_overlap_bin": sample0.get("overlap_bin", ""),
            "pair_temporal_delta": sample0.get("temporal_delta", 0),
            "image0": image0,
            "image1": primary_target["image"],
            "raw_image0": raw_image0,
            "raw_image1": primary_target["raw_image"],
            "rgb_path0": sample0["rgb_path"],
            "rgb_path1": sample1["rgb_path"],
            "view0": self._view_for(sample0["scene_name"], sample0["image_id"]),
            "view1": primary_target["view"],
            "positive_views": extra_targets,
        }
        if self.minimal_load:
            return item
        if self.load_valid_masks:
            item["mask0"] = self._load_mask(sample0["scene_name"], sample0["image_id"])
            item["mask1"] = primary_target["mask"]
        if self.load_instance_masks:
            try:
                item["instance0"] = self._load_instance_mask(sample0["scene_name"], sample0["image_id"])
            except FileNotFoundError:
                if getattr(self, "skip_missing_instance_pairs", True):
                    return None
                raise
            item["instance1"] = primary_target["instance"]
        if self.load_depths:
            item["depth0"] = self._load_depth(sample0["depth_path"])
            item["depth1"] = primary_target["depth"]
        return item


def _scan_net_pp_pairs_kwargs(args, *, image_set: str, sample_list: str) -> Dict:
    supervision_mode = str(getattr(args, "supervision_mode", "depth"))
    load_geometry_tensors = supervision_mode != "roma"
    load_instance_masks = bool(getattr(args, "use_geom_instance_mask", True))
    return dict(
        root=Path(args.dataset_root),
        sample_list=sample_list,
        view_list={
            "train": getattr(args, "train_view_list", ""),
            "val": getattr(args, "val_view_list", ""),
        }[image_set]
        or None,
        depth_dir_name=args.depth_dir_name,
        depth_scale=args.depth_scale,
        pair_stride=args.pair_stride,
        pair_sampling=getattr(args, "pair_sampling", "sequence"),
        pair_candidate_count=getattr(args, "pair_candidate_count", 20),
        pair_topk=getattr(args, "pair_topk", 1),
        num_positive_views=getattr(args, "num_positive_views", 1),
        min_overlap=getattr(args, "min_overlap", 0.05),
        overlap_stride=getattr(args, "overlap_stride", 32),
        depth_consistency=getattr(args, "depth_consistency", 0.05),
        allow_missing_view_metadata=getattr(args, "allow_missing_view_metadata", False),
        preview_output_dir=getattr(args, "pair_preview_output_dir", ""),
        preview_per_scene=getattr(args, "pair_preview_per_scene", 0),
        minimal_load=getattr(args, "dataset_minimal_load", False),
        load_instance_masks=load_instance_masks,
        skip_missing_instance_pairs=bool(
            getattr(args, "skip_missing_instance_pairs", True)
        ),
        load_valid_masks=load_geometry_tensors and load_instance_masks,
        load_depths=load_geometry_tensors,
        load_raw_images=False,
        sequence_sort_order=getattr(args, "sequence_sort_order", "metadata"),
        offline_pair_list=getattr(args, "offline_pair_list", ""),
    )


def build_pair_dataset(image_set, args):
    from datasets.pair_list_cache import (
        load_pairs_from_cache,
        pair_cache_enabled,
        pair_cache_meta,
        pair_cache_path,
        save_pairs_to_cache,
    )

    sample_lists = {"train": args.train_list, "val": args.val_list}
    sample_list = sample_lists[image_set]
    root = Path(args.dataset_root)
    kwargs = _scan_net_pp_pairs_kwargs(args, image_set=image_set, sample_list=sample_list)
    rebuild_cache = bool(getattr(args, "rebuild_pair_cache", False))
    use_cache = pair_cache_enabled(args, image_set=image_set)
    cache_path = pair_cache_path(args, image_set=image_set, sample_list=sample_list) if use_cache else None
    cache_meta = pair_cache_meta(args, image_set=image_set, sample_list=sample_list) if use_cache else None

    distributed = bool(getattr(args, "distributed", False))
    rank = int(getattr(args, "rank", 0))

    if use_cache and cache_path is not None and cache_path.is_file() and not rebuild_cache:
        pairs = load_pairs_from_cache(cache_path, root, cache_meta)
        print(f"Loaded {len(pairs)} covisible pairs from cache: {cache_path}")
        kwargs["prebuilt_pairs"] = pairs
        return ScanNetPPPairs(**kwargs)

    if distributed and use_cache and rank != 0:
        import torch.distributed as dist

        if dist.get_backend() == "nccl" and torch.cuda.is_available():
            dist.barrier(device_ids=[torch.cuda.current_device()])
        else:
            dist.barrier()
        pairs = load_pairs_from_cache(cache_path, root, cache_meta)
        print(f"[rank {rank}] loaded {len(pairs)} pairs from cache: {cache_path}")
        kwargs["prebuilt_pairs"] = pairs
        return ScanNetPPPairs(**kwargs)

    dataset = ScanNetPPPairs(**kwargs)

    if use_cache and cache_path is not None:
        save_pairs_to_cache(dataset.pairs, cache_path, cache_meta)
        print(f"Saved {len(dataset.pairs)} covisible pairs to cache: {cache_path}")

    if distributed and use_cache:
        import torch.distributed as dist

        if dist.get_backend() == "nccl" and torch.cuda.is_available():
            dist.barrier(device_ids=[torch.cuda.current_device()])
        else:
            dist.barrier()

    return dataset
