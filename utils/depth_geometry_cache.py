from __future__ import annotations

import hashlib
import io
import json
import os
import pickle
import socket
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Tuple

import torch


DEPTH_GEOMETRY_CACHE_VERSION = "depth_geom_v1"
DEPTH_GEOMETRY_ARCHIVE_NAME = "__entries__.zip"
_CACHE_GEOMETRY_FIELDS = (
    "mkpts0",
    "mkpts1",
    "world_points",
    "confidence",
    "num_queries",
    "num_inliers",
    "num_forward_queries",
    "num_reverse_queries",
    "num_forward_inliers",
    "num_reverse_inliers",
)


def _map_tensors(value: Any, fn: Callable[[torch.Tensor], torch.Tensor]) -> Any:
    if torch.is_tensor(value):
        return fn(value)
    if isinstance(value, dict):
        return {key: _map_tensors(item, fn) for key, item in value.items()}
    if isinstance(value, list):
        return [_map_tensors(item, fn) for item in value]
    if isinstance(value, tuple):
        return tuple(_map_tensors(item, fn) for item in value)
    return value


class DepthGeometryCache:
    """Read-through disk cache for raw GT depth+pose correspondences."""

    def __init__(self, cache_dir: str = "", *, miss_policy: str = "read_through"):
        if miss_policy not in {"read_through", "strict"}:
            raise ValueError("miss_policy must be 'read_through' or 'strict'")
        self.cache_dir = Path(cache_dir) if str(cache_dir).strip() else None
        self.miss_policy = str(miss_policy)
        self.hit_count = 0
        self.miss_count = 0
        self._prefetched: Dict[str, Dict[str, Any]] = {}
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    def enabled(self) -> bool:
        return self.cache_dir is not None

    @staticmethod
    def _normalized_config(config: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "version": DEPTH_GEOMETRY_CACHE_VERSION,
            **{str(key): value for key, value in sorted(config.items())},
        }

    def path_for(
        self,
        scene_name: str,
        image_id0: str,
        image_id1: str,
        *,
        config: Dict[str, Any],
    ) -> Path:
        if self.cache_dir is None:
            raise ValueError("DepthGeometryCache has no cache_dir")
        encoded = json.dumps(
            self._normalized_config(config),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        config_digest = hashlib.sha256(encoded).hexdigest()[:16]
        identity = json.dumps(
            [str(scene_name), str(image_id0), str(image_id1)],
            separators=(",", ":"),
        ).encode("utf-8")
        identity_digest = hashlib.sha256(identity).hexdigest()[:24]
        scene_digest = hashlib.sha256(str(scene_name).encode("utf-8")).hexdigest()[:16]
        return (
            self.cache_dir
            / scene_digest
            / f"{identity_digest}__{config_digest}.pt"
        )

    def _identity_prefix(
        self, scene_name: str, image_id0: str, image_id1: str
    ) -> Tuple[Path, str]:
        if self.cache_dir is None:
            raise ValueError("DepthGeometryCache has no cache_dir")
        identity = json.dumps(
            [str(scene_name), str(image_id0), str(image_id1)],
            separators=(",", ":"),
        ).encode("utf-8")
        identity_digest = hashlib.sha256(identity).hexdigest()[:24]
        scene_digest = hashlib.sha256(str(scene_name).encode("utf-8")).hexdigest()[:16]
        return self.cache_dir / scene_digest, f"{identity_digest}__"

    @staticmethod
    def _archive_path(path: Path) -> Path:
        return path.parent / DEPTH_GEOMETRY_ARCHIVE_NAME

    def has_entry(
        self,
        scene_name: str,
        image_id0: str,
        image_id1: str,
        *,
        config: Dict[str, Any],
    ) -> bool:
        if not self.enabled:
            return False
        path = self.path_for(scene_name, image_id0, image_id1, config=config)
        archive = self._archive_path(path)
        if not path.is_file() and not archive.is_file():
            return False
        try:
            if path.is_file():
                self._load(path, torch.device("cpu"))
            else:
                self._load_archive_entry(path, torch.device("cpu"))
            return True
        except (
            OSError,
            RuntimeError,
            ValueError,
            KeyError,
            EOFError,
            AttributeError,
            TypeError,
            pickle.UnpicklingError,
        ):
            if path.is_file():
                path.unlink(missing_ok=True)
            return False

    def _decode_payload(
        self, payload: Any, device: torch.device
    ) -> Dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("depth geometry cache payload must be a dict")
        if payload.get("version") != DEPTH_GEOMETRY_CACHE_VERSION:
            raise ValueError("depth geometry cache version mismatch")
        geometry = payload["geometry"]
        if not isinstance(geometry, dict):
            raise ValueError("cached geometry must be a dict")
        required = {
            "mkpts0",
            "mkpts1",
            "world_points",
            "confidence",
            "num_queries",
            "num_inliers",
        }
        if not required.issubset(geometry):
            raise ValueError("cached geometry is missing required fields")
        mkpts0 = geometry["mkpts0"]
        mkpts1 = geometry["mkpts1"]
        world_points = geometry["world_points"]
        confidence = geometry["confidence"]
        if not all(
            torch.is_tensor(value)
            for value in (mkpts0, mkpts1, world_points, confidence)
        ):
            raise ValueError("cached geometry match fields must be tensors")
        count = int(mkpts0.shape[0]) if mkpts0.ndim == 2 else -1
        if (
            count < 0
            or tuple(mkpts0.shape[1:]) != (2,)
            or tuple(mkpts1.shape) != (count, 2)
            or tuple(world_points.shape) != (count, 3)
            or tuple(confidence.shape) != (count,)
        ):
            raise ValueError("cached geometry match fields have incompatible shapes")
        if not torch.is_tensor(geometry["num_queries"]) or not torch.is_tensor(
            geometry["num_inliers"]
        ):
            raise ValueError("cached geometry counts must be tensors")
        return _map_tensors(geometry, lambda tensor: tensor.to(device))

    def _load(self, path: Path, device: torch.device) -> Dict[str, Any]:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        return self._decode_payload(payload, device)

    def _load_archive_entry(
        self, logical_path: Path, device: torch.device
    ) -> Dict[str, Any]:
        archive_path = self._archive_path(logical_path)
        with zipfile.ZipFile(archive_path, mode="r") as archive:
            try:
                encoded = archive.read(logical_path.name)
            except KeyError as exc:
                raise FileNotFoundError(
                    f"Missing depth geometry archive member: {archive_path}:{logical_path.name}"
                ) from exc
        payload = torch.load(io.BytesIO(encoded), map_location="cpu", weights_only=False)
        return self._decode_payload(payload, device)

    def _prefetch_scene_identities(
        self,
        scene_name: str,
        identities: Iterable[Tuple[str, str]],
    ) -> Dict[str, Dict[str, Any]]:
        identities = tuple(identities)
        if not identities:
            return {}
        scene_dir, _ = self._identity_prefix(
            scene_name, identities[0][0], identities[0][1]
        )
        loaded: Dict[str, Dict[str, Any]] = {}
        if not scene_dir.is_dir():
            return loaded
        prefixes = tuple(
            self._identity_prefix(scene_name, image_id0, image_id1)[1]
            for image_id0, image_id1 in identities
        )
        loose_paths = sorted(
            path
            for path in scene_dir.glob("*.pt")
            if path.name.startswith(prefixes)
        )
        for path in loose_paths:
            try:
                loaded[str(path)] = self._load(path, torch.device("cpu"))
            except (
                OSError,
                RuntimeError,
                ValueError,
                KeyError,
                EOFError,
                AttributeError,
                TypeError,
                pickle.UnpicklingError,
            ):
                continue
        archive_path = scene_dir / DEPTH_GEOMETRY_ARCHIVE_NAME
        if archive_path.is_file():
            try:
                with zipfile.ZipFile(archive_path, mode="r") as archive:
                    for member in archive.namelist():
                        if not member.startswith(prefixes) or not member.endswith(".pt"):
                            continue
                        logical_path = scene_dir / member
                        if str(logical_path) in loaded:
                            continue
                        payload = torch.load(
                            io.BytesIO(archive.read(member)),
                            map_location="cpu",
                            weights_only=False,
                        )
                        loaded[str(logical_path)] = self._decode_payload(
                            payload, torch.device("cpu")
                        )
            except (
                OSError,
                RuntimeError,
                ValueError,
                KeyError,
                EOFError,
                AttributeError,
                TypeError,
                pickle.UnpicklingError,
                zipfile.BadZipFile,
            ):
                pass
        return loaded

    def prefetch_identities(
        self,
        identities: Iterable[Tuple[str, str, str]],
        *,
        workers: int,
    ) -> None:
        """Load existing cache payloads on CPU without running geometry code."""
        if not self.enabled or int(workers) <= 0:
            return
        unique = list(dict.fromkeys(tuple(map(str, item)) for item in identities))
        if not unique:
            return
        grouped: Dict[str, list[Tuple[str, str]]] = {}
        for scene_name, image_id0, image_id1 in unique:
            grouped.setdefault(scene_name, []).append((image_id0, image_id1))
        scene_groups = tuple(grouped.items())
        # Only the current rank-batch is retained; unmatched config variants
        # from an earlier identity scan must not accumulate across training.
        self._prefetched.clear()
        with ThreadPoolExecutor(
            max_workers=min(int(workers), len(scene_groups))
        ) as executor:
            for loaded in executor.map(
                lambda item: self._prefetch_scene_identities(item[0], item[1]),
                scene_groups,
            ):
                self._prefetched.update(loaded)

    def _save(
        self,
        path: Path,
        geometry: Dict[str, Any],
        config: Dict[str, Any],
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        compact_geometry = {
            key: geometry[key]
            for key in _CACHE_GEOMETRY_FIELDS
            if key in geometry
        }
        payload = {
            "version": DEPTH_GEOMETRY_CACHE_VERSION,
            "config": self._normalized_config(config),
            "geometry": _map_tensors(
                compact_geometry, lambda tensor: tensor.detach().cpu()
            ),
        }
        writer_id = f"{socket.gethostname()}.{os.getpid()}.{uuid.uuid4().hex}"
        temporary = path.with_suffix(f"{path.suffix}.{writer_id}.tmp")
        torch.save(payload, temporary)
        try:
            temporary.replace(path)
        finally:
            if temporary.exists():
                temporary.unlink()

    def get_or_compute(
        self,
        scene_name: str,
        image_id0: str,
        image_id1: str,
        *,
        config: Dict[str, Any],
        compute_fn: Callable[[], Dict[str, Any]],
        device: torch.device,
    ) -> Dict[str, Any]:
        if not self.enabled:
            return compute_fn()
        path = self.path_for(
            scene_name, image_id0, image_id1, config=config
        )
        prefetched = self._prefetched.pop(str(path), None)
        if prefetched is not None:
            self.hit_count += 1
            return _map_tensors(prefetched, lambda tensor: tensor.to(device))
        if path.is_file():
            try:
                geometry = self._load(path, device)
                self.hit_count += 1
                return geometry
            except (
                OSError,
                RuntimeError,
                ValueError,
                KeyError,
                EOFError,
                AttributeError,
                TypeError,
                pickle.UnpicklingError,
            ):
                path.unlink(missing_ok=True)
        else:
            archive_path = self._archive_path(path)
            if archive_path.is_file():
                try:
                    geometry = self._load_archive_entry(path, device)
                    self.hit_count += 1
                    return geometry
                except FileNotFoundError:
                    pass
                except (
                    OSError,
                    RuntimeError,
                    ValueError,
                    KeyError,
                    EOFError,
                    AttributeError,
                    TypeError,
                    pickle.UnpicklingError,
                    zipfile.BadZipFile,
                ):
                    pass
        self.miss_count += 1
        if self.miss_policy == "strict":
            raise FileNotFoundError(f"Missing depth geometry cache: {path}")
        geometry = compute_fn()
        self._save(path, geometry, config)
        return geometry
