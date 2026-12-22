"""Run-scoped lazy cache for deterministic frozen-teacher feature maps."""

from __future__ import annotations

import hashlib
import os
import tempfile
from collections import OrderedDict
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Sequence

import torch


CACHE_SCHEMA_VERSION = 1


def teacher_view_cache_keys(samples: Sequence[Mapping]) -> List[str]:
    """Return keys in the same image0/image1 order used by the model batch."""
    keys: List[str] = []
    for sample in samples:
        scene = str(sample.get("scene_name", ""))
        for suffix in ("0", "1"):
            image_id = str(sample.get(f"image_id{suffix}", ""))
            rgb_path = Path(str(sample.get(f"rgb_path{suffix}", ""))).resolve()
            if not scene or not image_id or not str(rgb_path):
                raise ValueError("teacher feature cache requires scene/image/path identity")
            keys.append(f"{scene}\0{image_id}\0{rgb_path}")
    return keys


class OnlineTeacherFeatureCache:
    """Cache fixed-teacher outputs without precomputing any dataset feature."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        signature: str,
        memory_limit_bytes: int,
        disk_limit_bytes: int,
        verification_batches: int = 1,
        rank: int = 0,
    ) -> None:
        self.cache_dir = Path(cache_dir) / f"rank{int(rank):02d}"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.signature = str(signature)
        self.memory_limit_bytes = max(int(memory_limit_bytes), 0)
        self.disk_limit_bytes = max(int(disk_limit_bytes), 0)
        self.verification_batches = max(int(verification_batches), 1)
        self.rank = int(rank)
        self._memory: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._memory_bytes = 0
        self._disk: OrderedDict[Path, int] = OrderedDict()
        self._disk_bytes = 0
        self._verified_batches = 0
        self._verified_batch_sizes: set[int] = set()
        self._active = False
        self._disabled_reason = ""
        self._notice_emitted = False
        self._counters: Dict[str, int] = {
            "requests": 0,
            "memory_hits": 0,
            "disk_hits": 0,
            "misses": 0,
            "writes": 0,
            "evictions": 0,
            "disk_evictions": 0,
            "verification_batches": 0,
            "verification_failures": 0,
        }

    @property
    def active(self) -> bool:
        return self._active and not self._disabled_reason

    @property
    def disabled_reason(self) -> str:
        return self._disabled_reason

    def snapshot(self) -> Dict[str, int]:
        return dict(self._counters)

    @staticmethod
    def delta(before: Mapping[str, int], after: Mapping[str, int]) -> Dict[str, int]:
        return {
            name: int(after.get(name, 0)) - int(before.get(name, 0))
            for name in after
        }

    def _disable(self, reason: str) -> None:
        self._active = False
        self._disabled_reason = str(reason)
        self._counters["verification_failures"] += 1
        if not self._notice_emitted:
            print(
                f"[rank{self.rank}] ONLINE_TEACHER_CACHE=FALLBACK reason={reason}",
                flush=True,
            )
            self._notice_emitted = True

    def _enable_if_ready(self) -> None:
        if self._verified_batches < self.verification_batches:
            return
        self._active = True
        if not self._notice_emitted:
            print(
                f"[rank{self.rank}] ONLINE_TEACHER_CACHE=ENABLED "
                f"verified_batches={self._verified_batches} dir={self.cache_dir}",
                flush=True,
            )
            self._notice_emitted = True

    def _path(self, key: str) -> Path:
        digest = hashlib.sha256(
            f"{self.signature}\0{key}".encode("utf-8")
        ).hexdigest()
        return self.cache_dir / digest[:2] / f"{digest}.pt"

    @staticmethod
    def _tensor_bytes(value: torch.Tensor) -> int:
        return int(value.numel()) * int(value.element_size())

    def _remember(self, key: str, value: torch.Tensor) -> None:
        if self.memory_limit_bytes <= 0:
            return
        cpu_value = value.detach().to(device="cpu").contiguous()
        value_bytes = self._tensor_bytes(cpu_value)
        if value_bytes > self.memory_limit_bytes:
            return
        previous = self._memory.pop(key, None)
        if previous is not None:
            self._memory_bytes -= self._tensor_bytes(previous)
        self._memory[key] = cpu_value
        self._memory_bytes += value_bytes
        while self._memory_bytes > self.memory_limit_bytes and self._memory:
            _old_key, old_value = self._memory.popitem(last=False)
            self._memory_bytes -= self._tensor_bytes(old_value)
            self._counters["evictions"] += 1

    def _load_disk(self, key: str) -> torch.Tensor | None:
        if self.disk_limit_bytes <= 0:
            return None
        path = self._path(key)
        if not path.is_file():
            return None
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except (EOFError, OSError, RuntimeError, ValueError):
            return None
        if not isinstance(payload, dict):
            return None
        if int(payload.get("schema_version", -1)) != CACHE_SCHEMA_VERSION:
            return None
        if str(payload.get("signature", "")) != self.signature:
            return None
        if str(payload.get("key", "")) != key:
            return None
        value = payload.get("feature")
        if not isinstance(value, torch.Tensor) or value.requires_grad:
            return None
        size = int(path.stat().st_size)
        previous = self._disk.pop(path, None)
        if previous is not None:
            self._disk_bytes -= previous
        self._disk[path] = size
        self._disk_bytes += size
        return value.contiguous()

    def _lookup(self, key: str) -> torch.Tensor | None:
        value = self._memory.pop(key, None)
        if value is not None:
            self._memory[key] = value
            self._counters["memory_hits"] += 1
            return value
        value = self._load_disk(key)
        if value is None:
            return None
        self._counters["disk_hits"] += 1
        self._remember(key, value)
        return value

    def _store(self, key: str, value: torch.Tensor) -> None:
        cpu_value = value.detach().to(device="cpu").contiguous()
        path = self._path(key)
        if self.disk_limit_bytes > 0:
            path.parent.mkdir(parents=True, exist_ok=True)
        if self.disk_limit_bytes > 0 and not path.is_file():
            payload = {
                "schema_version": CACHE_SCHEMA_VERSION,
                "signature": self.signature,
                "key": key,
                "feature": cpu_value,
            }
            temporary_name = ""
            try:
                with tempfile.NamedTemporaryFile(
                    dir=path.parent,
                    prefix=f".{path.stem}.rank{self.rank}.",
                    suffix=".tmp",
                    delete=False,
                ) as handle:
                    temporary_name = handle.name
                torch.save(payload, temporary_name)
                os.replace(temporary_name, path)
                temporary_name = ""
                self._counters["writes"] += 1
            finally:
                if temporary_name:
                    try:
                        Path(temporary_name).unlink()
                    except FileNotFoundError:
                        pass
        if self.disk_limit_bytes > 0 and path.is_file():
            size = int(path.stat().st_size)
            previous = self._disk.pop(path, None)
            if previous is not None:
                self._disk_bytes -= previous
            self._disk[path] = size
            self._disk_bytes += size
            while self._disk_bytes > self.disk_limit_bytes and self._disk:
                old_path, old_size = self._disk.popitem(last=False)
                try:
                    old_path.unlink()
                except FileNotFoundError:
                    pass
                self._disk_bytes -= old_size
                self._counters["disk_evictions"] += 1
        self._remember(key, cpu_value)

    @staticmethod
    def _capture_rng(device: torch.device) -> Dict[str, torch.Tensor]:
        state = {"cpu": torch.random.get_rng_state()}
        if device.type == "cuda":
            state["cuda"] = torch.cuda.get_rng_state(device)
        return state

    @staticmethod
    def _restore_rng(state: Mapping[str, torch.Tensor], device: torch.device) -> None:
        torch.random.set_rng_state(state["cpu"])
        if device.type == "cuda" and "cuda" in state:
            torch.cuda.set_rng_state(state["cuda"], device)

    def _verify_batch(
        self,
        images: torch.Tensor,
        reference: torch.Tensor,
        forward: Callable[[torch.Tensor], torch.Tensor],
    ) -> bool:
        batch_size = int(images.shape[0])
        if batch_size < 2:
            self._disable("verification requires at least two teacher images")
            return False
        rng_state = self._capture_rng(images.device)
        try:
            sizes = []
            size = 1
            while size < batch_size:
                sizes.append(size)
                size *= 2
            for subset_size in sizes:
                subset = forward(images[:subset_size])
                if not torch.equal(reference[:subset_size], subset):
                    max_error = float(
                        (reference[:subset_size].float() - subset.float())
                        .abs()
                        .max()
                        .detach()
                        .cpu()
                    )
                    self._disable(
                        "fixed teacher output changes with batch size: "
                        f"size={subset_size} max_abs_error={max_error:.9g}"
                    )
                    return False
                self._verified_batch_sizes.add(subset_size)
            permutation = torch.arange(
                batch_size - 1, -1, -1, device=images.device, dtype=torch.long
            )
            permuted = forward(images.index_select(0, permutation))
            restored = permuted.index_select(0, permutation)
            if reference.shape != restored.shape or not torch.equal(reference, restored):
                max_error = float(
                    (reference.float() - restored.float()).abs().max().detach().cpu()
                ) if reference.shape == restored.shape else float("inf")
                self._disable(
                    "fixed teacher is not bitwise batch-position invariant: "
                    f"max_abs_error={max_error:.9g}"
                )
                return False
        finally:
            self._restore_rng(rng_state, images.device)
        self._verified_batch_sizes.add(batch_size)
        self._verified_batches += 1
        self._counters["verification_batches"] += 1
        self._enable_if_ready()
        return True

    def get_or_compute(
        self,
        images: torch.Tensor,
        keys: Iterable[str],
        forward: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        keys = list(keys)
        if len(keys) != int(images.shape[0]):
            raise ValueError("teacher cache key count does not match image batch")
        self._counters["requests"] += len(keys)
        if self._disabled_reason:
            self._counters["misses"] += len(keys)
            return forward(images)

        if not self.active:
            reference = forward(images)
            self._counters["misses"] += len(keys)
            if self._verify_batch(images, reference, forward):
                for key, value in zip(keys, reference):
                    self._store(key, value)
            return reference

        resolved: List[torch.Tensor | None] = [None] * len(keys)
        missing_by_key: Dict[str, List[int]] = {}
        for index, key in enumerate(keys):
            value = self._lookup(key)
            if value is not None:
                resolved[index] = value
            else:
                missing_by_key.setdefault(key, []).append(index)

        self._counters["misses"] += sum(len(indices) for indices in missing_by_key.values())
        if missing_by_key:
            missing_keys = list(missing_by_key)
            compute_images = [images[missing_by_key[key][0]] for key in missing_keys]
            verification_indices: List[tuple[int, torch.Tensor]] = []
            hit_index = next(
                (index for index, value in enumerate(resolved) if value is not None),
                None,
            )
            if hit_index is not None and len(compute_images) < int(images.shape[0]):
                verification_indices.append(
                    (len(compute_images), resolved[hit_index])  # type: ignore[arg-type]
                )
                compute_images.append(images[hit_index])
            # Keep the verified batch dimension so the numerical kernel path is
            # identical even when only a subset of views misses the cache.
            compute_size = min(
                size
                for size in self._verified_batch_sizes
                if size >= len(compute_images)
            )
            while len(compute_images) < compute_size:
                source_index = (len(compute_images) - len(missing_keys)) % max(
                    len(missing_keys), 1
                )
                verification_indices.append(
                    (len(compute_images), None)  # filled from the first miss output
                )
                compute_images.append(compute_images[source_index])
            missing_images = torch.stack(compute_images, dim=0)
            missing_features = forward(missing_images)
            for check_index, expected in verification_indices:
                if expected is None:
                    source_index = (check_index - len(missing_keys)) % max(
                        len(missing_keys), 1
                    )
                    expected = missing_features[source_index]
                else:
                    expected = expected.to(device=images.device)
                if not torch.equal(missing_features[check_index], expected):
                    self._disable(
                        "fixed teacher changed under a partial-miss batch composition"
                    )
                    return forward(images)
            for miss_index, key in enumerate(missing_keys):
                value = missing_features[miss_index]
                self._store(key, value)
                for output_index in missing_by_key[key]:
                    resolved[output_index] = value

        if any(value is None for value in resolved):
            raise RuntimeError("teacher cache failed to resolve every requested feature")
        return torch.stack(
            [
                value.to(device=images.device, non_blocking=True)
                for value in resolved
                if value is not None
            ],
            dim=0,
        )
