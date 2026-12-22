from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Dict, Iterator, Sequence, Tuple

import torch
import torch.distributed as dist
from torch.utils.data import Sampler

from utils.overlap_bins import OVERLAP_BIN_NAMES, overlap_bin_name


class UniformDistributedSampler(Sampler[int]):
    """Uniformly sample a fixed global number of examples per epoch."""

    def __init__(
        self,
        dataset_size: int,
        *,
        num_replicas: int | None = None,
        rank: int | None = None,
        seed: int = 0,
        samples_per_epoch: int | None = None,
    ):
        if num_replicas is None:
            num_replicas = (
                dist.get_world_size()
                if dist.is_available() and dist.is_initialized()
                else 1
            )
        if rank is None:
            rank = (
                dist.get_rank()
                if dist.is_available() and dist.is_initialized()
                else 0
            )
        if int(dataset_size) < 1:
            raise ValueError("dataset_size must be positive")
        if int(num_replicas) < 1:
            raise ValueError("num_replicas must be positive")
        if int(rank) < 0 or int(rank) >= int(num_replicas):
            raise ValueError(
                f"rank must be in [0, {num_replicas}), got {rank}"
            )

        requested_total = (
            int(dataset_size)
            if samples_per_epoch is None or int(samples_per_epoch) <= 0
            else int(samples_per_epoch)
        )
        if requested_total < int(num_replicas):
            raise ValueError(
                "samples_per_epoch must provide at least one sample per rank; "
                f"got samples={requested_total}, replicas={num_replicas}"
            )

        self.dataset_size = int(dataset_size)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        self.epoch = 0
        self.num_samples = requested_total // self.num_replicas
        self.total_size = self.num_samples * self.num_replicas

    def __iter__(self) -> Iterator[int]:
        global_indices: list[int] = []
        global_offset = self.epoch * self.total_size
        while len(global_indices) < self.total_size:
            cycle, cycle_offset = divmod(global_offset, self.dataset_size)
            generator = torch.Generator()
            generator.manual_seed(self.seed + cycle)
            permutation = torch.randperm(
                self.dataset_size,
                generator=generator,
            ).tolist()
            remaining = self.total_size - len(global_indices)
            take = min(remaining, self.dataset_size - cycle_offset)
            global_indices.extend(
                permutation[cycle_offset : cycle_offset + take]
            )
            global_offset += take
        return iter(
            global_indices[self.rank : self.total_size : self.num_replicas]
        )

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)


class OverlapBalancedDistributedSampler(Sampler[int]):
    """Balance overlap bins without replacement until a bin is exhausted."""

    def __init__(
        self,
        overlaps: Sequence[float],
        *,
        num_replicas: int | None = None,
        rank: int | None = None,
        seed: int = 0,
        samples_per_epoch: int | None = None,
        min_overlap: float = 0.10,
    ):
        if num_replicas is None:
            num_replicas = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        if rank is None:
            rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        if num_replicas < 1:
            raise ValueError("num_replicas must be positive")
        if rank < 0 or rank >= num_replicas:
            raise ValueError(f"rank must be in [0, {num_replicas}), got {rank}")

        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        self.epoch = 0
        minimum = float(min_overlap)
        if not math.isfinite(minimum) or minimum < 0.10 or minimum > 1.0:
            raise ValueError(
                f"min_overlap must be finite and in [0.10, 1.00], got {minimum!r}"
            )

        self.indices_by_bin = {name: [] for name in OVERLAP_BIN_NAMES}
        self.valid_indices = []
        for index, overlap in enumerate(overlaps):
            value = float(overlap)
            if not math.isfinite(value):
                raise ValueError(
                    f"Overlap at index {index} must be finite, got {value!r}"
                )
            if value < minimum:
                continue
            name = overlap_bin_name(value)
            self.indices_by_bin[name].append(index)
            self.valid_indices.append(index)
        if not self.valid_indices:
            raise ValueError(
                f"No pairs satisfy min_overlap={minimum:.3f}; "
                "cannot construct overlap-balanced sampler"
            )

        missing_bins = [
            name for name, indices in self.indices_by_bin.items() if not indices
        ]
        if missing_bins:
            raise ValueError(
                "Overlap-balanced sampling requires every bin; "
                f"missing bins: {missing_bins}"
            )

        requested_total = (
            len(self.valid_indices)
            if samples_per_epoch is None or int(samples_per_epoch) <= 0
            else int(samples_per_epoch)
        )
        if requested_total < self.num_replicas:
            raise ValueError(
                "samples_per_epoch must provide at least one sample per rank; "
                f"got samples={requested_total}, replicas={self.num_replicas}"
            )
        self.num_samples = requested_total // self.num_replicas
        self.total_size = self.num_samples * self.num_replicas
        if self.total_size < len(OVERLAP_BIN_NAMES):
            raise ValueError(
                "The DDP-aligned epoch is too small to include every overlap bin"
            )
        base_quota, extra = divmod(self.total_size, len(OVERLAP_BIN_NAMES))
        self.bin_quotas = {
            name: base_quota + int(index < extra)
            for index, name in enumerate(OVERLAP_BIN_NAMES)
        }
        self.repeat_factors = {
            name: self.bin_quotas[name] / len(self.indices_by_bin[name])
            for name in OVERLAP_BIN_NAMES
        }

    @staticmethod
    def _sample_bin(
        indices: Sequence[int],
        quota: int,
        generator: torch.Generator,
    ) -> list[int]:
        sampled = []
        while len(sampled) < quota:
            permutation = torch.randperm(
                len(indices),
                generator=generator,
            ).tolist()
            remaining = quota - len(sampled)
            sampled.extend(indices[position] for position in permutation[:remaining])
        return sampled

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        sampled_by_bin = {
            name: self._sample_bin(
                self.indices_by_bin[name],
                self.bin_quotas[name],
                generator,
            )
            for name in OVERLAP_BIN_NAMES
        }
        global_indices = []
        max_quota = max(self.bin_quotas.values())
        for position in range(max_quota):
            for name in OVERLAP_BIN_NAMES:
                values = sampled_by_bin[name]
                if position < len(values):
                    global_indices.append(values[position])
        if len(global_indices) != self.total_size:
            raise RuntimeError(
                "Internal overlap sampler size mismatch: "
                f"expected={self.total_size}, actual={len(global_indices)}"
            )
        return iter(global_indices[self.rank : self.total_size : self.num_replicas])

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)


class SceneOverlapBalancedDistributedSampler(Sampler[int]):
    """Hierarchically balance scene exposure and global overlap bins."""

    def __init__(
        self,
        scene_names: Sequence[str],
        overlaps: Sequence[float],
        *,
        num_replicas: int | None = None,
        rank: int | None = None,
        seed: int = 0,
        samples_per_epoch: int | None = None,
        min_overlap: float = 0.10,
    ):
        if len(scene_names) != len(overlaps):
            raise ValueError(
                "scene_names and overlaps must have equal length; "
                f"got {len(scene_names)} and {len(overlaps)}"
            )
        if num_replicas is None:
            num_replicas = (
                dist.get_world_size()
                if dist.is_available() and dist.is_initialized()
                else 1
            )
        if rank is None:
            rank = (
                dist.get_rank()
                if dist.is_available() and dist.is_initialized()
                else 0
            )
        if int(num_replicas) < 1:
            raise ValueError("num_replicas must be positive")
        if int(rank) < 0 or int(rank) >= int(num_replicas):
            raise ValueError(
                f"rank must be in [0, {num_replicas}), got {rank}"
            )
        minimum = float(min_overlap)
        if not math.isfinite(minimum) or minimum < 0.10 or minimum > 1.0:
            raise ValueError(
                f"min_overlap must be finite and in [0.10, 1.00], got {minimum!r}"
            )

        cells: Dict[Tuple[str, str], list[int]] = defaultdict(list)
        requested_scenes = {str(scene) for scene in scene_names}
        for index, (scene_name, overlap) in enumerate(zip(scene_names, overlaps)):
            value = float(overlap)
            if not math.isfinite(value):
                raise ValueError(
                    f"Overlap at index {index} must be finite, got {value!r}"
                )
            if value < minimum:
                continue
            cells[(str(scene_name), overlap_bin_name(value))].append(index)
        available_scenes = {scene for scene, _bin_name in cells}
        missing_scenes = sorted(requested_scenes - available_scenes)
        if missing_scenes:
            raise ValueError(
                "Every scene must have at least one pair satisfying min_overlap; "
                f"missing scenes: {missing_scenes}"
            )
        if not cells:
            raise ValueError(
                f"No pairs satisfy min_overlap={minimum:.3f}; "
                "cannot construct scene/overlap-balanced sampler"
            )
        missing_bins = [
            name
            for name in OVERLAP_BIN_NAMES
            if not any(bin_name == name for _scene, bin_name in cells)
        ]
        if missing_bins:
            raise ValueError(
                "Scene/overlap-balanced sampling requires every global bin; "
                f"missing bins: {missing_bins}"
            )

        self.scene_names = tuple(sorted(available_scenes))
        self.cells = dict(cells)
        self.index_cell = {
            index: key
            for key, indices in self.cells.items()
            for index in indices
        }
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        self.epoch = 0
        valid_count = sum(len(indices) for indices in self.cells.values())
        requested_total = (
            valid_count
            if samples_per_epoch is None or int(samples_per_epoch) <= 0
            else int(samples_per_epoch)
        )
        if requested_total < self.num_replicas:
            raise ValueError(
                "samples_per_epoch must provide at least one sample per rank; "
                f"got samples={requested_total}, replicas={self.num_replicas}"
            )
        self.num_samples = requested_total // self.num_replicas
        self.total_size = self.num_samples * self.num_replicas
        if self.total_size < len(self.scene_names):
            raise ValueError(
                "The DDP-aligned epoch is too small to expose every scene; "
                f"samples={self.total_size}, scenes={len(self.scene_names)}"
            )
        self.target_overlap_ratio = {
            name: 1.0 / len(OVERLAP_BIN_NAMES) for name in OVERLAP_BIN_NAMES
        }
        self.overlap_count_tolerance = 1
        self.cell_quotas, self.allocation_order = self._allocate_quotas(
            self.epoch
        )
        self.repeat_factors = {
            f"{scene}/{bin_name}": quota / len(self.cells[(scene, bin_name)])
            for (scene, bin_name), quota in self.cell_quotas.items()
        }

    def _allocate_quotas(
        self,
        epoch: int,
    ) -> Tuple[Dict[Tuple[str, str], int], list[Tuple[str, str]]]:
        scene_offset = int(epoch) % len(self.scene_names)
        scene_order = (
            self.scene_names[scene_offset:] + self.scene_names[:scene_offset]
        )
        bin_offset = int(epoch) % len(OVERLAP_BIN_NAMES)
        bin_order = (
            OVERLAP_BIN_NAMES[bin_offset:] + OVERLAP_BIN_NAMES[:bin_offset]
        )
        base, extra = divmod(self.total_size, len(self.scene_names))
        scene_quotas = {
            scene: base + int(index < extra)
            for index, scene in enumerate(scene_order)
        }
        bin_base, bin_extra = divmod(
            self.total_size, len(OVERLAP_BIN_NAMES)
        )
        bin_quotas = {
            name: bin_base + int(index < bin_extra)
            for index, name in enumerate(bin_order)
        }

        def solve_flow(
            *,
            limit_cells_to_capacity: bool,
        ) -> Counter[Tuple[str, str]] | None:
            source = ("source", "")
            sink = ("sink", "")
            residual: Dict[
                Tuple[Tuple[str, str], Tuple[str, str]], int
            ] = {}
            adjacency: Dict[
                Tuple[str, str], list[Tuple[str, str]]
            ] = defaultdict(list)

            def add_edge(
                start: Tuple[str, str],
                end: Tuple[str, str],
                capacity: int,
            ) -> None:
                residual[(start, end)] = int(capacity)
                residual[(end, start)] = 0
                adjacency[start].append(end)
                adjacency[end].append(start)

            for scene in scene_order:
                scene_node = ("scene", scene)
                add_edge(source, scene_node, scene_quotas[scene])
                for bin_name in bin_order:
                    if (scene, bin_name) not in self.cells:
                        continue
                    capacity = (
                        len(self.cells[(scene, bin_name)])
                        if limit_cells_to_capacity
                        else scene_quotas[scene]
                    )
                    add_edge(scene_node, ("bin", bin_name), capacity)
            for bin_name in bin_order:
                add_edge(("bin", bin_name), sink, bin_quotas[bin_name])

            flow = 0
            while flow < self.total_size:
                parent = {source: None}
                queue = [source]
                while queue and sink not in parent:
                    node = queue.pop(0)
                    for neighbor in adjacency[node]:
                        if (
                            neighbor not in parent
                            and residual[(node, neighbor)] > 0
                        ):
                            parent[neighbor] = node
                            queue.append(neighbor)
                if sink not in parent:
                    return None
                amount = self.total_size - flow
                node = sink
                while parent[node] is not None:
                    amount = min(amount, residual[(parent[node], node)])
                    node = parent[node]
                node = sink
                while parent[node] is not None:
                    residual[(parent[node], node)] -= amount
                    residual[(node, parent[node])] += amount
                    node = parent[node]
                flow += amount

            result: Counter[Tuple[str, str]] = Counter()
            for scene in scene_order:
                for bin_name in bin_order:
                    edge = (("bin", bin_name), ("scene", scene))
                    if edge in residual and residual[edge] > 0:
                        result[(scene, bin_name)] = residual[edge]
            return result

        scene_bin_counts = solve_flow(limit_cells_to_capacity=True)
        if scene_bin_counts is None:
            scene_bin_counts = solve_flow(limit_cells_to_capacity=False)
        if scene_bin_counts is None:
            raise ValueError(
                "Scene/bin availability cannot satisfy equal low/mid/high "
                "and equal-scene quotas for this epoch"
            )

        remaining = Counter(scene_bin_counts)
        scene_exposure: Counter[str] = Counter(
            dict.fromkeys(scene_order, 0)
        )
        scene_tie_rank = {
            scene: index for index, scene in enumerate(scene_order)
        }
        bin_remaining = Counter(
            {
                bin_name: sum(
                    remaining[(scene, bin_name)]
                    for scene in scene_order
                )
                for bin_name in bin_order
            }
        )
        allocation: list[Tuple[str, str]] = []
        bin_cursor = 0
        while len(allocation) < self.total_size:
            selected_bin = None
            for offset in range(len(bin_order)):
                candidate = bin_order[
                    (bin_cursor + offset) % len(bin_order)
                ]
                if bin_remaining[candidate] > 0:
                    selected_bin = candidate
                    bin_cursor = (
                        bin_order.index(candidate) + 1
                    ) % len(bin_order)
                    break
            if selected_bin is None:
                raise RuntimeError("Internal sampler quota allocation stalled")
            candidates = [
                scene
                for scene in scene_order
                if remaining[(scene, selected_bin)] > 0
            ]
            if not candidates:
                raise RuntimeError(
                    "Internal sampler has bin quota without a scene cell"
                )
            selected_scene = min(
                candidates,
                key=lambda scene: (
                    scene_exposure[scene],
                    scene_tie_rank[scene],
                ),
            )
            key = (selected_scene, selected_bin)
            allocation.append(key)
            remaining[key] -= 1
            bin_remaining[selected_bin] -= 1
            scene_exposure[selected_scene] += 1

        allocated_scenes = Counter(scene for scene, _bin_name in allocation)
        allocated_bins = Counter(dict.fromkeys(OVERLAP_BIN_NAMES, 0))
        allocated_bins.update(bin_name for _scene, bin_name in allocation)
        prefix_bins = Counter(dict.fromkeys(OVERLAP_BIN_NAMES, 0))
        for _scene, bin_name in allocation:
            prefix_bins[bin_name] += 1
            if max(prefix_bins.values()) - min(prefix_bins.values()) > 1:
                raise RuntimeError(
                    "Overlap-bin allocation prefix differs by more than one"
                )
        if max(allocated_scenes.values()) - min(allocated_scenes.values()) > 1:
            raise RuntimeError("Scene exposure quotas differ by more than one")
        if max(allocated_bins.values()) - min(allocated_bins.values()) > 1:
            raise RuntimeError("Overlap-bin quotas differ by more than one")
        return dict(scene_bin_counts), allocation

    @staticmethod
    def _sample_cell(
        indices: Sequence[int],
        quota: int,
        generator: torch.Generator,
    ) -> list[int]:
        sampled: list[int] = []
        while len(sampled) < quota:
            permutation = torch.randperm(
                len(indices),
                generator=generator,
            ).tolist()
            remaining = quota - len(sampled)
            sampled.extend(indices[position] for position in permutation[:remaining])
        return sampled

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        self.cell_quotas, self.allocation_order = self._allocate_quotas(
            self.epoch
        )
        self.repeat_factors = {
            f"{scene}/{bin_name}": quota / len(self.cells[(scene, bin_name)])
            for (scene, bin_name), quota in self.cell_quotas.items()
        }
        sampled = {
            key: self._sample_cell(self.cells[key], quota, generator)
            for key, quota in self.cell_quotas.items()
        }
        offsets: Counter[Tuple[str, str]] = Counter()
        global_indices = []
        for key in self.allocation_order:
            global_indices.append(sampled[key][offsets[key]])
            offsets[key] += 1
        actual_scenes = Counter(
            self.index_cell[index][0] for index in global_indices
        )
        actual_bins = Counter(dict.fromkeys(OVERLAP_BIN_NAMES, 0))
        actual_bins.update(
            self.index_cell[index][1] for index in global_indices
        )
        if max(actual_scenes.values()) - min(actual_scenes.values()) > 1:
            raise RuntimeError(
                "Generated global scene exposure differs by more than one"
            )
        if max(actual_bins.values()) - min(actual_bins.values()) > 1:
            raise RuntimeError(
                "Generated global overlap-bin exposure differs by more than one"
            )
        return iter(
            global_indices[self.rank : self.total_size : self.num_replicas]
        )

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

