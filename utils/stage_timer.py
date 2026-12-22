from __future__ import annotations

import time
from contextlib import contextmanager

import torch


class StageTimer:
    """Optional named CPU/CUDA stage timer; disabled mode performs no sync."""

    def __init__(self, *, enabled: bool, device: torch.device):
        self.enabled = bool(enabled)
        self.device = device
        self._values = {}
        self._active = False

    @contextmanager
    def stage(self, name: str):
        if not self.enabled:
            yield
            return
        if self._active:
            raise RuntimeError("StageTimer does not support nested stages")
        self._active = True
        if self.device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            try:
                yield
            finally:
                end.record()
                end.synchronize()
                elapsed = float(start.elapsed_time(end)) / 1000.0
                self._values[name] = self._values.get(name, 0.0) + elapsed
                self._active = False
        else:
            start_time = time.perf_counter()
            try:
                yield
            finally:
                elapsed = time.perf_counter() - start_time
                self._values[name] = self._values.get(name, 0.0) + elapsed
                self._active = False

    def metrics(self):
        return {f"time_{name}": value for name, value in self._values.items()}
