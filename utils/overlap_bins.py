from __future__ import annotations

import math
from types import MappingProxyType
from typing import Final, Mapping

OVERLAP_BIN_RANGES: Final[Mapping[str, tuple[float, float]]] = MappingProxyType(
    {
        "low": (0.10, 0.30),
        "mid": (0.30, 0.60),
        "high": (0.60, 1.00),
    }
)
OVERLAP_BIN_NAMES: Final = tuple(OVERLAP_BIN_RANGES)


def overlap_bin_index(overlap: float) -> int:
    try:
        value = float(overlap)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid overlap value: {overlap!r}") from exc

    ranges = tuple(OVERLAP_BIN_RANGES.values())
    minimum = ranges[0][0]
    maximum = ranges[-1][1]
    if not math.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(
            f"Overlap must be finite and in [{minimum:.2f}, {maximum:.2f}], "
            f"got {value!r}"
        )

    last_index = len(ranges) - 1
    for index, (lower, upper) in enumerate(ranges):
        if lower <= value < upper or index == last_index and value == upper:
            return index
    raise ValueError(f"Overlap {value!r} does not fall in a configured bin")


def overlap_bin_name(overlap: float) -> str:
    return OVERLAP_BIN_NAMES[overlap_bin_index(overlap)]
