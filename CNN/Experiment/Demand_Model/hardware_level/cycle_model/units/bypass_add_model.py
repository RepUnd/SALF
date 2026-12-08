from __future__ import annotations

from dataclasses import dataclass

from hardware_level.cycle_model.units.base import ceil_div


@dataclass(frozen=True)
class BypassAddModel:
    """Parallel lane-based element-wise residual add model."""

    lanes: int
    lane_bits: int
    bytes_per_element: int = 1
    startup_cycles: int = 0

    @property
    def bytes_per_cycle(self) -> int:
        if self.lanes <= 0:
            raise ValueError("lanes must be positive")
        if self.lane_bits <= 0 or self.lane_bits % 8 != 0:
            raise ValueError("lane_bits must be a positive multiple of 8")
        return self.lanes * (self.lane_bits // 8)

    @property
    def elements_per_cycle(self) -> int:
        if self.bytes_per_element <= 0:
            raise ValueError("bytes_per_element must be positive")
        return self.bytes_per_cycle // self.bytes_per_element

    def add_cycles(self, elements: int) -> int:
        return self.startup_cycles + ceil_div(max(elements, 0), self.elements_per_cycle)
