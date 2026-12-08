from __future__ import annotations

from dataclasses import dataclass

from hardware_level.cycle_model.units.base import ceil_div


@dataclass(frozen=True)
class ChannelRouterModel:
    lanes: int
    lane_bits: int
    bytes_per_element: int = 1
    startup_cycles: int = 0
    branch_switch_cycles: int = 1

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

    def split_view_cycles(self, channel_ranges: int) -> int:
        return self.startup_cycles + max(channel_ranges - 1, 0) * self.branch_switch_cycles

    def virtual_concat_control_cycles(self, branches: int) -> int:
        return max(branches - 1, 0) * self.branch_switch_cycles

    def materialized_concat_cycles(self, elements: int, *, branches: int = 2) -> int:
        data_cycles = ceil_div(max(elements, 0), self.elements_per_cycle)
        return self.startup_cycles + self.virtual_concat_control_cycles(branches) + data_cycles
