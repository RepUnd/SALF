from __future__ import annotations

from dataclasses import dataclass

from hardware_level.cycle_model.units.base import ceil_div


@dataclass(frozen=True)
class SfmbBbiModel:
    read_bytes_per_cycle: int
    write_bytes_per_cycle: int
    startup_cycles: int = 0

    def read_cycles(self, num_bytes: int) -> int:
        return self.startup_cycles + ceil_div(max(num_bytes, 0), self.read_bytes_per_cycle)

    def write_cycles(self, num_bytes: int) -> int:
        return self.startup_cycles + ceil_div(max(num_bytes, 0), self.write_bytes_per_cycle)
