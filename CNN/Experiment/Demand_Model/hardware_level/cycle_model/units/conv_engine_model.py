from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ConvEngineModel:
    clusters: int = 6
    sa_rows: int = 32
    sa_cols: int = 32

    @property
    def macs_per_cycle(self) -> int:
        return self.clusters * self.sa_rows * self.sa_cols

    @property
    def fill_drain_cycles(self) -> int:
        return self.sa_rows + self.sa_cols - 2

    def cycles_per_wave(self, k: int) -> int:
        return k + self.fill_drain_cycles
