from __future__ import annotations

import math
from dataclasses import dataclass


def ceil_div(value: int, divisor: int) -> int:
    if divisor <= 0:
        raise ValueError("divisor must be positive")
    return math.ceil(value / divisor)


@dataclass(frozen=True)
class StreamUnitModel:
    name: str
    elements_per_cycle: int
    startup_cycles: int = 0

    def cycles_for_elements(self, elements: int) -> int:
        return self.startup_cycles + ceil_div(max(elements, 0), self.elements_per_cycle)
