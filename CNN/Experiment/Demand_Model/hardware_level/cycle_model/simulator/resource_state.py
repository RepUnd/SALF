from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ResourceState:
    available_cycle: dict[str, int] = field(default_factory=dict)

    def ready_cycle(self, resource: str) -> int:
        return self.available_cycle.get(resource, 0)

    def reserve_until(self, resource: str, cycle: int) -> None:
        self.available_cycle[resource] = cycle
