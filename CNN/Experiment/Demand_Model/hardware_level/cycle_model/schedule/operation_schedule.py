from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Operation:
    """One pre-RTL operation with explicit dependencies and resource use."""

    name: str
    resource: str
    duration_cycles: int
    dependencies: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ScheduledOperation:
    operation: Operation
    start_cycle: int
    end_cycle: int
