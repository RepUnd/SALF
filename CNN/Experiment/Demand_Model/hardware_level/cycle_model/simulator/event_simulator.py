from __future__ import annotations

from hardware_level.cycle_model.schedule.operation_schedule import Operation, ScheduledOperation
from hardware_level.cycle_model.simulator.resource_state import ResourceState


def schedule_operations(operations: list[Operation]) -> list[ScheduledOperation]:
    """Schedule ordered operations against dependencies and exclusive resources."""

    resources = ResourceState()
    completed: dict[str, int] = {}
    scheduled: list[ScheduledOperation] = []
    for operation in operations:
        missing = [name for name in operation.dependencies if name not in completed]
        if missing:
            raise ValueError(f"{operation.name} has unscheduled dependencies: {missing}")
        dependency_ready = max((completed[name] for name in operation.dependencies), default=0)
        start = max(dependency_ready, resources.ready_cycle(operation.resource))
        end = start + operation.duration_cycles
        scheduled.append(ScheduledOperation(operation=operation, start_cycle=start, end_cycle=end))
        completed[operation.name] = end
        resources.reserve_until(operation.resource, end)
    return scheduled
