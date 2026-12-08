"""Method-neutral storage, traffic, compute, and lifetime primitives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .spatial_regions import Region, disjoint_union, region_area, subtract_regions


def region_elements(regions: Iterable[Region], channels: int) -> int:
    if channels < 0:
        raise ValueError("channels must be nonnegative")
    return region_area(regions) * channels


def region_bytes(
    regions: Iterable[Region], *, channels: int, bytes_per_element: int
) -> int:
    if bytes_per_element <= 0:
        raise ValueError("bytes_per_element must be positive")
    return region_elements(regions, channels) * bytes_per_element


def conv_macs(
    output_regions: Iterable[Region],
    *,
    input_channels: int,
    output_channels: int,
    kernel_size: int | tuple[int, int],
    groups: int = 1,
) -> int:
    if min(input_channels, output_channels, groups) <= 0:
        raise ValueError("channel and group counts must be positive")
    if input_channels % groups:
        raise ValueError("input_channels must be divisible by groups")
    if isinstance(kernel_size, int):
        kh = kw = kernel_size
    else:
        kh, kw = kernel_size
    if min(kh, kw) <= 0:
        raise ValueError("kernel dimensions must be positive")
    macs_per_output = (input_channels // groups) * kh * kw
    return region_area(output_regions) * output_channels * macs_per_output


def newly_required_regions(
    required: Iterable[Region], reusable: Iterable[Region]
) -> list[Region]:
    """Return the required union not covered by reusable regions."""

    return subtract_regions(disjoint_union(required), disjoint_union(reusable))


@dataclass(frozen=True)
class LiveAllocation:
    """One allocation live over execution steps ``[available, release)``."""

    allocation_id: str
    size_B: int
    available: int
    release: int

    def __post_init__(self) -> None:
        if self.size_B < 0:
            raise ValueError("allocation size must be nonnegative")
        if self.available < 0 or self.release < self.available:
            raise ValueError("invalid allocation lifetime")

    def live_at(self, step: int) -> bool:
        return self.available <= step < self.release


def live_bytes_at(allocations: Iterable[LiveAllocation], step: int) -> int:
    if step < 0:
        raise ValueError("execution step must be nonnegative")
    return sum(item.size_B for item in allocations if item.live_at(step))


def peak_live_bytes(
    allocations: Iterable[LiveAllocation], *, step_count: int | None = None
) -> tuple[int, int | None]:
    """Return ``(peak bytes, first peak step)`` for a lifetime schedule."""

    items = tuple(allocations)
    if step_count is None:
        step_count = max((item.release for item in items), default=0)
    if step_count < 0:
        raise ValueError("step_count must be nonnegative")
    if step_count == 0:
        return 0, None
    values = [live_bytes_at(items, step) for step in range(step_count)]
    peak = max(values)
    return peak, values.index(peak)


def fps_from_macs(
    effective_macs_per_frame: int,
    *,
    compute_tops: float,
    operations_per_mac: float,
) -> float:
    if effective_macs_per_frame <= 0:
        raise ValueError("effective_macs_per_frame must be positive")
    if compute_tops <= 0 or operations_per_mac <= 0:
        raise ValueError("compute rates must be positive")
    macs_per_second = compute_tops * 1e12 / operations_per_mac
    return macs_per_second / effective_macs_per_frame


def required_bandwidth_gbps(
    activation_ema_B_per_frame: int,
    *,
    target_fps: float,
) -> float:
    """Return effective feature-payload bandwidth required at ``target_fps``."""

    if activation_ema_B_per_frame < 0:
        raise ValueError("activation EMA must be nonnegative")
    if target_fps < 0:
        raise ValueError("target_fps must be nonnegative")
    return activation_ema_B_per_frame * target_fps / 1e9


def compute_bound_bandwidth_gbps(
    activation_ema_B_per_frame: int,
    *,
    compute_fps: float,
) -> float:
    """Return bandwidth at which I/O time equals the compute-only frame time."""

    if compute_fps < 0:
        raise ValueError("compute_fps must be nonnegative")
    return required_bandwidth_gbps(
        activation_ema_B_per_frame,
        target_fps=compute_fps,
    )


def meets_constraints(
    *,
    peak_buffer_B: int,
    buffer_budget_B: int,
    fps: float,
    minimum_fps: float,
) -> bool:
    if min(peak_buffer_B, buffer_budget_B) < 0:
        raise ValueError("buffer values must be nonnegative")
    if fps < 0 or minimum_fps < 0:
        raise ValueError("FPS values must be nonnegative")
    return peak_buffer_B <= buffer_budget_B and fps >= minimum_fps
