"""Shared coordinate-level cost representation for overlap handling.

The required, along-track, and across-track regions all refer to the same
feature tensor.  This layer accounts for exact activation elements and bytes.
It intentionally does not infer convolution MACs from input-region area;
method/model adapters must project recomputed input regions into their exact
operator execution domains before charging MACs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from common.cost_primitives import region_bytes
from common.spatial_regions import (
    Region,
    disjoint_union,
    intersections,
    region_area,
    subtract_regions,
)


@dataclass(frozen=True)
class OverlapContext:
    """Spatial state visible while evaluating one operator at one tile."""

    required_regions: tuple[Region, ...]
    previous_along_regions: tuple[Region, ...] = ()
    previous_across_regions: tuple[Region, ...] = ()
    channels: int = 1
    bytes_per_element: int = 1
    external_write_count: int = 1
    external_read_count: int = 1

    def __post_init__(self) -> None:
        if self.channels <= 0 or self.bytes_per_element <= 0:
            raise ValueError("channels and bytes_per_element must be positive")
        if min(self.external_write_count, self.external_read_count) < 0:
            raise ValueError("external transfer counts must be nonnegative")


@dataclass(frozen=True)
class OverlapPartition:
    """Disjoint decomposition of required data by predecessor availability."""

    required_regions: tuple[Region, ...]
    along_overlap_regions: tuple[Region, ...]
    across_only_overlap_regions: tuple[Region, ...]
    fresh_regions: tuple[Region, ...]


@dataclass(frozen=True)
class StrategyCost:
    """One strategy's action and exact activation-byte accounting."""

    strategy: str
    required_regions: tuple[Region, ...]
    fresh_regions: tuple[Region, ...]
    computed_regions: tuple[Region, ...]
    along_internal_reuse_regions: tuple[Region, ...]
    across_internal_reuse_regions: tuple[Region, ...]
    external_reuse_regions: tuple[Region, ...]
    recomputed_overlap_regions: tuple[Region, ...]
    channels: int
    bytes_per_element: int
    required_B: int
    fresh_B: int
    computed_input_B: int
    internal_reuse_B: int
    external_reuse_write_B: int
    external_reuse_read_B: int
    external_reuse_ema_B: int
    recomputed_overlap_elements: int


@dataclass(frozen=True)
class AggregateStrategyCost:
    """Aggregate over execution steps; operations in one step are concurrent."""

    step_count: int
    peak_internal_reuse_B: int
    total_external_reuse_write_B: int
    total_external_reuse_read_B: int
    total_external_reuse_ema_B: int
    total_recomputed_overlap_elements: int
    total_computed_input_B: int


def partition_overlap(context: OverlapContext) -> OverlapPartition:
    """Partition required data with along-track reuse taking precedence.

    Across-track overlap is evaluated after removing the along-track overlap,
    which prevents a corner shared by both predecessors from being charged
    twice.
    """

    required = disjoint_union(context.required_regions)
    along = intersections(required, context.previous_along_regions)
    after_along = subtract_regions(required, along)
    across_only = intersections(after_along, context.previous_across_regions)
    fresh = subtract_regions(after_along, across_only)
    return OverlapPartition(
        required_regions=tuple(required),
        along_overlap_regions=tuple(along),
        across_only_overlap_regions=tuple(across_only),
        fresh_regions=tuple(fresh),
    )


def build_strategy_cost(
    context: OverlapContext,
    *,
    strategy: str,
    across_action: str,
) -> StrategyCost:
    """Build IC/II/IE costs from one shared overlap partition.

    Along-track overlap is internally reused by all three strategies.
    ``across_action`` must be ``internal``, ``external``, or ``recompute``.
    """

    normalized_action = across_action.strip().lower()
    if normalized_action not in {"internal", "external", "recompute"}:
        raise ValueError(f"unsupported across-track action: {across_action}")
    partition = partition_overlap(context)
    across = partition.across_only_overlap_regions
    across_internal = across if normalized_action == "internal" else ()
    external = across if normalized_action == "external" else ()
    recomputed = across if normalized_action == "recompute" else ()
    computed = tuple(disjoint_union([*partition.fresh_regions, *recomputed]))
    internal = tuple(
        disjoint_union(
            [*partition.along_overlap_regions, *across_internal]
        )
    )

    def bytes_for(regions: Iterable[Region]) -> int:
        return region_bytes(
            regions,
            channels=context.channels,
            bytes_per_element=context.bytes_per_element,
        )

    external_bytes = bytes_for(external)
    external_write_b = external_bytes * context.external_write_count
    external_read_b = external_bytes * context.external_read_count
    return StrategyCost(
        strategy=strategy.upper(),
        required_regions=partition.required_regions,
        fresh_regions=partition.fresh_regions,
        computed_regions=computed,
        along_internal_reuse_regions=partition.along_overlap_regions,
        across_internal_reuse_regions=tuple(across_internal),
        external_reuse_regions=tuple(external),
        recomputed_overlap_regions=tuple(recomputed),
        channels=context.channels,
        bytes_per_element=context.bytes_per_element,
        required_B=bytes_for(partition.required_regions),
        fresh_B=bytes_for(partition.fresh_regions),
        computed_input_B=bytes_for(computed),
        internal_reuse_B=bytes_for(internal),
        external_reuse_write_B=external_write_b,
        external_reuse_read_B=external_read_b,
        external_reuse_ema_B=external_write_b + external_read_b,
        recomputed_overlap_elements=(
            region_area(recomputed) * context.channels
        ),
    )


def aggregate_strategy_steps(
    steps: Iterable[Iterable[StrategyCost]],
) -> AggregateStrategyCost:
    """Aggregate costs over sequential steps with concurrent operations."""

    normalized_steps = [tuple(step) for step in steps]
    return AggregateStrategyCost(
        step_count=len(normalized_steps),
        peak_internal_reuse_B=max(
            (sum(item.internal_reuse_B for item in step) for step in normalized_steps),
            default=0,
        ),
        total_external_reuse_write_B=sum(
            item.external_reuse_write_B
            for step in normalized_steps
            for item in step
        ),
        total_external_reuse_read_B=sum(
            item.external_reuse_read_B
            for step in normalized_steps
            for item in step
        ),
        total_external_reuse_ema_B=sum(
            item.external_reuse_ema_B
            for step in normalized_steps
            for item in step
        ),
        total_recomputed_overlap_elements=sum(
            item.recomputed_overlap_elements
            for step in normalized_steps
            for item in step
        ),
        total_computed_input_B=sum(
            item.computed_input_B
            for step in normalized_steps
            for item in step
        ),
    )

