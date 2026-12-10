"""SALF adapter for method-neutral overlap-handling primitives.

This module is intentionally limited to type conversion and strategy
evaluation.  SALF remains responsible for segment formation, operation order,
configuration feasibility, and complete-network partition selection.
"""

from __future__ import annotations

from collections.abc import Iterable

from common.spatial_regions import Region as CommonRegion
from overlap_handling_strategies import (
    OverlapContext,
    StrategyCost,
    evaluate,
)
from salf.regions import Region as SalfRegion


def to_common_region(region: SalfRegion | CommonRegion) -> CommonRegion:
    if isinstance(region, CommonRegion):
        return region
    return CommonRegion(
        x0=int(region.x0),
        x1=int(region.x1),
        y0=int(region.y0),
        y1=int(region.y1),
    )


def to_salf_region(region: CommonRegion | SalfRegion) -> SalfRegion:
    if isinstance(region, SalfRegion):
        return region
    return SalfRegion(
        x0=int(region.x0),
        x1=int(region.x1),
        y0=int(region.y0),
        y1=int(region.y1),
    )


def to_common_regions(
    regions: Iterable[SalfRegion | CommonRegion],
) -> tuple[CommonRegion, ...]:
    return tuple(to_common_region(region) for region in regions)


def to_salf_regions(
    regions: Iterable[CommonRegion | SalfRegion],
) -> list[SalfRegion]:
    return [to_salf_region(region) for region in regions]


def evaluate_salf_overlap(
    strategy: str,
    *,
    required_regions: Iterable[SalfRegion | CommonRegion],
    previous_along_regions: Iterable[SalfRegion | CommonRegion] = (),
    previous_across_regions: Iterable[SalfRegion | CommonRegion] = (),
    channels: int,
    bytes_per_element: int,
    external_write_count: int = 1,
    external_read_count: int = 1,
) -> StrategyCost:
    """Evaluate one SALF operation/tile using the shared strategy semantics."""

    context = OverlapContext(
        required_regions=to_common_regions(required_regions),
        previous_along_regions=to_common_regions(previous_along_regions),
        previous_across_regions=to_common_regions(previous_across_regions),
        channels=channels,
        bytes_per_element=bytes_per_element,
        external_write_count=external_write_count,
        external_read_count=external_read_count,
    )
    return evaluate(strategy, context)

