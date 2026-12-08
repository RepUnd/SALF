"""Method-neutral half-open spatial-region operations.

All coordinates use ``[x0, x1) x [y0, y1)`` integer rectangles.  This module
contains geometry only: it deliberately has no knowledge of fusion segments,
overlap policies, accelerator buffers, or model-specific search spaces.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True, order=True)
class Region:
    """A possibly empty half-open two-dimensional integer rectangle."""

    x0: int
    x1: int
    y0: int
    y1: int

    def __post_init__(self) -> None:
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise ValueError(f"invalid half-open region: {self}")

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def empty(self) -> bool:
        return self.area == 0

    def clip(self, width: int, height: int) -> "Region":
        """Clip the rectangle to ``[0, width) x [0, height)``."""

        if width < 0 or height < 0:
            raise ValueError("feature-map dimensions must be nonnegative")
        return Region(
            x0=max(0, min(self.x0, width)),
            x1=max(0, min(self.x1, width)),
            y0=max(0, min(self.y0, height)),
            y1=max(0, min(self.y1, height)),
        )

    def intersection(self, other: "Region") -> "Region | None":
        x0 = max(self.x0, other.x0)
        x1 = min(self.x1, other.x1)
        y0 = max(self.y0, other.y0)
        y1 = min(self.y1, other.y1)
        if x1 <= x0 or y1 <= y0:
            return None
        return Region(x0=x0, x1=x1, y0=y0, y1=y1)

    def subtract(self, cut: "Region") -> list["Region"]:
        """Return disjoint rectangles covering ``self`` minus ``cut``."""

        overlap = self.intersection(cut)
        if overlap is None:
            return [] if self.empty else [self]
        pieces = (
            Region(self.x0, overlap.x0, self.y0, self.y1),
            Region(overlap.x1, self.x1, self.y0, self.y1),
            Region(overlap.x0, overlap.x1, self.y0, overlap.y0),
            Region(overlap.x0, overlap.x1, overlap.y1, self.y1),
        )
        return [piece for piece in pieces if not piece.empty]

    def text(self) -> str:
        return f"[{self.x0}:{self.x1},{self.y0}:{self.y1}]"


def subtract_regions(
    regions: Iterable[Region], cuts: Iterable[Region]
) -> list[Region]:
    """Subtract the union of ``cuts`` from the union of ``regions``."""

    pieces = [region for region in regions if not region.empty]
    for cut in cuts:
        if cut.empty:
            continue
        next_pieces: list[Region] = []
        for piece in pieces:
            next_pieces.extend(piece.subtract(cut))
        pieces = next_pieces
    return pieces


def disjoint_union(regions: Iterable[Region]) -> list[Region]:
    """Return nonoverlapping rectangles with the same union as ``regions``."""

    result: list[Region] = []
    for region in regions:
        if not region.empty:
            result.extend(subtract_regions([region], result))
    return result


def intersections(
    first: Iterable[Region], second: Iterable[Region]
) -> list[Region]:
    """Return a disjoint representation of the intersection of two unions."""

    overlaps: list[Region] = []
    for left in first:
        for right in second:
            overlap = left.intersection(right)
            if overlap is not None:
                overlaps.append(overlap)
    return disjoint_union(overlaps)


def region_area(regions: Iterable[Region]) -> int:
    """Return exact union area without materializing fragmented rectangles."""

    values = tuple(region for region in regions if not region.empty)
    if not values:
        return 0
    if len(values) == 1:
        return values[0].area
    if len(values) == 2:
        overlap = values[0].intersection(values[1])
        return values[0].area + values[1].area - (
            overlap.area if overlap is not None else 0
        )

    events: dict[int, list[tuple[int, int, int]]] = {}
    for region in values:
        events.setdefault(region.x0, []).append((1, region.y0, region.y1))
        events.setdefault(region.x1, []).append((-1, region.y0, region.y1))

    active: dict[tuple[int, int], int] = {}
    previous_x = min(events)
    covered_y = 0
    area = 0
    for x in sorted(events):
        area += (x - previous_x) * covered_y
        for delta, y0, y1 in events[x]:
            interval = (y0, y1)
            count = active.get(interval, 0) + delta
            if count:
                active[interval] = count
            else:
                active.pop(interval, None)

        covered_y = 0
        end: int | None = None
        for y0, y1 in sorted(active):
            if end is None or y0 > end:
                covered_y += y1 - y0
                end = y1
            elif y1 > end:
                covered_y += y1 - end
                end = y1
        previous_x = x
    return area
