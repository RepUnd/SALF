"""Small half-open 2D region helpers for tile-level SALF analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class Region:
    x0: int
    x1: int
    y0: int
    y1: int

    @property
    def width(self) -> int:
        return max(self.x1 - self.x0, 0)

    @property
    def height(self) -> int:
        return max(self.y1 - self.y0, 0)

    @property
    def area(self) -> int:
        return self.width * self.height

    def clip(self, width: int, height: int) -> "Region":
        return Region(
            x0=max(0, min(self.x0, width)),
            x1=max(0, min(self.x1, width)),
            y0=max(0, min(self.y0, height)),
            y1=max(0, min(self.y1, height)),
        )

    def intersection(self, other: "Region") -> "Region | None":
        overlap = Region(
            x0=max(self.x0, other.x0),
            x1=min(self.x1, other.x1),
            y0=max(self.y0, other.y0),
            y1=min(self.y1, other.y1),
        )
        return overlap if overlap.area else None

    def subtract(self, cut: "Region") -> list["Region"]:
        overlap = self.intersection(cut)
        if overlap is None:
            return [self]
        pieces = [
            Region(self.x0, overlap.x0, self.y0, self.y1),
            Region(overlap.x1, self.x1, self.y0, self.y1),
            Region(overlap.x0, overlap.x1, self.y0, overlap.y0),
            Region(overlap.x0, overlap.x1, overlap.y1, self.y1),
        ]
        return [piece for piece in pieces if piece.area]

    def text(self) -> str:
        return f"[{self.x0}:{self.x1},{self.y0}:{self.y1}]"


def subtract_regions(regions: Iterable[Region], cuts: Iterable[Region]) -> list[Region]:
    pieces = list(regions)
    for cut in cuts:
        next_pieces = []
        for piece in pieces:
            next_pieces.extend(piece.subtract(cut))
        pieces = next_pieces
    return pieces


def disjoint_union(regions: Iterable[Region]) -> list[Region]:
    """Return non-overlapping pieces with the same union as the input."""
    union: list[Region] = []
    for region in regions:
        union.extend(subtract_regions([region], union))
    return union


def region_area(regions: Iterable[Region]) -> int:
    """Return exact union area using an x-axis sweep.

    Materializing a disjoint union is useful when the resulting rectangles are
    consumed later, but it can fragment heavily for the long overlap stripes
    created by a full-resolution tile scan.  Area accounting needs only the
    measure of the union, so use sweep-line events instead.
    """

    values = tuple(region for region in regions if region.area)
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
