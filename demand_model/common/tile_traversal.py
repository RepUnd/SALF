"""Method-neutral spatial tiling and deterministic traversal orders."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from .spatial_regions import Region


ScanOrder = Literal["vertical-track", "horizontal-track"]


@dataclass(frozen=True)
class Tile:
    tile_id: int
    grid_x: int
    grid_y: int
    region: Region
    along_predecessor: tuple[int, int] | None
    across_predecessor: tuple[int, int] | None


def tile_grid_shape(
    *, width: int, height: int, tile_width: int, tile_height: int
) -> tuple[int, int]:
    if min(width, height) < 0:
        raise ValueError("feature-map dimensions must be nonnegative")
    if min(tile_width, tile_height) <= 0:
        raise ValueError("tile dimensions must be positive")
    return math.ceil(width / tile_width), math.ceil(height / tile_height)


def generate_tiles(
    *,
    width: int,
    height: int,
    tile_width: int,
    tile_height: int,
    scan_order: ScanOrder = "vertical-track",
) -> list[Tile]:
    """Generate clipped boundary tiles with explicit predecessor metadata."""

    tiles_x, tiles_y = tile_grid_shape(
        width=width,
        height=height,
        tile_width=tile_width,
        tile_height=tile_height,
    )
    if scan_order == "vertical-track":
        coordinates = (
            (grid_x, grid_y)
            for grid_x in range(tiles_x)
            for grid_y in range(tiles_y)
        )
    elif scan_order == "horizontal-track":
        coordinates = (
            (grid_x, grid_y)
            for grid_y in range(tiles_y)
            for grid_x in range(tiles_x)
        )
    else:
        raise ValueError(f"unsupported scan order: {scan_order}")

    result = []
    for tile_id, (grid_x, grid_y) in enumerate(coordinates):
        if scan_order == "vertical-track":
            along = (grid_x, grid_y - 1) if grid_y else None
            across = (grid_x - 1, grid_y) if grid_x else None
        else:
            along = (grid_x - 1, grid_y) if grid_x else None
            across = (grid_x, grid_y - 1) if grid_y else None
        result.append(
            Tile(
                tile_id=tile_id,
                grid_x=grid_x,
                grid_y=grid_y,
                region=Region(
                    x0=grid_x * tile_width,
                    x1=min((grid_x + 1) * tile_width, width),
                    y0=grid_y * tile_height,
                    y1=min((grid_y + 1) * tile_height, height),
                ),
                along_predecessor=along,
                across_predecessor=across,
            )
        )
    return result

