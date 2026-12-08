from __future__ import annotations

import math
from collections import Counter
from typing import Iterable

from hardware_level.cycle_model.common.data_types import LayerTransform, Region, TileSchedule
from hardware_level.cycle_model.schedule.backward_region_mapper import backward_map_tile


def subtract_regions(region: Region, cuts: Iterable[Region]) -> list[Region]:
    pieces = [region]
    for cut in cuts:
        next_pieces: list[Region] = []
        for piece in pieces:
            next_pieces.extend(piece.subtract(cut))
        pieces = next_pieces
    return pieces


def _category(
    *,
    grid_y: int,
    grid_x: int,
    tiles_h: int,
    tiles_w: int,
    output_region: Region,
    tile_h: int,
    tile_w: int,
) -> str:
    labels: list[str] = []
    if grid_x == 0 and grid_y == 0:
        labels.append("first")
    elif grid_y == 0:
        labels.append("track-transition")
    else:
        labels.append("along-track")
    if output_region.h < tile_h or output_region.w < tile_w:
        labels.append("edge")
    if grid_x == tiles_w - 1 and grid_y == tiles_h - 1:
        labels.append("last")
    return "+".join(labels)


def build_linear_segment_tile_schedule(
    transforms: list[LayerTransform],
    *,
    tile_h: int,
    tile_w: int,
    bytes_per_element: int = 1,
    scan_order: str = "falcon_vertical_track_y_then_x",
) -> list[TileSchedule]:
    """Build a full-frame II input-reuse schedule for a linear segment.

    The schedule scans y first inside each x track. Reuse sources are the
    previous y tile in the current track and the corresponding y tile in the
    previous x track. This models an II policy for the segment input only.
    """

    if scan_order != "falcon_vertical_track_y_then_x":
        raise ValueError(f"Unsupported scan order: {scan_order}")
    if not transforms:
        raise ValueError("At least one transform is required")

    last = transforms[-1]
    tiles_h = math.ceil(last.output_h / tile_h)
    tiles_w = math.ceil(last.output_w / tile_w)
    schedules: list[TileSchedule] = []
    by_grid: dict[tuple[int, int], TileSchedule] = {}

    for grid_x in range(tiles_w):
        for grid_y in range(tiles_h):
            output_region = Region(
                y0=grid_y * tile_h,
                x0=grid_x * tile_w,
                y1=min((grid_y + 1) * tile_h, last.output_h),
                x1=min((grid_x + 1) * tile_w, last.output_w),
            )
            layer_regions = backward_map_tile(
                output_region,
                transforms,
                bytes_per_element=bytes_per_element,
            )
            input_region = layer_regions[0].input_valid
            sources: list[TileSchedule] = []
            if grid_y > 0:
                sources.append(by_grid[(grid_x, grid_y - 1)])
            if grid_x > 0:
                sources.append(by_grid[(grid_x - 1, grid_y)])

            reuse_source_ids: list[int] = []
            reuse_regions: list[Region] = []
            for source in sources:
                overlap = input_region.intersection(source.input_region)
                if overlap is not None:
                    reuse_source_ids.append(source.tile_id)
                    reuse_regions.append(overlap)
            new_regions = subtract_regions(input_region, reuse_regions)

            schedule = TileSchedule(
                tile_id=len(schedules),
                grid_y=grid_y,
                grid_x=grid_x,
                category=_category(
                    grid_y=grid_y,
                    grid_x=grid_x,
                    tiles_h=tiles_h,
                    tiles_w=tiles_w,
                    output_region=output_region,
                    tile_h=tile_h,
                    tile_w=tile_w,
                ),
                output_region=output_region,
                input_region=input_region,
                input_channels=transforms[0].input_c,
                output_channels=last.output_c,
                bytes_per_element=bytes_per_element,
                layer_regions=layer_regions,
                reuse_source_ids=reuse_source_ids,
                reuse_regions=reuse_regions,
                new_input_regions=new_regions,
            )
            schedules.append(schedule)
            by_grid[(grid_x, grid_y)] = schedule
    return schedules


def schedule_summary(schedules: list[TileSchedule]) -> dict:
    if not schedules:
        return {}
    output_area = sum(tile.output_region.area for tile in schedules)
    total_input_b = sum(tile.input_bytes for tile in schedules)
    total_new_input_b = sum(tile.new_input_bytes for tile in schedules)
    unique_input_b = max(tile.input_region.y1 for tile in schedules) * max(
        tile.input_region.x1 for tile in schedules
    ) * schedules[0].input_channels * schedules[0].bytes_per_element
    return {
        "tile_events": len(schedules),
        "categories": dict(Counter(tile.category for tile in schedules)),
        "covered_output_area": output_area,
        "unique_segment_input_bytes": unique_input_b,
        "no_reuse_input_bytes": total_input_b,
        "ii_new_input_bytes": total_new_input_b,
        "ii_reuse_bytes": total_input_b - total_new_input_b,
        "output_bytes": sum(tile.output_bytes for tile in schedules),
        "peak_input_bytes": max(tile.input_bytes for tile in schedules),
        "peak_reuse_consumed_per_tile_bytes": max(tile.reuse_bytes for tile in schedules),
        "peak_new_input_bytes": max(tile.new_input_bytes for tile in schedules),
    }
