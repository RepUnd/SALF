"""Coordinate-level IC/II overlap trace for YOLO convolution operations."""

from __future__ import annotations

import math
from typing import Any

from hardware_level.cycle_model.common.data_types import Region
from hardware_level.cycle_model.schedule.tile_schedule import subtract_regions


TRACE_MODEL = "yolo-conv-coordinate-overlap-event-trace-v2"


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _conv_event_cycles(
    spec: dict[str, Any],
    *,
    output_area: int,
    input_bytes: int,
    bytes_act: int,
    conv_clusters: int,
    sa_rows: int,
    sa_cols: int,
    k_align: int,
    sfmb_read_bytes_per_cycle: int,
    sfmb_write_bytes_per_cycle: int,
) -> int:
    k_raw = spec["kernel_h"] * spec["kernel_w"] * spec["in_c"]
    k_eff = _ceil_div(k_raw, k_align) * k_align if k_align > 0 else k_raw
    channel_blocks = _ceil_div(spec["out_c"], sa_rows)
    spatial_blocks = _ceil_div(max(output_area, 0), sa_cols)
    waves = _ceil_div(channel_blocks * spatial_blocks, conv_clusters)
    compute_cycles = waves * (k_eff + sa_rows + sa_cols - 2)
    read_cycles = _ceil_div(input_bytes, sfmb_read_bytes_per_cycle)
    output_bytes = output_area * spec["out_c"] * bytes_act
    write_cycles = _ceil_div(output_bytes, sfmb_write_bytes_per_cycle)
    return max(read_cycles, compute_cycles) + write_cycles


def _shape_chw(shape: Any) -> tuple[int, int, int] | None:
    if (
        isinstance(shape, list)
        and len(shape) == 4
        and all(isinstance(value, (int, float)) for value in shape)
    ):
        return int(shape[1]), int(shape[2]), int(shape[3])
    return None


def _union_area(regions: list[Region]) -> int:
    disjoint: list[Region] = []
    for region in regions:
        pieces = [region]
        for existing in disjoint:
            next_pieces: list[Region] = []
            for piece in pieces:
                next_pieces.extend(piece.subtract(existing))
            pieces = next_pieces
        disjoint.extend(pieces)
    return sum(region.area for region in disjoint)


def _conv_spec(layer: dict[str, Any]) -> dict[str, Any] | None:
    input_shape = _shape_chw(layer.get("input_shape"))
    output_shape = _shape_chw(layer.get("output_shape"))
    if input_shape is None or output_shape is None:
        return None
    attrs = layer.get("attributes") or {}
    kernel = attrs.get("kernel_size", [1, 1])
    stride = attrs.get("stride", [1, 1])
    padding = attrs.get("padding", [0, 0])
    if isinstance(kernel, int):
        kernel = [kernel, kernel]
    if isinstance(stride, int):
        stride = [stride, stride]
    if isinstance(padding, int):
        padding = [padding, padding]
    in_c, in_h, in_w = input_shape
    out_c, out_h, out_w = output_shape
    groups = max(int(attrs.get("groups", 1)), 1)
    kernel_h = int(kernel[0])
    kernel_w = int(kernel[1] if len(kernel) > 1 else kernel[0])
    return {
        "path": str(layer.get("path", "")),
        "in_c": in_c,
        "in_h": in_h,
        "in_w": in_w,
        "out_c": out_c,
        "out_h": out_h,
        "out_w": out_w,
        "kernel_h": kernel_h,
        "kernel_w": kernel_w,
        "stride_h": int(stride[0]),
        "stride_w": int(stride[1] if len(stride) > 1 else stride[0]),
        "padding_h": int(padding[0]),
        "padding_w": int(padding[1] if len(padding) > 1 else padding[0]),
        "macs_per_output": (in_c // groups) * kernel_h * kernel_w * out_c,
    }


def _input_region(spec: dict[str, Any], output: Region) -> Region:
    raw = Region(
        y0=output.y0 * spec["stride_h"] - spec["padding_h"],
        x0=output.x0 * spec["stride_w"] - spec["padding_w"],
        y1=(output.y1 - 1) * spec["stride_h"] - spec["padding_h"] + spec["kernel_h"],
        x1=(output.x1 - 1) * spec["stride_w"] - spec["padding_w"] + spec["kernel_w"],
    )
    return raw.clip(h=spec["in_h"], w=spec["in_w"])


def _trace_operation(
    spec: dict[str, Any],
    *,
    tile_h: int,
    tile_w: int,
    bytes_act: int,
    conv_clusters: int,
    sa_rows: int,
    sa_cols: int,
    k_align: int,
    sfmb_read_bytes_per_cycle: int,
    sfmb_write_bytes_per_cycle: int,
    include_events: bool,
) -> dict[str, Any]:
    tiles_h = math.ceil(spec["out_h"] / tile_h)
    tiles_w = math.ceil(spec["out_w"] / tile_w)
    by_grid: dict[tuple[int, int], Region] = {}
    base_macs = 0
    ic_recompute_macs = 0
    peak_ic_live_b = 0
    peak_ii_live_b = 0
    no_reuse_input_b = 0
    ii_new_input_b = 0
    ic_new_input_b = 0
    ii_cycles = 0
    ic_cycles = 0
    events = []

    for grid_x in range(tiles_w):
        for grid_y in range(tiles_h):
            output = Region(
                y0=grid_y * tile_h,
                x0=grid_x * tile_w,
                y1=min((grid_y + 1) * tile_h, spec["out_h"]),
                x1=min((grid_x + 1) * tile_w, spec["out_w"]),
            )
            required_input = _input_region(spec, output)
            prior_y = by_grid.get((grid_x, grid_y - 1))
            prior_x = by_grid.get((grid_x - 1, grid_y))
            overlap_y = required_input.intersection(prior_y) if prior_y else None
            overlap_x = required_input.intersection(prior_x) if prior_x else None
            retained_ic = [region for region in (overlap_y,) if region is not None]
            retained_ii = [region for region in (overlap_y, overlap_x) if region is not None]
            retained_ic_area = _union_area(retained_ic)
            retained_ii_area = _union_area(retained_ii)
            across_only = (
                subtract_regions(overlap_x, retained_ic)
                if overlap_x is not None
                else []
            )
            across_input_area = sum(region.area for region in across_only)
            # Project the across-track input stripe back to output positions.
            # This charges the convolution work needed to regenerate values
            # that II would retain but IC deliberately discards.
            stride_area = max(spec["stride_h"] * spec["stride_w"], 1)
            recomputed_output_area = math.ceil(across_input_area / stride_area)
            tile_base_macs = output.area * spec["macs_per_output"]
            tile_recompute_macs = recomputed_output_area * spec["macs_per_output"]
            input_b = required_input.area * spec["in_c"] * bytes_act
            output_b = output.area * spec["out_c"] * bytes_act
            ic_retained_b = retained_ic_area * spec["in_c"] * bytes_act
            ii_retained_b = retained_ii_area * spec["in_c"] * bytes_act
            peak_ic_live_b = max(peak_ic_live_b, input_b + output_b + ic_retained_b)
            peak_ii_live_b = max(peak_ii_live_b, input_b + output_b + ii_retained_b)
            no_reuse_input_b += input_b
            ii_new_input_b += sum(
                region.area for region in subtract_regions(required_input, retained_ii)
            ) * spec["in_c"] * bytes_act
            ic_new_input_b += sum(
                region.area for region in subtract_regions(required_input, retained_ic)
            ) * spec["in_c"] * bytes_act
            base_macs += tile_base_macs
            ic_recompute_macs += tile_recompute_macs
            tile_ii_cycles = _conv_event_cycles(
                spec,
                output_area=output.area,
                input_bytes=input_b,
                bytes_act=bytes_act,
                conv_clusters=conv_clusters,
                sa_rows=sa_rows,
                sa_cols=sa_cols,
                k_align=k_align,
                sfmb_read_bytes_per_cycle=sfmb_read_bytes_per_cycle,
                sfmb_write_bytes_per_cycle=sfmb_write_bytes_per_cycle,
            )
            tile_ic_cycles = _conv_event_cycles(
                spec,
                output_area=output.area + recomputed_output_area,
                input_bytes=input_b,
                bytes_act=bytes_act,
                conv_clusters=conv_clusters,
                sa_rows=sa_rows,
                sa_cols=sa_cols,
                k_align=k_align,
                sfmb_read_bytes_per_cycle=sfmb_read_bytes_per_cycle,
                sfmb_write_bytes_per_cycle=sfmb_write_bytes_per_cycle,
            )
            ii_cycles += tile_ii_cycles
            ic_cycles += tile_ic_cycles
            by_grid[(grid_x, grid_y)] = required_input

            if include_events:
                events.append(
                    {
                        "grid_x": grid_x,
                        "grid_y": grid_y,
                        "output_region": output.to_dict(),
                        "required_input_region": required_input.to_dict(),
                        "along_track_overlap_B": ic_retained_b,
                        "all_internal_overlap_B": ii_retained_b,
                        "across_track_recompute_macs": tile_recompute_macs,
                        "ic_live_B": input_b + output_b + ic_retained_b,
                        "ii_live_B": input_b + output_b + ii_retained_b,
                        "ii_cycles": tile_ii_cycles,
                        "ic_cycles": tile_ic_cycles,
                    }
                )

    return {
        "op_id": spec["path"],
        "tile_events": tiles_h * tiles_w,
        "base_macs": base_macs,
        "ic_recompute_macs": ic_recompute_macs,
        "ic_effective_macs": base_macs + ic_recompute_macs,
        "ii_effective_macs": base_macs,
        "peak_ic_live_B": peak_ic_live_b,
        "peak_ii_live_B": peak_ii_live_b,
        "no_reuse_input_B": no_reuse_input_b,
        "ii_new_input_B": ii_new_input_b,
        "ic_new_input_B": ic_new_input_b,
        "ii_cycles": ii_cycles,
        "ic_cycles": ic_cycles,
        "events": events if include_events else None,
    }


def trace_yolo_strategy_depths(
    profile: dict[str, Any],
    op_ids: list[str],
    *,
    tile_h: int,
    tile_w: int,
    bytes_act: int,
    conv_clusters: int = 6,
    sa_rows: int = 32,
    sa_cols: int = 32,
    k_align: int = 32,
    sfmb_read_bytes_per_cycle: int = 192,
    sfmb_write_bytes_per_cycle: int = 192,
    include_events: bool = False,
) -> dict[str, Any]:
    """Trace every ``IC^d + II^(L-d)`` assignment for ordered Conv ops."""

    if min(
        tile_h,
        tile_w,
        bytes_act,
        conv_clusters,
        sa_rows,
        sa_cols,
        sfmb_read_bytes_per_cycle,
        sfmb_write_bytes_per_cycle,
    ) <= 0:
        raise ValueError("tile, precision, and hardware dimensions must be positive")
    layers = {
        str(layer.get("path", "")): layer
        for layer in profile.get("layers", [])
        if isinstance(layer, dict)
    }
    operation_traces = []
    for op_id in op_ids:
        layer = layers.get(op_id)
        if layer is None:
            raise ValueError(f"YOLO policy operation not found: {op_id}")
        spec = _conv_spec(layer)
        if spec is None:
            raise ValueError(f"YOLO policy operation has invalid shapes: {op_id}")
        operation_traces.append(
            _trace_operation(
                spec,
                tile_h=tile_h,
                tile_w=tile_w,
                bytes_act=bytes_act,
                conv_clusters=conv_clusters,
                sa_rows=sa_rows,
                sa_cols=sa_cols,
                k_align=k_align,
                sfmb_read_bytes_per_cycle=sfmb_read_bytes_per_cycle,
                sfmb_write_bytes_per_cycle=sfmb_write_bytes_per_cycle,
                include_events=include_events,
            )
        )

    configurations = []
    for d_ic in range(len(operation_traces) + 1):
        effective_macs = 0
        peak_live_b = 0
        execution_cycles = 0
        for index, trace in enumerate(operation_traces):
            if index < d_ic:
                effective_macs += trace["ic_effective_macs"]
                peak_live_b = max(peak_live_b, trace["peak_ic_live_B"])
                execution_cycles += trace["ic_cycles"]
            else:
                effective_macs += trace["ii_effective_macs"]
                peak_live_b = max(peak_live_b, trace["peak_ii_live_B"])
                execution_cycles += trace["ii_cycles"]
        base_macs = sum(trace["base_macs"] for trace in operation_traces)
        boundary_input_extra_b = 0
        if d_ic > 0 and operation_traces:
            boundary_input_extra_b = max(
                operation_traces[0]["ic_new_input_B"]
                - operation_traces[0]["ii_new_input_B"],
                0,
            )
        configurations.append(
            {
                "d_ic": d_ic,
                "base_macs": base_macs,
                "recompute_extra_macs": effective_macs - base_macs,
                "effective_macs": effective_macs,
                "peak_live_B": peak_live_b,
                "compute_cycles": execution_cycles,
                "boundary_input_extra_B": boundary_input_extra_b,
            }
        )

    return {
        "trace_model": TRACE_MODEL,
        "tile_h": tile_h,
        "tile_w": tile_w,
        "bytes_act": bytes_act,
        "conv_engine": {
            "clusters": conv_clusters,
            "sa_rows": sa_rows,
            "sa_cols": sa_cols,
            "k_align": k_align,
        },
        "sfmb_bytes_per_cycle": {
            "read": sfmb_read_bytes_per_cycle,
            "write": sfmb_write_bytes_per_cycle,
        },
        "operation_count": len(operation_traces),
        "tile_event_count": sum(trace["tile_events"] for trace in operation_traces),
        "operations": operation_traces,
        "configurations": configurations,
    }
