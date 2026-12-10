import math
from collections.abc import Callable
from typing import Any


ShapeItemsFn = Callable[[Any], list[tuple[int, int, int]]]


# ======= Basic parsing / formatting helpers ======= #


def parse_int(value) -> int:
    return int(str(value))


def parse_int_or_none(value) -> int | None:
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def parse_float_or_none(value) -> float | None:
    try:
        return float(str(value))
    except (TypeError, ValueError):
        return None


def format_bool(value: bool) -> str:
    return "yes" if value else "no"


# ======= SRAM requirement / per-tile recommendation ======= #


def required_sram_kb(peak_bytes, max_buffer_frac: float) -> int | None:
    peak_b = parse_int_or_none(peak_bytes)
    if peak_b is None or max_buffer_frac <= 0:
        return None
    return math.ceil(peak_b / max_buffer_frac / 1024)


def _format_optional_int(value: int | None) -> str:
    return "-" if value is None else str(value)


def tile_recommendation(
    status: str,
    peak_low_frac,
    peak_high_frac,
    overlap_compensation_ratio,
    max_buffer_frac: float,
) -> tuple[str, str]:
    low_frac = parse_float_or_none(peak_low_frac)
    high_frac = parse_float_or_none(peak_high_frac)
    overlap_ratio = parse_float_or_none(overlap_compensation_ratio)
    normalized_status = status.replace("_", "-").replace(" ", "-").lower()

    if normalized_status == "hard-boundary":
        return "not-recommended", "hard boundary in candidate"
    if low_frac is not None and low_frac > max_buffer_frac:
        return "not-recommended", "optimistic peak exceeds SRAM threshold"
    if high_frac is not None and high_frac > max_buffer_frac:
        if overlap_ratio is not None and overlap_ratio > 1.50:
            return "buffer-sensitive-overlap-heavy", "conservative peak exceeds threshold and overlap is high"
        return "buffer-sensitive", "conservative peak exceeds SRAM threshold"
    if normalized_status == "soft-boundary":
        return "not-recommended", "soft boundary status"
    if normalized_status == "conditional":
        return "conditional", "contains conditional module-level risk"

    if low_frac is None and high_frac is None:
        if overlap_ratio is None:
            return "analysis-only", "requires buffer_kb and overlap estimate for tile recommendation"
        if overlap_ratio <= 0.50:
            return "overlap-preferred-needs-sram", "low overlap; compare required SRAM against target budget"
        if overlap_ratio <= 1.50:
            return "overlap-acceptable-needs-sram", "moderate overlap; compare required SRAM against target budget"
        return "overlap-heavy-needs-sram", "high overlap; compare required SRAM against target budget"

    if overlap_ratio is None:
        return "usable-no-overlap-data", "buffer fits but overlap estimate is unavailable"
    if overlap_ratio <= 0.50:
        return "preferred", "buffer fits with low overlap compensation"
    if overlap_ratio <= 1.50:
        return "acceptable", "buffer fits with moderate overlap compensation"
    if overlap_ratio <= 3.00:
        return "overlap-heavy", "buffer fits but overlap compensation is high"
    return "overlap-prohibitive", "buffer fits but overlap compensation is very high"


def buffer_tile_annotation(
    peak_low_b,
    peak_high_b,
    peak_low_frac,
    peak_high_frac,
    overlap_compensation_ratio,
    max_buffer_frac: float,
    status: str,
) -> dict:
    required_low = required_sram_kb(peak_low_b, max_buffer_frac)
    required_high = required_sram_kb(peak_high_b, max_buffer_frac)
    recommendation, reason = tile_recommendation(
        status=status,
        peak_low_frac=peak_low_frac,
        peak_high_frac=peak_high_frac,
        overlap_compensation_ratio=overlap_compensation_ratio,
        max_buffer_frac=max_buffer_frac,
    )
    return {
        "required_sram_low_kb": _format_optional_int(required_low),
        "required_sram_high_kb": _format_optional_int(required_high),
        "tile_recommendation": recommendation,
        "tile_recommendation_reason": reason,
    }


# ======= DRAM traffic / saving estimates ======= #


def dram_saving_annotation(
    baseline_layerwise_read_write_b,
    fused_input_read_b,
    fused_output_write_b,
) -> dict:
    baseline_b = parse_int_or_none(baseline_layerwise_read_write_b)
    input_read_b = parse_int_or_none(fused_input_read_b)
    output_write_b = parse_int_or_none(fused_output_write_b)

    if baseline_b is None or input_read_b is None or output_write_b is None or baseline_b <= 0:
        return {
            "dram_model": "baseline_layerwise_vs_tiled_fused_no_cache",
            "baseline_layerwise_read_write_B": "-" if baseline_b is None else str(baseline_b),
            "fused_input_read_B_no_cache": "-" if input_read_b is None else str(input_read_b),
            "fused_output_write_B": "-" if output_write_b is None else str(output_write_b),
            "fused_segment_read_write_B": "-",
            "estimated_dram_saving_B": "-",
            "estimated_dram_saving_ratio": "-",
        }

    fused_b = input_read_b + output_write_b
    saving_b = baseline_b - fused_b
    saving_ratio = saving_b / baseline_b
    return {
        "dram_model": "baseline_layerwise_vs_tiled_fused_no_cache",
        "baseline_layerwise_read_write_B": str(baseline_b),
        "fused_input_read_B_no_cache": str(input_read_b),
        "fused_output_write_B": str(output_write_b),
        "fused_segment_read_write_B": str(fused_b),
        "estimated_dram_saving_B": str(saving_b),
        "estimated_dram_saving_ratio": f"{saving_ratio:.6f}",
    }


# ======= Tile selection ranking ======= #


TILE_RECOMMENDATION_RANK = {
    "preferred": 0,
    "acceptable": 1,
    "overlap-preferred-needs-sram": 2,
    "overlap-acceptable-needs-sram": 3,
    "buffer-sensitive": 4,
    "conditional": 5,
    "usable-no-overlap-data": 6,
    "overlap-heavy": 7,
    "buffer-sensitive-overlap-heavy": 8,
    "overlap-heavy-needs-sram": 9,
    "overlap-prohibitive": 10,
    "analysis-only": 11,
    "not-recommended": 99,
}


def _numeric_sort_value(value, default: float = math.inf) -> float:
    parsed = parse_float_or_none(value)
    return default if parsed is None else parsed


def _tile_area(row: dict) -> int:
    tile_w = parse_int_or_none(row.get("tile_w"))
    tile_h = parse_int_or_none(row.get("tile_h"))
    if tile_w is None or tile_h is None:
        tile = str(row.get("tile", ""))
        if "x" in tile:
            left, right = tile.lower().split("x", 1)
            tile_w = parse_int_or_none(left)
            tile_h = parse_int_or_none(right)
    if tile_w is None or tile_h is None:
        return 0
    return tile_w * tile_h


def _small_tile_penalty(row: dict, min_main_tile_area: int = 16 * 16) -> int:
    area = _tile_area(row)
    if area <= 0:
        return 2
    return 1 if area < min_main_tile_area else 0


def tile_selection_rank(row: dict) -> tuple:
    recommendation = str(row.get("tile_recommendation", ""))
    rank = TILE_RECOMMENDATION_RANK.get(recommendation, 50)
    required_high = _numeric_sort_value(row.get("required_sram_high_kb"))
    required_low = _numeric_sort_value(row.get("required_sram_low_kb"))
    overlap = _numeric_sort_value(row.get("overlap_compensation_ratio"))
    buffer_kb = _numeric_sort_value(row.get("buffer_kb"))
    area = _tile_area(row)
    return (
        rank,
        required_high,
        required_low,
        overlap,
        _small_tile_penalty(row),
        buffer_kb,
        -area,
    )


def selection_class(tile_recommendation: str) -> str:
    if tile_recommendation in {"preferred", "acceptable"}:
        return "recommended"
    if tile_recommendation in {
        "overlap-preferred-needs-sram",
        "overlap-acceptable-needs-sram",
        "buffer-sensitive",
        "conditional",
        "usable-no-overlap-data",
    }:
        return "fallback"
    if tile_recommendation in {
        "overlap-heavy",
        "buffer-sensitive-overlap-heavy",
        "overlap-heavy-needs-sram",
        "overlap-prohibitive",
    }:
        return "overlap-limited"
    if tile_recommendation == "not-recommended":
        return "not-recommended"
    return "analysis-only"


def select_best_tile_row(rows: list[dict]) -> dict | None:
    if not rows:
        return None
    return sorted(rows, key=tile_selection_rank)[0]


# ======= Shape / channel helpers ======= #


def sum_channels(shape, shape_items: ShapeItemsFn) -> int:
    return sum(c for c, _, _ in shape_items(shape))


def main_spatial(shape, shape_items: ShapeItemsFn) -> tuple[int, int] | None:
    shapes = shape_items(shape)
    if not shapes:
        return None
    _, h, w = shapes[0]
    return w, h


def main_input_spatial(item: dict, shape_items: ShapeItemsFn) -> tuple[int, int] | None:
    return main_spatial(item.get("input_shape"), shape_items)


def main_output_spatial(item: dict, shape_items: ShapeItemsFn) -> tuple[int, int] | None:
    return main_spatial(item.get("output_shape"), shape_items)


def effective_stride(item: dict, shape_items: ShapeItemsFn) -> int:
    input_spatial = main_input_spatial(item, shape_items)
    output_spatial = main_output_spatial(item, shape_items)
    if input_spatial is None or output_spatial is None:
        return 1

    in_w, in_h = input_spatial
    out_w, out_h = output_spatial
    if (in_w, in_h) == (out_w, out_h) or out_w <= 0 or out_h <= 0:
        return 1

    stride_w = max(round(in_w / out_w), 1)
    stride_h = max(round(in_h / out_h), 1)
    return stride_w if stride_w == stride_h else max(stride_w, stride_h)


def is_downsample(item: dict, shape_items: ShapeItemsFn) -> bool:
    input_spatial = main_input_spatial(item, shape_items)
    output_spatial = main_output_spatial(item, shape_items)
    if input_spatial is None or output_spatial is None:
        return False

    in_w, in_h = input_spatial
    out_w, out_h = output_spatial
    return out_w < in_w or out_h < in_h


# ======= Sequential backward halo / tile propagation ======= #


def backward_required_tile(
    module_ids: list[int],
    module_items: dict[int, dict],
    module_halos: list[int],
    tile_h: int,
    tile_w: int,
    shape_items: ShapeItemsFn,
) -> tuple[int, int, list[int]]:
    req_h = tile_h
    req_w = tile_w
    module_strides = [effective_stride(module_items[module_id], shape_items) for module_id in module_ids]

    for stride, halo in reversed(list(zip(module_strides, module_halos))):
        req_h = (req_h - 1) * stride + 1 + 2 * halo
        req_w = (req_w - 1) * stride + 1 + 2 * halo

    return req_h, req_w, module_strides


def backward_required_region(
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    module_strides: list[int],
    module_halos: list[int],
) -> tuple[int, int, int, int]:
    for stride, halo in reversed(list(zip(module_strides, module_halos))):
        x0 = x0 * stride - halo
        x1 = (x1 - 1) * stride + 1 + halo
        y0 = y0 * stride - halo
        y1 = (y1 - 1) * stride + 1 + halo
    return x0, x1, y0, y1


# ======= Overlap / input-read estimation ======= #


def empty_overlap_estimate(
    input_spatial: tuple[int, int] | None,
    output_spatial: tuple[int, int] | None,
    reason: str,
) -> dict:
    in_w, in_h = input_spatial if input_spatial else ("-", "-")
    out_w, out_h = output_spatial if output_spatial else ("-", "-")
    return {
        "overlap_model": reason,
        "out_fm_w": out_w,
        "out_fm_h": out_h,
        "in_fm_w": in_w,
        "in_fm_h": in_h,
        "num_tiles_w": "-",
        "num_tiles_h": "-",
        "num_tiles_total": "-",
        "total_input_read_B_no_cache": "-",
        "unique_input_B": "-",
        "overlap_extra_B": "-",
        "overlap_compensation_ratio": "-",
        "avg_input_read_per_tile_B": "-",
        "max_input_read_per_tile_B": "-",
        "edge_clipping_enabled": "-",
        "scan_order": "-",
        "along_track_axis": "-",
        "across_track_axis": "-",
    }


def clipped_backward_input_overlap(
    input_spatial: tuple[int, int] | None,
    output_spatial: tuple[int, int] | None,
    c_in: int,
    module_strides: list[int],
    module_halos: list[int],
    tile_h: int,
    tile_w: int,
    bytes_act: int,
) -> dict:
    if input_spatial is None or output_spatial is None:
        return empty_overlap_estimate(input_spatial, output_spatial, "requires_main_spatial")

    in_w, in_h = input_spatial
    out_w, out_h = output_spatial
    if in_w <= 0 or in_h <= 0 or out_w <= 0 or out_h <= 0 or c_in <= 0:
        return empty_overlap_estimate(input_spatial, output_spatial, "invalid_shape")

    num_tiles_w = math.ceil(out_w / tile_w)
    num_tiles_h = math.ceil(out_h / tile_h)
    num_tiles_total = num_tiles_w * num_tiles_h
    total_input_read_b = 0
    max_input_read_b = 0

    # FALCON-style vertical-track scan:
    # scan top-to-bottom along y first, then move left-to-right along x.
    # For aggregate no-cache traffic this does not change total bytes, but it
    # fixes the along/across-track definition for later II/IE/IC/CC analysis.
    for tile_x in range(num_tiles_w):
        out_x0 = tile_x * tile_w
        out_x1 = min((tile_x + 1) * tile_w, out_w)
        for tile_y in range(num_tiles_h):
            out_y0 = tile_y * tile_h
            out_y1 = min((tile_y + 1) * tile_h, out_h)
            input_x0, input_x1, input_y0, input_y1 = backward_required_region(
                out_x0,
                out_x1,
                out_y0,
                out_y1,
                module_strides,
                module_halos,
            )

            clipped_x0 = max(0, input_x0)
            clipped_x1 = min(in_w, input_x1)
            clipped_y0 = max(0, input_y0)
            clipped_y1 = min(in_h, input_y1)
            clipped_w = max(clipped_x1 - clipped_x0, 0)
            clipped_h = max(clipped_y1 - clipped_y0, 0)

            tile_input_read_b = clipped_w * clipped_h * c_in * bytes_act
            total_input_read_b += tile_input_read_b
            max_input_read_b = max(max_input_read_b, tile_input_read_b)

    unique_input_b = in_w * in_h * c_in * bytes_act
    overlap_extra_b = total_input_read_b - unique_input_b
    overlap_ratio = (total_input_read_b / unique_input_b - 1.0) if unique_input_b else 0.0
    avg_input_read_b = total_input_read_b / num_tiles_total if num_tiles_total else 0.0

    return {
        "overlap_model": "clipped_backward_input_no_cache",
        "out_fm_w": out_w,
        "out_fm_h": out_h,
        "in_fm_w": in_w,
        "in_fm_h": in_h,
        "num_tiles_w": num_tiles_w,
        "num_tiles_h": num_tiles_h,
        "num_tiles_total": num_tiles_total,
        "total_input_read_B_no_cache": total_input_read_b,
        "unique_input_B": unique_input_b,
        "overlap_extra_B": overlap_extra_b,
        "overlap_compensation_ratio": f"{overlap_ratio:.6f}",
        "avg_input_read_per_tile_B": f"{avg_input_read_b:.2f}",
        "max_input_read_per_tile_B": max_input_read_b,
        "edge_clipping_enabled": "yes",
        "scan_order": "falcon_vertical_track_y_then_x",
        "along_track_axis": "y",
        "across_track_axis": "x",
    }


def module_overlap_overhead_estimate(
    item: dict,
    effective_halo,
    tile_h: int,
    tile_w: int,
    bytes_act: int,
    shape_items: ShapeItemsFn,
    unsupported_types: set[str] | None = None,
) -> dict:
    module_type = item.get("module_type") or "Unknown"
    unsupported_types = unsupported_types or set()
    if module_type in unsupported_types:
        input_spatial = main_input_spatial(item, shape_items)
        output_spatial = main_output_spatial(item, shape_items)
        return empty_overlap_estimate(input_spatial, output_spatial, f"unsupported_for_{module_type}")

    halo = parse_int_or_none(effective_halo)
    input_spatial = main_input_spatial(item, shape_items)
    output_spatial = main_output_spatial(item, shape_items)
    if halo is None:
        return empty_overlap_estimate(input_spatial, output_spatial, "requires_numeric_halo_and_main_spatial")

    stride = effective_stride(item, shape_items)
    c_in = sum_channels(item.get("input_shape"), shape_items)
    return clipped_backward_input_overlap(
        input_spatial,
        output_spatial,
        c_in=c_in,
        module_strides=[stride],
        module_halos=[halo],
        tile_h=tile_h,
        tile_w=tile_w,
        bytes_act=bytes_act,
    )
