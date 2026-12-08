import argparse
import math
import sys
from collections import Counter
from pathlib import Path


DEMAND_MODEL_DIR = Path(__file__).resolve().parents[2]
MODEL_LEVEL_DIR = DEMAND_MODEL_DIR / "model_level"
for import_dir in (DEMAND_MODEL_DIR, MODEL_LEVEL_DIR):
    if str(import_dir) not in sys.path:
        sys.path.insert(0, str(import_dir))

from common.feasibility_utils import (
    buffer_tile_annotation,
    clipped_backward_input_overlap,
    format_bool,
    is_downsample,
    main_input_spatial,
    main_output_spatial,
    parse_float_or_none,
    parse_int,
    sum_channels,
)
from common.module_graph_utils import module_label, module_list
from common.table_utils import print_aligned_table, write_csv_rows
from common.yolo_profile_utils import (
    EXPERIMENT_DIR,
    infer_sources,
    json_files,
    load_json,
    shape_items,
    top_level_modules,
)
from feasibility.yolo_module_feasibility_checks import build_feasibility_checks


DEFAULT_PROFILE_JSON = (
    EXPERIMENT_DIR / "Model_Layer_Profile" / "forward_ok" / "yolov8n_1920_1080_ceil_fused.json"
)
HALO_METHOD = "concat_consumer_backward_halo"


CSV_FIELDS = [
    "file",
    "branch_id",
    "concat_module",
    "consumer_module",
    "pattern",
    "sources",
    "source_types",
    "main_source",
    "main_type",
    "lateral_source",
    "lateral_type",
    "lateral_distance",
    "long_lived_lateral",
    "tile_h",
    "tile_w",
    "buffer_kb",
    "bytes_act",
    "max_buffer_frac",
    "concat_spatial",
    "consumer_output_spatial",
    "source_spatial_aligned",
    "contains_upsample",
    "contains_downsample_source",
    "upsample_modules",
    "upsample_input_sources",
    "upsample_scale",
    "upsample_input_tile_wh",
    "upsample_input_tile_B",
    "upsample_output_tile_B",
    "upsample_mapping",
    "consumer_halo",
    "halo_method",
    "concat_input_tile_wh",
    "main_input_tile_B",
    "lateral_input_tile_B",
    "concat_input_tile_B",
    "concat_materialized_tile_B",
    "consumer_tmp_B",
    "consumer_output_tile_B",
    "peak_low_B",
    "peak_high_B",
    "required_sram_low_kb",
    "required_sram_high_kb",
    "peak_low_frac",
    "peak_high_frac",
    "overlap_model",
    "scan_order",
    "along_track_axis",
    "across_track_axis",
    "num_tiles_total",
    "total_input_read_B_no_cache",
    "unique_input_B",
    "overlap_extra_B",
    "overlap_compensation_ratio",
    "tile_recommendation",
    "tile_recommendation_reason",
    "boundary_class",
    "resource_status",
    "reason",
]


def _spatial_text(spatial: tuple[int, int] | None) -> str:
    if spatial is None:
        return "-"
    w, h = spatial
    return f"{w}x{h}"


def _tile_bytes(tile_h: int, tile_w: int, channels: int, bytes_act: int) -> int:
    return tile_h * tile_w * max(channels, 1) * bytes_act


def _channels_out(item: dict) -> int:
    return sum_channels(item.get("output_shape"), shape_items)


def _module_text(module_ids: list[int]) -> str:
    return module_list(module_ids) if module_ids else "-"


def _scale_text(scale_w: float | None, scale_h: float | None) -> str:
    if scale_w is None or scale_h is None:
        return "-"

    def fmt(value: float) -> str:
        rounded = round(value)
        if abs(value - rounded) < 1e-9:
            return str(rounded)
        return f"{value:.3f}"

    return f"{fmt(scale_w)}x{fmt(scale_h)}"


def _nearest_upsample_worstcase_input_len(output_len: int, scale: float) -> int:
    if scale <= 0:
        return output_len

    rounded = round(scale)
    if rounded >= 1 and abs(scale - rounded) < 1e-9:
        return math.ceil((output_len + rounded - 1) / rounded)
    return math.ceil((output_len + scale - 1) / scale)


def _upsample_tile_annotation(
    source_ids: list[int],
    sources: dict[int, list[int]],
    module_items: dict[int, dict],
    concat_input_h: int,
    concat_input_w: int,
    bytes_act: int,
) -> dict:
    upsample_ids = [
        source_id
        for source_id in source_ids
        if module_items[source_id].get("module_type") == "Upsample"
    ]
    if not upsample_ids:
        return {
            "upsample_modules": "-",
            "upsample_input_sources": "-",
            "upsample_scale": "-",
            "upsample_input_tile_wh": "-",
            "upsample_input_tile_B": 0,
            "upsample_output_tile_B": 0,
            "upsample_mapping": "no_upsample",
        }

    input_sources = []
    scale_parts = []
    tile_parts = []
    input_tile_b_total = 0
    output_tile_b_total = 0
    mapping_parts = []

    for upsample_id in upsample_ids:
        upsample_item = module_items[upsample_id]
        input_sources.extend(sources.get(upsample_id, []))
        input_spatial = main_input_spatial(upsample_item, shape_items)
        output_spatial = main_output_spatial(upsample_item, shape_items)
        input_c = sum_channels(upsample_item.get("input_shape"), shape_items)
        output_c = _channels_out(upsample_item)

        if input_spatial is None or output_spatial is None:
            scale_w = None
            scale_h = None
            input_tile_w = concat_input_w
            input_tile_h = concat_input_h
            mapping_parts.append("requires_upsample_spatial")
        else:
            in_w, in_h = input_spatial
            out_w, out_h = output_spatial
            if in_w <= 0 or in_h <= 0:
                scale_w = None
                scale_h = None
                input_tile_w = concat_input_w
                input_tile_h = concat_input_h
                mapping_parts.append("invalid_upsample_spatial")
            else:
                scale_w = out_w / in_w
                scale_h = out_h / in_h
                input_tile_w = _nearest_upsample_worstcase_input_len(concat_input_w, scale_w)
                input_tile_h = _nearest_upsample_worstcase_input_len(concat_input_h, scale_h)
                mapping_parts.append("nearest_scale_mapping_worstcase_halo0")

        scale_parts.append(_scale_text(scale_w, scale_h))
        tile_parts.append(f"{input_tile_w}x{input_tile_h}")
        input_tile_b_total += _tile_bytes(input_tile_h, input_tile_w, input_c, bytes_act)
        output_tile_b_total += _tile_bytes(concat_input_h, concat_input_w, output_c, bytes_act)

    return {
        "upsample_modules": _module_text(upsample_ids),
        "upsample_input_sources": _module_text(sorted(set(input_sources))),
        "upsample_scale": ",".join(scale_parts) or "-",
        "upsample_input_tile_wh": ",".join(tile_parts) or "-",
        "upsample_input_tile_B": input_tile_b_total,
        "upsample_output_tile_B": output_tile_b_total,
        "upsample_mapping": ";".join(sorted(set(mapping_parts))) or "-",
    }


def _source_roles(concat_id: int, source_ids: list[int], module_items: dict[int, dict]) -> tuple[int | None, int | None]:
    immediate = [source_id for source_id in source_ids if source_id == concat_id - 1]
    if immediate:
        main_source = immediate[0]
    elif source_ids:
        main_source = max(source_ids)
    else:
        main_source = None

    lateral_candidates = [source_id for source_id in source_ids if source_id != main_source]
    lateral_source = min(lateral_candidates) if lateral_candidates else None

    # In YOLO neck, the immediate source is the currently computed branch and
    # the non-immediate source is the longer-lived lateral feature.
    if main_source is not None and module_items[main_source].get("module_type") not in {"Upsample", "Conv"}:
        upsample_sources = [source_id for source_id in source_ids if module_items[source_id].get("module_type") == "Upsample"]
        conv_sources = [source_id for source_id in source_ids if module_items[source_id].get("module_type") == "Conv"]
        if upsample_sources:
            main_source = upsample_sources[0]
        elif conv_sources:
            main_source = conv_sources[0]
        lateral_candidates = [source_id for source_id in source_ids if source_id != main_source]
        lateral_source = min(lateral_candidates) if lateral_candidates else None

    return main_source, lateral_source


def _resource_status(
    peak_low_frac: float | None,
    peak_high_frac: float | None,
    max_buffer_frac: float,
    source_spatial_aligned: bool,
    has_c2f_consumer: bool,
) -> tuple[str, str]:
    if not source_spatial_aligned:
        return "structural-boundary", "concat sources are not spatially aligned"
    if not has_c2f_consumer:
        return "structural-boundary", "concat does not have a single C2f consumer"
    if peak_low_frac is not None and peak_low_frac > max_buffer_frac:
        return "soft-boundary", "peak_low_frac exceeds max_buffer_frac"
    if peak_high_frac is not None and peak_high_frac > max_buffer_frac:
        return "buffer-sensitive", "peak_high_frac exceeds max_buffer_frac"
    return "conditional", "multi-source concat requires branch tile synchronization"


def _build_branch_row(
    json_name: str,
    branch_index: int,
    concat_id: int,
    module_items: dict[int, dict],
    sources: dict[int, list[int]],
    consumers: dict[int, list[int]],
    module_rows_by_id: dict[int, dict],
    tile_h: int,
    tile_w: int,
    bytes_act: int,
    buffer_kb: int | None,
    max_buffer_frac: float,
) -> dict:
    concat_item = module_items[concat_id]
    source_ids = sources.get(concat_id, [])
    consumer_ids = consumers.get(concat_id, [])
    consumer_id = consumer_ids[0] if len(consumer_ids) == 1 else None
    main_source, lateral_source = _source_roles(concat_id, source_ids, module_items)

    source_types = [module_items[source_id].get("module_type") or "Unknown" for source_id in source_ids]
    consumer_type = module_items[consumer_id].get("module_type") if consumer_id is not None else "-"
    has_c2f_consumer = consumer_id is not None and consumer_type == "C2f"

    concat_spatial = main_output_spatial(concat_item, shape_items)
    consumer_output_spatial = (
        main_output_spatial(module_items[consumer_id], shape_items)
        if consumer_id is not None
        else concat_spatial
    )
    source_spatial_aligned = bool(source_ids) and all(
        main_output_spatial(module_items[source_id], shape_items) == concat_spatial
        for source_id in source_ids
    )

    consumer_row = module_rows_by_id.get(consumer_id, {}) if consumer_id is not None else {}
    consumer_halo = parse_int(consumer_row.get("effective_halo", 0)) if consumer_row else 0
    concat_input_h = tile_h + 2 * consumer_halo
    concat_input_w = tile_w + 2 * consumer_halo

    source_tile_bytes = {
        source_id: _tile_bytes(
            concat_input_h,
            concat_input_w,
            _channels_out(module_items[source_id]),
            bytes_act,
        )
        for source_id in source_ids
    }
    main_input_tile_b = source_tile_bytes.get(main_source, 0)
    lateral_input_tile_b = source_tile_bytes.get(lateral_source, 0)
    concat_input_tile_b = sum(source_tile_bytes.values())
    concat_c = _channels_out(concat_item)
    concat_materialized_tile_b = _tile_bytes(concat_input_h, concat_input_w, concat_c, bytes_act)
    consumer_tmp_b = parse_int(consumer_row.get("tile_tmp_B", 0)) if consumer_row else 0
    consumer_output_c = _channels_out(module_items[consumer_id]) if consumer_id is not None else concat_c
    consumer_output_tile_b = _tile_bytes(tile_h, tile_w, consumer_output_c, bytes_act)

    upsample_row = _upsample_tile_annotation(
        source_ids=source_ids,
        sources=sources,
        module_items=module_items,
        concat_input_h=concat_input_h,
        concat_input_w=concat_input_w,
        bytes_act=bytes_act,
    )
    upsample_input_tile_b = upsample_row["upsample_input_tile_B"]

    peak_low_b = concat_input_tile_b + max(upsample_input_tile_b, consumer_tmp_b, consumer_output_tile_b)
    peak_high_b = (
        concat_input_tile_b
        + upsample_input_tile_b
        + concat_materialized_tile_b
        + consumer_tmp_b
        + consumer_output_tile_b
    )

    if buffer_kb is None:
        peak_low_frac_text = "-"
        peak_high_frac_text = "-"
        peak_low_frac = None
        peak_high_frac = None
    else:
        buffer_bytes = buffer_kb * 1024
        peak_low_frac = peak_low_b / buffer_bytes
        peak_high_frac = peak_high_b / buffer_bytes
        peak_low_frac_text = f"{peak_low_frac:.3f}"
        peak_high_frac_text = f"{peak_high_frac:.3f}"

    overlap_row = clipped_backward_input_overlap(
        input_spatial=concat_spatial,
        output_spatial=consumer_output_spatial,
        c_in=max(concat_c, 1),
        module_strides=[1],
        module_halos=[consumer_halo],
        tile_h=tile_h,
        tile_w=tile_w,
        bytes_act=bytes_act,
    )

    resource_status, resource_reason = _resource_status(
        peak_low_frac=peak_low_frac,
        peak_high_frac=peak_high_frac,
        max_buffer_frac=max_buffer_frac,
        source_spatial_aligned=source_spatial_aligned,
        has_c2f_consumer=has_c2f_consumer,
    )
    buffer_row = buffer_tile_annotation(
        peak_low_b=peak_low_b,
        peak_high_b=peak_high_b,
        peak_low_frac=peak_low_frac_text,
        peak_high_frac=peak_high_frac_text,
        overlap_compensation_ratio=overlap_row["overlap_compensation_ratio"],
        max_buffer_frac=max_buffer_frac,
        status=resource_status,
    )

    contains_upsample = any(module_items[source_id].get("module_type") == "Upsample" for source_id in source_ids)
    contains_downsample_source = any(is_downsample(module_items[source_id], shape_items) for source_id in source_ids)
    lateral_distance = concat_id - lateral_source if lateral_source is not None else 0
    long_lived_lateral = lateral_distance > 1

    reasons = [resource_reason]
    if contains_upsample:
        reasons.append("contains upsample branch with worst-case tile scale mapping")
    if long_lived_lateral:
        reasons.append(f"lateral lifetime spans {lateral_distance} modules")
    if contains_downsample_source:
        reasons.append("source branch contains spatial downsample")

    main_type = module_items[main_source].get("module_type") if main_source is not None else "-"
    lateral_type = module_items[lateral_source].get("module_type") if lateral_source is not None else "-"
    if contains_upsample:
        pattern = "Upsample+lateral->Concat->C2f"
    elif contains_downsample_source:
        pattern = "Downsample+lateral->Concat->C2f"
    else:
        pattern = "Branch+lateral->Concat->C2f"

    return {
        "file": json_name,
        "branch_id": f"N{branch_index}",
        "concat_module": module_label(concat_id),
        "consumer_module": module_label(consumer_id) if consumer_id is not None else "-",
        "pattern": pattern,
        "sources": module_list(source_ids),
        "source_types": ",".join(source_types) or "-",
        "main_source": module_label(main_source) if main_source is not None else "-",
        "main_type": main_type,
        "lateral_source": module_label(lateral_source) if lateral_source is not None else "-",
        "lateral_type": lateral_type,
        "lateral_distance": lateral_distance,
        "long_lived_lateral": format_bool(long_lived_lateral),
        "tile_h": tile_h,
        "tile_w": tile_w,
        "buffer_kb": buffer_kb if buffer_kb is not None else "-",
        "bytes_act": bytes_act,
        "max_buffer_frac": max_buffer_frac,
        "concat_spatial": _spatial_text(concat_spatial),
        "consumer_output_spatial": _spatial_text(consumer_output_spatial),
        "source_spatial_aligned": format_bool(source_spatial_aligned),
        "contains_upsample": format_bool(contains_upsample),
        "contains_downsample_source": format_bool(contains_downsample_source),
        **upsample_row,
        "consumer_halo": consumer_halo,
        "halo_method": HALO_METHOD,
        "concat_input_tile_wh": f"{concat_input_w}x{concat_input_h}",
        "main_input_tile_B": main_input_tile_b,
        "lateral_input_tile_B": lateral_input_tile_b,
        "concat_input_tile_B": concat_input_tile_b,
        "concat_materialized_tile_B": concat_materialized_tile_b,
        "consumer_tmp_B": consumer_tmp_b,
        "consumer_output_tile_B": consumer_output_tile_b,
        "peak_low_B": peak_low_b,
        "peak_high_B": peak_high_b,
        "peak_low_frac": peak_low_frac_text,
        "peak_high_frac": peak_high_frac_text,
        **buffer_row,
        **overlap_row,
        "boundary_class": "strong-candidate-boundary",
        "resource_status": resource_status,
        "reason": "; ".join(reasons),
    }


def build_neck_branch_checks(
    json_path: str | Path,
    tile_h: int,
    tile_w: int,
    bytes_act: int,
    buffer_kb: int | None,
    max_buffer_frac: float,
) -> list[dict]:
    json_path = Path(json_path)
    dump = load_json(json_path)
    modules = top_level_modules(dump)
    module_items = {int(item["index"]): item for item in modules}
    sources, consumers = infer_sources(modules)
    module_rows = build_feasibility_checks(
        json_path,
        tile_h=tile_h,
        tile_w=tile_w,
        bytes_act=bytes_act,
        buffer_kb=buffer_kb,
        max_buffer_frac=max_buffer_frac,
    )
    module_rows_by_id = {int(row["module_id"][1:]): row for row in module_rows}

    rows = []
    branch_index = 1
    for module_id, item in sorted(module_items.items()):
        if item.get("module_type") != "Concat":
            continue
        rows.append(
            _build_branch_row(
                json_name=json_path.name,
                branch_index=branch_index,
                concat_id=module_id,
                module_items=module_items,
                sources=sources,
                consumers=consumers,
                module_rows_by_id=module_rows_by_id,
                tile_h=tile_h,
                tile_w=tile_w,
                bytes_act=bytes_act,
                buffer_kb=buffer_kb,
                max_buffer_frac=max_buffer_frac,
            )
        )
        branch_index += 1

    return rows


def write_csv(path: str | Path, rows: list[dict]):
    write_csv_rows(path, rows, CSV_FIELDS)


def print_summary(rows: list[dict]):
    status_counts = Counter(row["resource_status"] for row in rows)
    pattern_counts = Counter(row["pattern"] for row in rows)
    print(f"Rows: {len(rows)}")
    if status_counts:
        print("Resource statuses: " + ", ".join(f"{key}={value}" for key, value in sorted(status_counts.items())))
    if pattern_counts:
        print("Patterns: " + ", ".join(f"{key}={value}" for key, value in sorted(pattern_counts.items())))


def print_table(rows: list[dict], include_file: bool):
    fields = [
        "branch_id",
        "concat_module",
        "consumer_module",
        "pattern",
        "sources",
        "source_types",
        "lateral_source",
        "lateral_distance",
        "upsample_scale",
        "upsample_input_tile_wh",
        "upsample_input_tile_B",
        "concat_input_tile_wh",
        "peak_low_frac",
        "peak_high_frac",
        "required_sram_high_kb",
        "overlap_compensation_ratio",
        "tile_recommendation",
        "resource_status",
        "reason",
    ]
    if include_file:
        fields = ["file", *fields]

    headers = {
        "file": "file",
        "branch_id": "Branch",
        "concat_module": "Concat",
        "consumer_module": "Consumer",
        "pattern": "Pattern",
        "sources": "Sources",
        "source_types": "Source types",
        "lateral_source": "Lateral",
        "lateral_distance": "Lat dist",
        "upsample_scale": "Up scale",
        "upsample_input_tile_wh": "Up in WH",
        "upsample_input_tile_B": "Up in B",
        "concat_input_tile_wh": "Concat in WH",
        "peak_low_frac": "Peak low",
        "peak_high_frac": "Peak high",
        "required_sram_high_kb": "Req high KB",
        "overlap_compensation_ratio": "Overlap",
        "tile_recommendation": "Tile rec",
        "resource_status": "Status",
        "reason": "Reason",
    }
    print_aligned_table(
        rows,
        fields,
        headers,
        right_align={
            "lateral_distance",
            "upsample_input_tile_B",
            "peak_low_frac",
            "peak_high_frac",
            "required_sram_high_kb",
            "overlap_compensation_ratio",
        },
    )


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate YOLO neck branch concat feasibility under patch/tiling execution."
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=str(DEFAULT_PROFILE_JSON),
        help="JSON file or directory of JSON dumps. Default: 1920x1080 YOLOv8n JSON",
    )
    parser.add_argument("--tile-h", type=int, default=32, help="Output tile height after Concat/C2f.")
    parser.add_argument("--tile-w", type=int, default=32, help="Output tile width after Concat/C2f.")
    parser.add_argument("--bytes-act", type=int, default=1, help="Activation bytes per element.")
    parser.add_argument("--buffer-kb", type=int, default=None, help="Optional SRAM size in KiB.")
    parser.add_argument("--max-buffer-frac", type=float, default=0.75, help="Pass threshold for peak/buffer.")
    parser.add_argument("--csv", default=None, help="Optional output CSV path.")
    args = parser.parse_args()

    json_paths = json_files(Path(args.path))
    rows = []
    for json_path in json_paths:
        rows.extend(
            build_neck_branch_checks(
                json_path,
                tile_h=args.tile_h,
                tile_w=args.tile_w,
                bytes_act=args.bytes_act,
                buffer_kb=args.buffer_kb,
                max_buffer_frac=args.max_buffer_frac,
            )
        )

    print(
        f"tile={args.tile_w}x{args.tile_h} bytes_act={args.bytes_act} "
        f"buffer_kb={args.buffer_kb if args.buffer_kb is not None else '-'} "
        f"max_buffer_frac={args.max_buffer_frac}"
    )
    print()
    print_summary(rows)
    print()
    print_table(rows, include_file=len(json_paths) > 1)

    if args.csv:
        write_csv(args.csv, rows)
        print(f"\nWrote CSV: {args.csv}")


if __name__ == "__main__":
    main()
