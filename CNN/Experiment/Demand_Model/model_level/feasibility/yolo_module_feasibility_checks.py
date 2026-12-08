import argparse
import math
import re
import sys
from pathlib import Path

MODEL_LEVEL_DIR = Path(__file__).resolve().parents[1]
DEMAND_MODEL_DIR = Path(__file__).resolve().parents[2]
for import_dir in (MODEL_LEVEL_DIR, DEMAND_MODEL_DIR):
    if str(import_dir) not in sys.path:
        sys.path.insert(0, str(import_dir))

from common.feasibility_utils import (
    buffer_tile_annotation,
    format_bool,
    module_overlap_overhead_estimate,
    parse_int_or_none,
    sum_channels,
)
from common.module_graph_utils import spatial_list_text, unique_spatials
from common.table_utils import print_aligned_table, write_csv_rows
from common.yolo_profile_utils import (
    DEFAULT_PROFILE_DIR,
    json_files,
    load_json,
    parsed_rows_by_module,
    shape_items,
    top_level_modules,
)


# ======= Spatial mapping checks ======= #


def _spatial_mapping_check(item: dict) -> dict:
    module_type = item.get("module_type") or "Unknown"
    input_spatials = unique_spatials(shape_items(item.get("input_shape")))
    output_spatials = unique_spatials(shape_items(item.get("output_shape")))
    same_spatial = input_spatials == output_spatials
    changes_wh = not same_spatial

    if module_type == "Detect":
        tile_remap = "terminal"
        spatial_note = "terminal multi-scale output"
    elif module_type == "Concat":
        tile_remap = "no, branch align"
        spatial_note = "fan-in same spatial" if not changes_wh else "fan-in spatial mismatch"
    elif module_type == "Upsample":
        tile_remap = "yes"
        spatial_note = "upsample scale change"
    elif changes_wh:
        tile_remap = "yes"
        spatial_note = "spatial scale change"
    else:
        tile_remap = "no"
        spatial_note = "same spatial"

    return {
        "input_spatial": spatial_list_text(input_spatials),
        "output_spatial": spatial_list_text(output_spatials),
        "same_spatial": format_bool(same_spatial),
        "changes_wh": format_bool(changes_wh),
        "tile_remap": tile_remap,
        "spatial_note": spatial_note,
    }


# ======= Channel / internal buffer estimates ======= #


def _main_output_channels(item: dict) -> int:
    shapes = shape_items(item.get("output_shape"))
    if not shapes:
        return 0
    return shapes[0][0]


def _sum_input_channels(item: dict) -> int:
    return sum_channels(item.get("input_shape"), shape_items)


def _sum_output_channels(item: dict) -> int:
    return sum_channels(item.get("output_shape"), shape_items)


def _max_parsed_concat_channels(rows: list[dict]) -> int:
    concat_channels = [
        row["c_out"]
        for row in rows
        if row["type"].lower() == "concat"
    ]
    return max(concat_channels) if concat_channels else 0


def _first_conv_row(rows: list[dict], suffix: str) -> dict | None:
    for row in rows:
        if str(row["idx"]).endswith(suffix) and row["type"].lower() == "conv":
            return row
    return None


def _c2f_internal_components(
    rows: list[dict],
    tile_h: int,
    tile_w: int,
    bytes_act: int,
) -> dict:
    bottleneck_ids = set()
    shortcut = False
    split_channels = None

    for row in rows:
        idx = str(row["idx"])
        route = row.get("route") if isinstance(row.get("route"), dict) else {}
        match = re.search(r"\.b(\d+)\.", idx)
        if match:
            bottleneck_ids.add(int(match.group(1)))
        if row["type"].lower() == "add" or route.get("shortcut_add"):
            shortcut = True
        if route.get("is_split"):
            split_channels = route.get("split_channels")

    cv1 = _first_conv_row(rows, ".cv1")
    hidden_c = split_channels or (int(cv1["c_out"]) // 2 if cv1 else 0)
    concat_c = _max_parsed_concat_channels(rows)
    bottleneck_num = len(bottleneck_ids)
    tile_area = tile_h * tile_w
    hidden_tile_b = tile_area * max(hidden_c, 0) * bytes_act
    concat_tile_b = tile_area * max(concat_c, 0) * bytes_act

    if bottleneck_num <= 0:
        bottleneck_workspace_b = 0
        workspace_terms = 0
    elif shortcut:
        # Residual add needs the shortcut input plus a main/add output tile
        # live around the add point. The shortcut tile itself is already one
        # of the retained concat-chain terms, so this models extra workspace.
        workspace_terms = 2
        bottleneck_workspace_b = 2 * hidden_tile_b
    else:
        # No residual add, but the bottleneck chain still needs one hidden
        # workspace tile while producing the next concat term.
        workspace_terms = 1
        bottleneck_workspace_b = hidden_tile_b

    return {
        "c2f_bottleneck_num": bottleneck_num,
        "c2f_shortcut": "yes" if shortcut else "no",
        "c2f_hidden_C": hidden_c,
        "c2f_internal_concat_C": concat_c,
        "c2f_concat_terms": round(concat_c / hidden_c) if hidden_c and concat_c else 0,
        "c2f_hidden_tile_B": hidden_tile_b,
        "c2f_internal_concat_tile_B": concat_tile_b,
        "c2f_residual_workspace_terms": workspace_terms,
        "c2f_residual_workspace_B": bottleneck_workspace_b,
        "c2f_internal_peak_tmp_B": concat_tile_b + bottleneck_workspace_b,
    }


def _internal_buffer_estimate(
    item: dict,
    rows: list[dict],
    tile_h: int,
    tile_w: int,
    bytes_act: int,
    buffer_bytes: int | None,
    max_buffer_frac: float,
) -> dict:
    module_type = item.get("module_type") or "Unknown"
    out_c = _main_output_channels(item)
    factor = 1.0
    method = "single output tile"
    c2f = None

    if module_type == "C2f":
        c2f = _c2f_internal_components(
            rows,
            tile_h=tile_h,
            tile_w=tile_w,
            bytes_act=bytes_act,
        )
        tile_tmp = c2f["c2f_internal_peak_tmp_B"]
        output_b = tile_h * tile_w * max(out_c, 1) * bytes_act
        if output_b:
            factor = tile_tmp / output_b
        else:
            factor = 0.0
        method = "C2f internal concat + bottleneck residual/workspace"
    elif module_type == "SPPF":
        concat_c = _max_parsed_concat_channels(rows)
        ratio = concat_c / out_c if out_c else 2.0
        factor = max(3.0, ratio)
        method = "pool chain + internal concat"
    elif module_type == "Concat":
        out_sum = _sum_output_channels(item)
        factor = (_sum_input_channels(item) + out_sum) / out_sum if out_sum else 2.0
        out_c = out_sum
        method = "branch inputs + output"
    elif module_type == "Detect":
        return {
            "internal_factor": "-",
            "internal_method": "terminal; estimate per detect head separately",
            "tile_tmp_B": "-",
            "buffer_frac": "-",
            "buffer_check": "-",
        }

    if module_type != "C2f":
        tile_tmp = math.ceil(factor * tile_h * tile_w * max(out_c, 1) * bytes_act)
    if buffer_bytes is None:
        buffer_frac = "-"
        buffer_check = "-"
    else:
        frac = tile_tmp / buffer_bytes
        buffer_frac = f"{frac:.3f}"
        buffer_check = "ok" if frac <= max_buffer_frac else "exceeds"

    return {
        "internal_factor": f"{factor:.2f}",
        "internal_method": method,
        "tile_tmp_B": str(tile_tmp),
        "c2f_bottleneck_num": str(c2f["c2f_bottleneck_num"]) if c2f else "-",
        "c2f_shortcut": c2f["c2f_shortcut"] if c2f else "-",
        "c2f_hidden_C": str(c2f["c2f_hidden_C"]) if c2f else "-",
        "c2f_internal_concat_C": str(c2f["c2f_internal_concat_C"]) if c2f else "-",
        "c2f_concat_terms": str(c2f["c2f_concat_terms"]) if c2f else "-",
        "c2f_hidden_tile_B": str(c2f["c2f_hidden_tile_B"]) if c2f else "-",
        "c2f_internal_concat_tile_B": str(c2f["c2f_internal_concat_tile_B"]) if c2f else "-",
        "c2f_residual_workspace_terms": str(c2f["c2f_residual_workspace_terms"]) if c2f else "-",
        "c2f_residual_workspace_B": str(c2f["c2f_residual_workspace_B"]) if c2f else "-",
        "c2f_internal_peak_tmp_B": str(c2f["c2f_internal_peak_tmp_B"]) if c2f else "-",
        "buffer_frac": buffer_frac,
        "buffer_check": buffer_check,
    }


# ======= Effective halo / halo-aware buffer estimates ======= #


def _effective_halo(rows: list[dict], module_type: str) -> dict:
    halo = 0
    spatial_boundary = False
    rf_ops = []

    for row in rows:
        row_type = row["type"].lower()
        kernel = row["kernel"]
        same_spatial = (row["h_in"], row["w_in"]) == (row["h_out"], row["w_out"])

        if row_type in {"conv", "conv2d", "maxpool", "maxpool2d"}:
            per_side = max((kernel - 1) // 2, 0)
            halo += per_side
            if per_side:
                rf_ops.append(f"{row['type']}k{kernel}")
            if not same_spatial:
                spatial_boundary = True

    if module_type == "Detect":
        note = "terminal/multi-scale; derive per detect head if needed"
        halo_text = "derive"
    elif spatial_boundary:
        note = "derived from parsed layers; spatial boundary separately handled"
        halo_text = str(halo)
    elif module_type in {"C2f", "SPPF"}:
        note = "derived from parsed layers; not a single-conv halo"
        halo_text = str(halo)
    else:
        note = "derived from parsed layers"
        halo_text = str(halo)

    return {
        "effective_halo": halo_text,
        "rf_ops": ",".join(rf_ops) or "-",
        "halo_note": note,
    }


def _halo_tile_buffer_estimate(
    item: dict,
    effective_halo,
    tile_h: int,
    tile_w: int,
    bytes_act: int,
    tile_tmp,
    buffer_bytes: int | None,
    max_buffer_frac: float,
) -> dict:
    halo = parse_int_or_none(effective_halo)
    tmp_b = parse_int_or_none(tile_tmp)
    if halo is None or tmp_b is None:
        return {
            "input_halo_wh": "-",
            "input_tile_with_halo_B": "-",
            "output_tile_B": "-",
            "peak_lower_B": "-",
            "peak_upper_B": "-",
            "peak_lower_frac": "-",
            "peak_upper_frac": "-",
            "peak_lower_check": "-",
            "peak_upper_check": "-",
        }

    c_in = _sum_input_channels(item)
    c_out = _sum_output_channels(item)
    input_halo_h = tile_h + 2 * halo
    input_halo_w = tile_w + 2 * halo
    input_b = input_halo_h * input_halo_w * max(c_in, 1) * bytes_act
    output_b = tile_h * tile_w * max(c_out, 1) * bytes_act
    peak_lower = input_b + max(tmp_b, output_b)
    peak_upper = input_b + tmp_b + output_b

    if buffer_bytes is None:
        peak_lower_frac = "-"
        peak_upper_frac = "-"
        peak_lower_check = "-"
        peak_upper_check = "-"
    else:
        lower_frac = peak_lower / buffer_bytes
        upper_frac = peak_upper / buffer_bytes
        peak_lower_frac = f"{lower_frac:.3f}"
        peak_upper_frac = f"{upper_frac:.3f}"
        peak_lower_check = "ok" if lower_frac <= max_buffer_frac else "exceeds"
        peak_upper_check = "ok" if upper_frac <= max_buffer_frac else "exceeds"

    return {
        "input_halo_wh": f"{input_halo_w}x{input_halo_h}",
        "input_tile_with_halo_B": str(input_b),
        "output_tile_B": str(output_b),
        "peak_lower_B": str(peak_lower),
        "peak_upper_B": str(peak_upper),
        "peak_lower_frac": peak_lower_frac,
        "peak_upper_frac": peak_upper_frac,
        "peak_lower_check": peak_lower_check,
        "peak_upper_check": peak_upper_check,
    }


# ======= Module status / row assembly ======= #


def _module_status(row: dict) -> str:
    if row["tile_remap"] not in {"no", "no, branch align"} or row["changes_wh"] == "yes":
        return "soft boundary"
    if row["peak_lower_check"] == "exceeds":
        return "soft boundary"
    if row["peak_upper_check"] == "exceeds" or row["buffer_check"] == "exceeds":
        return "buffer-sensitive"
    return "fusion-capable"


def build_feasibility_checks(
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
    parsed_by_module = parsed_rows_by_module(json_path)
    buffer_bytes = buffer_kb * 1024 if buffer_kb is not None else None

    rows = []
    for item in modules:
        module_id = int(item["index"])
        module_type = item.get("module_type") or "Unknown"
        parsed_rows = parsed_by_module.get(module_id, [])

        row = {
            "file": json_path.name,
            "module_id": f"M{module_id}",
            "module_type": module_type,
            "parsed_layers": len(parsed_rows),
        }
        row.update(_spatial_mapping_check(item))
        row.update(
            _internal_buffer_estimate(
                item,
                parsed_rows,
                tile_h=tile_h,
                tile_w=tile_w,
                bytes_act=bytes_act,
                buffer_bytes=buffer_bytes,
                max_buffer_frac=max_buffer_frac,
            )
        )
        row.update(_effective_halo(parsed_rows, module_type))
        row.update(
            _halo_tile_buffer_estimate(
                item,
                row["effective_halo"],
                tile_h=tile_h,
                tile_w=tile_w,
                bytes_act=bytes_act,
                tile_tmp=row["tile_tmp_B"],
                buffer_bytes=buffer_bytes,
                max_buffer_frac=max_buffer_frac,
            )
        )
        row.update(
            module_overlap_overhead_estimate(
                item,
                row["effective_halo"],
                tile_h=tile_h,
                tile_w=tile_w,
                bytes_act=bytes_act,
                shape_items=shape_items,
                unsupported_types={"Concat", "Detect", "Upsample"},
            )
        )
        row["status"] = _module_status(row)
        row.update(
            buffer_tile_annotation(
                peak_low_b=row["peak_lower_B"],
                peak_high_b=row["peak_upper_B"],
                peak_low_frac=row["peak_lower_frac"],
                peak_high_frac=row["peak_upper_frac"],
                overlap_compensation_ratio=row["overlap_compensation_ratio"],
                max_buffer_frac=max_buffer_frac,
                status=row["status"],
            )
        )
        rows.append(row)

    return rows


# ======= Table / CSV output ======= #


def _print_table(rows: list[dict], include_file: bool, include_buffer_check: bool):
    fields = [
        "module_id",
        "module_type",
        "input_spatial",
        "output_spatial",
        "same_spatial",
        "changes_wh",
        "tile_remap",
        "internal_factor",
        "tile_tmp_B",
        "c2f_shortcut",
        "c2f_hidden_C",
        "c2f_internal_concat_C",
        "c2f_residual_workspace_B",
        "input_halo_wh",
        "input_tile_with_halo_B",
        "output_tile_B",
        "peak_lower_B",
        "peak_upper_B",
        "required_sram_low_kb",
        "required_sram_high_kb",
        "overlap_compensation_ratio",
        "total_input_read_B_no_cache",
        "tile_recommendation",
        "status",
        "effective_halo",
        "rf_ops",
        "halo_note",
    ]
    if include_buffer_check:
        fields.insert(fields.index("effective_halo"), "buffer_frac")
        fields.insert(fields.index("effective_halo"), "buffer_check")
    if include_file:
        fields = ["file", *fields]

    headers = {
        "file": "file",
        "module_id": "Module",
        "module_type": "Type",
        "input_spatial": "Input WH",
        "output_spatial": "Output WH",
        "same_spatial": "Same?",
        "changes_wh": "WH change?",
        "tile_remap": "Tile remap",
        "internal_factor": "Tmp factor",
        "tile_tmp_B": "Tmp tile B",
        "c2f_shortcut": "C2f shortcut",
        "c2f_hidden_C": "C2f hidden C",
        "c2f_internal_concat_C": "C2f concat C",
        "c2f_residual_workspace_B": "C2f res ws B",
        "input_halo_wh": "Input halo WH",
        "input_tile_with_halo_B": "Input halo B",
        "output_tile_B": "Output tile B",
        "peak_lower_B": "Peak low B",
        "peak_upper_B": "Peak high B",
        "required_sram_low_kb": "Req SRAM low KB",
        "required_sram_high_kb": "Req SRAM high KB",
        "overlap_compensation_ratio": "Overlap ratio",
        "total_input_read_B_no_cache": "Total input read B",
        "tile_recommendation": "Tile rec",
        "status": "Status",
        "buffer_check": "Buf check",
        "buffer_frac": "Buf frac",
        "effective_halo": "Halo",
        "rf_ops": "RF ops",
        "halo_note": "Halo note",
    }

    print_aligned_table(
        rows,
        fields,
        headers,
        right_align={
            "internal_factor",
            "tile_tmp_B",
            "c2f_hidden_C",
            "c2f_internal_concat_C",
            "c2f_residual_workspace_B",
            "input_tile_with_halo_B",
            "output_tile_B",
            "peak_lower_B",
            "peak_upper_B",
            "required_sram_low_kb",
            "required_sram_high_kb",
            "overlap_compensation_ratio",
            "total_input_read_B_no_cache",
            "buffer_frac",
            "effective_halo",
        },
    )


def _write_csv(path: str | Path, rows: list[dict]):
    fields = [
        "file",
        "module_id",
        "module_type",
        "parsed_layers",
        "input_spatial",
        "output_spatial",
        "same_spatial",
        "changes_wh",
        "tile_remap",
        "spatial_note",
        "internal_factor",
        "internal_method",
        "tile_tmp_B",
        "c2f_bottleneck_num",
        "c2f_shortcut",
        "c2f_hidden_C",
        "c2f_internal_concat_C",
        "c2f_concat_terms",
        "c2f_hidden_tile_B",
        "c2f_internal_concat_tile_B",
        "c2f_residual_workspace_terms",
        "c2f_residual_workspace_B",
        "c2f_internal_peak_tmp_B",
        "buffer_frac",
        "buffer_check",
        "input_halo_wh",
        "input_tile_with_halo_B",
        "output_tile_B",
        "peak_lower_B",
        "peak_upper_B",
        "required_sram_low_kb",
        "required_sram_high_kb",
        "peak_lower_frac",
        "peak_upper_frac",
        "peak_lower_check",
        "peak_upper_check",
        "overlap_model",
        "scan_order",
        "along_track_axis",
        "across_track_axis",
        "out_fm_w",
        "out_fm_h",
        "in_fm_w",
        "in_fm_h",
        "num_tiles_w",
        "num_tiles_h",
        "num_tiles_total",
        "total_input_read_B_no_cache",
        "unique_input_B",
        "overlap_extra_B",
        "overlap_compensation_ratio",
        "avg_input_read_per_tile_B",
        "max_input_read_per_tile_B",
        "edge_clipping_enabled",
        "tile_recommendation",
        "tile_recommendation_reason",
        "status",
        "effective_halo",
        "rf_ops",
        "halo_note",
    ]
    write_csv_rows(path, rows, fields)


# ======= CLI entrypoint ======= #


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run spatial mapping, internal buffer, and effective halo checks "
            "for YOLO module-level fusion feasibility."
        )
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=str(DEFAULT_PROFILE_DIR),
        help="JSON file or directory of JSON dumps. Default: Model_Layer_Profile/forward_ok",
    )
    parser.add_argument("--tile-h", type=int, default=32, help="Output tile height for tmp-buffer estimate.")
    parser.add_argument("--tile-w", type=int, default=32, help="Output tile width for tmp-buffer estimate.")
    parser.add_argument("--bytes-act", type=int, default=1, help="Activation bytes per element.")
    parser.add_argument("--buffer-kb", type=int, default=None, help="Optional tile buffer size in KiB.")
    parser.add_argument(
        "--max-buffer-frac",
        type=float,
        default=0.75,
        help="Pass threshold for tmp tile bytes / buffer bytes when --buffer-kb is set.",
    )
    parser.add_argument("--csv", default=None, help="Optional output CSV path.")
    args = parser.parse_args()

    all_rows = []
    json_paths = json_files(Path(args.path))
    for json_path in json_paths:
        all_rows.extend(
            build_feasibility_checks(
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
        f"buffer_kb={args.buffer_kb if args.buffer_kb is not None else '-'}"
    )
    print()
    _print_table(
        all_rows,
        include_file=len(json_paths) > 1,
        include_buffer_check=args.buffer_kb is not None,
    )

    if args.csv:
        _write_csv(args.csv, all_rows)
        print(f"\nWrote CSV: {args.csv}")


if __name__ == "__main__":
    main()
