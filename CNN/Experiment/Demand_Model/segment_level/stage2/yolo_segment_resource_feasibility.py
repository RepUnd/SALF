import argparse
import math
import re
import sys
from collections import Counter
from pathlib import Path


DEMAND_MODEL_DIR = Path(__file__).resolve().parents[2]
MODEL_LEVEL_DIR = DEMAND_MODEL_DIR / "model_level"
SEGMENT_LEVEL_DIR = DEMAND_MODEL_DIR / "segment_level"
for import_dir in (DEMAND_MODEL_DIR, MODEL_LEVEL_DIR, SEGMENT_LEVEL_DIR):
    if str(import_dir) not in sys.path:
        sys.path.insert(0, str(import_dir))

from segment_level.stage2.segment_resource_feasibility import BufferDecision, assess_segment_buffer
from common.feasibility_utils import (
    backward_required_tile,
    clipped_backward_input_overlap,
    dram_saving_annotation,
    effective_stride,
    main_input_spatial,
    main_output_spatial,
    parse_float_or_none,
    parse_int,
    parse_int_or_none,
    sum_channels,
)
from common.boundary_tensor_policy import (
    BOUNDARY_POLICIES,
    CONSERVATIVE_DRAM,
    DEFAULT_BOUNDARY_POLICY,
    boundary_policy_annotation,
    conservative_boundary_input_bytes,
)
from common.module_graph_utils import module_label, module_list, module_type
from common.table_utils import print_aligned_table, write_csv_rows
from common.yolo_profile_utils import (
    EXPERIMENT_DIR,
    detect_raw_head_shapes,
    detect_raw_head_demand,
    json_files,
    infer_sources,
    load_json,
    load_json_to_layer_demands,
    shape_items,
    top_level_modules,
    tensor_shapes_bytes,
)
from feasibility.yolo_module_feasibility_checks import build_feasibility_checks
from stage2.yolo_neck_branch_feasibility_checks import build_neck_branch_checks
from stage2.yolo_module_segment_candidates import build_module_segment_candidates
from salf.compute_trace.yolo_strategy import trace_yolo_strategy_depths


DEFAULT_PROFILE_JSON = (
    EXPERIMENT_DIR / "Model_Layer_Profile" / "forward_ok" / "yolov8n_1920_1080_ceil_fused.json"
)
HALO_METHOD_LINEAR = "sequential_backward_halo"
HALO_METHOD_BRANCH = "concat_consumer_backward_halo"
OVERLAP_POLICY = "II"
FALLBACK_POLICIES = ("none", "ii-to-ic")
DEFAULT_FALLBACK_POLICY = "none"
CONCAT_MODES = ("auto", "full-on-chip", "materialized-dram-backed", "cut-boundary")
DEFAULT_CONCAT_MODE = "auto"


CSV_FIELDS = [
    "file",
    "segment_id",
    "segment_type",
    "topology",
    "modules",
    "execution_modules",
    "candidate_contract_id",
    "boundary_input_tensors",
    "boundary_output_tensors",
    "module_types",
    "tile_h",
    "tile_w",
    "fm_buffer_kb",
    "bytes_act",
    "resource_model",
    "boundary_policy",
    "boundary_contract_id",
    "cross_unit_input_treatment",
    "cross_unit_output_treatment",
    "cross_unit_retention_assumed",
    "stage4_retention_proof_required",
    "boundary_input_producers",
    "requested_concat_mode",
    "concat_mode",
    "concat_decision_reason",
    "halo_method",
    "module_halos",
    "module_strides",
    "input_patch_wh",
    "input_patch_B",
    "concat_input_tile_wh",
    "concat_input_tile_B",
    "concat_materialized_tile_B",
    "main_source",
    "lateral_source",
    "main_input_read_B_no_cache",
    "lateral_input_read_B_no_cache",
    "upsample_scale",
    "upsample_input_tile_wh",
    "upsample_input_tile_B",
    "upsample_output_tile_B",
    "upsample_mapping",
    "lateral_distance",
    "lateral_lifetime_model",
    "lateral_lifetime_buffer_B",
    "base_peak_high_B_before_lateral_lifetime",
    "base_peak_high_ii_B_before_lateral_lifetime",
    "terminal_source_modules",
    "terminal_scale_names",
    "terminal_scale_core_input_B",
    "terminal_concurrent_source_B",
    "terminal_active_scale_intermediate_upper_B",
    "terminal_active_scale_output_buffer_B",
    "terminal_lifetime_model",
    "terminal_execution_boundary",
    "intermediate_lower_B",
    "intermediate_upper_B",
    "tmp_lower_B",
    "tmp_upper_B",
    "internal_extra_B",
    "output_buffer_B",
    "peak_low_B",
    "peak_high_B",
    "required_fm_buffer_low_kb",
    "required_fm_buffer_high_kb",
    "peak_low_budget_ratio",
    "peak_high_budget_ratio",
    "overlap_policy",
    "ii_reuse_buffer_B",
    "ii_reuse_buffer_note",
    "peak_low_ii_B",
    "peak_high_ii_B",
    "required_fm_buffer_low_ii_kb",
    "required_fm_buffer_high_ii_kb",
    "peak_low_ii_budget_ratio",
    "peak_high_ii_budget_ratio",
    "fallback_policy",
    "fallback_applied",
    "selected_overlap_policy",
    "selected_peak_low_B",
    "selected_peak_high_B",
    "required_fm_buffer_low_selected_kb",
    "required_fm_buffer_high_selected_kb",
    "selected_peak_low_budget_ratio",
    "selected_peak_high_budget_ratio",
    "overlap_model",
    "scan_order",
    "along_track_axis",
    "across_track_axis",
    "num_tiles_total",
    "total_input_read_B_no_cache",
    "unique_input_B",
    "overlap_extra_B",
    "overlap_compensation_ratio",
    "dram_model",
    "baseline_layerwise_read_write_B",
    "fused_input_read_B_no_cache",
    "fused_output_write_B",
    "fused_segment_read_write_B",
    "estimated_dram_saving_B",
    "estimated_dram_saving_ratio",
    "full_onchip_peak_high_ii_B",
    "full_onchip_budget_ratio",
    "full_onchip_fused_read_write_B",
    "full_onchip_saving_B",
    "full_onchip_saving_ratio",
    "dram_backed_peak_high_ii_B",
    "dram_backed_budget_ratio",
    "dram_backed_fused_read_write_B",
    "dram_backed_saving_B",
    "dram_backed_saving_ratio",
    "cut_boundary_peak_high_B",
    "cut_boundary_budget_ratio",
    "tile_recommendation",
    "status",
    "reason",
    "configuration_id",
    "overlap_pattern",
    "d_ic",
    "policy_layer_count",
    "policy_assignment",
    "strategy_buffer_model",
    "base_macs",
    "recompute_extra_macs",
    "effective_macs",
    "strategy_compute_model",
    "trace_peak_live_B",
    "trace_compute_cycles",
    "trace_activation_ema_B",
    "trace_activation_ema_model",
    "trace_tile_event_count",
    "trace_mac_count",
]


def _module_ids_from_text(text: str) -> list[int]:
    module_ids = []
    for part in str(text).split(","):
        part = part.strip()
        if not part or part == "-":
            continue
        if not part.startswith("M"):
            raise ValueError(f"Expected module label like M3, got: {part}")
        module_ids.append(int(part[1:]))
    return module_ids


def _module_shape_maps(json_path: Path) -> dict[int, dict]:
    dump = load_json(json_path)
    return {int(item["index"]): item for item in top_level_modules(dump)}


def _baseline_act_bytes_by_module(json_path: Path, bytes_act: int) -> dict[int, int]:
    json_to_layer_demands = load_json_to_layer_demands()
    out: dict[int, int] = {}

    for row in json_to_layer_demands(json_path, bytes_act=bytes_act, bytes_w=1):
        module_id = int(str(row["idx"]).split(".", 1)[0])
        out[module_id] = out.get(module_id, 0) + int(row["ema_act_bytes"])

    dump = load_json(json_path)
    for item in top_level_modules(dump):
        if module_type(item) != "Detect":
            continue
        module_id = int(item["index"])
        out[module_id] = detect_raw_head_demand(
            dump,
            module_id,
            bytes_act=bytes_act,
            bytes_w=1,
        )["act_bytes"]
    return out


def _first_input_channels(module_items: dict[int, dict], module_id: int) -> int:
    return sum_channels(module_items[module_id].get("input_shape"), shape_items)


def _first_output_channels(module_items: dict[int, dict], module_id: int) -> int:
    shapes = shape_items(module_items[module_id].get("output_shape"))
    if not shapes:
        return 0
    return shapes[0][0]


def _required_kb(value: int | None) -> str:
    if value is None:
        return "-"
    return str(math.ceil(value / 1024))


def _ratio_text(value: int | None, fm_buffer_kb: int | None) -> tuple[str, float | None]:
    if value is None or fm_buffer_kb is None:
        return "-", None
    budget_b = fm_buffer_kb * 1024
    ratio = value / budget_b if budget_b > 0 else math.inf
    return f"{ratio:.3f}", ratio


def _fits_budget(value: int | None, fm_buffer_kb: int | None) -> bool:
    capacity = None if fm_buffer_kb is None else fm_buffer_kb * 1024
    return assess_segment_buffer(value, capacity) is BufferDecision.FITS


def _saving_value(row: dict) -> int | None:
    return parse_int_or_none(row.get("estimated_dram_saving_B"))


def _saving_ratio_value(row: dict) -> float | None:
    return parse_float_or_none(row.get("estimated_dram_saving_ratio"))


def _identity_dram_row(baseline_layerwise_b: int | None, model: str) -> dict:
    value = "-" if baseline_layerwise_b is None else str(baseline_layerwise_b)
    return {
        "dram_model": model,
        "baseline_layerwise_read_write_B": value,
        "fused_input_read_B_no_cache": "-",
        "fused_output_write_B": "-",
        "fused_segment_read_write_B": value,
        "estimated_dram_saving_B": "0" if baseline_layerwise_b is not None else "-",
        "estimated_dram_saving_ratio": "0.000000" if baseline_layerwise_b is not None else "-",
    }


def _concat_candidate_key(candidate: dict) -> tuple:
    saving_b = candidate.get("saving_B")
    saving_ratio = candidate.get("saving_ratio")
    peak_b = candidate.get("peak_high_ii_B")
    priority = candidate.get("priority", 99)
    return (
        saving_b if saving_b is not None else -math.inf,
        saving_ratio if saving_ratio is not None else -math.inf,
        -(peak_b if peak_b is not None else math.inf),
        -priority,
    )


def _best_concat_candidate(candidates: list[dict]) -> dict | None:
    feasible = [candidate for candidate in candidates if candidate.get("fits") and candidate.get("saving_B", 0) >= 0]
    if not feasible:
        return None
    return max(feasible, key=_concat_candidate_key)


def _parse_wh_text(value) -> tuple[int, int] | None:
    text = str(value).strip().lower()
    if "x" not in text:
        return None
    left, right = text.split("x", 1)
    width = parse_int_or_none(left)
    height = parse_int_or_none(right)
    if width is None or height is None:
        return None
    return width, height


def _module_id_from_label(value) -> int | None:
    text = str(value).strip()
    if not text.startswith("M"):
        return None
    return parse_int_or_none(text[1:])


def _shape_chw(shape) -> tuple[int, int, int] | None:
    if isinstance(shape, list) and len(shape) == 4:
        try:
            return int(shape[1]), int(shape[2]), int(shape[3])
        except (TypeError, ValueError):
            return None
    return None


def _shape_elements(shape) -> int | None:
    if isinstance(shape, list):
        total = 1
        for value in shape:
            if not isinstance(value, (int, float)):
                return None
            total *= int(value)
        return total
    if isinstance(shape, dict):
        total = 0
        for value in shape.values():
            elements = _shape_elements(value)
            if elements is not None:
                total += elements
        return total
    return None


def _tensor_bytes(shape, bytes_act: int) -> int | None:
    elements = _shape_elements(shape)
    if elements is None:
        return None
    return elements * bytes_act


def _first_tensor_bytes(shape, bytes_act: int) -> int | None:
    direct = _tensor_bytes(shape, bytes_act)
    if direct is not None:
        return direct
    if isinstance(shape, list):
        for item in shape:
            value = _first_tensor_bytes(item, bytes_act)
            if value is not None:
                return value
    if isinstance(shape, dict):
        for item in shape.values():
            value = _first_tensor_bytes(item, bytes_act)
            if value is not None:
                return value
    return None


def _full_output_bytes(module_items: dict[int, dict], module_id: int, bytes_act: int) -> int | None:
    spatial = main_output_spatial(module_items[module_id], shape_items)
    if spatial is None:
        return None
    out_w, out_h = spatial
    c_out = _first_output_channels(module_items, module_id)
    return out_w * out_h * max(c_out, 1) * bytes_act


def _concat_consumer_regions(
    concat_spatial: tuple[int, int] | None,
    consumer_output_spatial: tuple[int, int] | None,
    consumer_halo: int,
    tile_h: int,
    tile_w: int,
) -> list[tuple[int, int, int, int]]:
    if concat_spatial is None or consumer_output_spatial is None:
        return []

    concat_w, concat_h = concat_spatial
    out_w, out_h = consumer_output_spatial
    if concat_w <= 0 or concat_h <= 0 or out_w <= 0 or out_h <= 0 or tile_h <= 0 or tile_w <= 0:
        return []

    regions = []
    num_tiles_w = math.ceil(out_w / tile_w)
    num_tiles_h = math.ceil(out_h / tile_h)
    # Match FALCON's vertical-track scan: y direction first within a fixed x track.
    for tile_x in range(num_tiles_w):
        out_x0 = tile_x * tile_w
        out_x1 = min((tile_x + 1) * tile_w, out_w)
        x0 = max(0, out_x0 - consumer_halo)
        x1 = min(concat_w, out_x1 + consumer_halo)
        for tile_y in range(num_tiles_h):
            out_y0 = tile_y * tile_h
            out_y1 = min((tile_y + 1) * tile_h, out_h)
            y0 = max(0, out_y0 - consumer_halo)
            y1 = min(concat_h, out_y1 + consumer_halo)
            regions.append((x0, x1, y0, y1))
    return regions


def _source_output_read_no_cache(
    module_items: dict[int, dict],
    module_id: int,
    regions: list[tuple[int, int, int, int]],
    bytes_act: int,
) -> int | None:
    spatial = main_output_spatial(module_items[module_id], shape_items)
    if spatial is None or not regions:
        return None

    out_w, out_h = spatial
    c_out = _first_output_channels(module_items, module_id)
    if out_w <= 0 or out_h <= 0:
        return None

    total_b = 0
    for x0, x1, y0, y1 in regions:
        clipped_x0 = max(0, x0)
        clipped_x1 = min(out_w, x1)
        clipped_y0 = max(0, y0)
        clipped_y1 = min(out_h, y1)
        clipped_w = max(clipped_x1 - clipped_x0, 0)
        clipped_h = max(clipped_y1 - clipped_y0, 0)
        total_b += clipped_w * clipped_h * max(c_out, 1) * bytes_act
    return total_b


def _nearest_upsample_input_read_no_cache(
    input_spatial: tuple[int, int] | None,
    output_spatial: tuple[int, int] | None,
    c_in: int,
    regions: list[tuple[int, int, int, int]],
    bytes_act: int,
) -> int | None:
    if input_spatial is None or output_spatial is None:
        return None

    in_w, in_h = input_spatial
    out_w, out_h = output_spatial
    if in_w <= 0 or in_h <= 0 or out_w <= 0 or out_h <= 0 or not regions:
        return None

    scale_w = out_w / in_w
    scale_h = out_h / in_h
    if scale_w <= 0 or scale_h <= 0:
        return None

    total_b = 0
    for out_x0, out_x1, out_y0, out_y1 in regions:
        if out_x1 <= out_x0 or out_y1 <= out_y0:
            continue
        in_y0 = math.floor(out_y0 / scale_h)
        in_y1 = math.floor((out_y1 - 1) / scale_h) + 1
        clipped_y0 = max(0, in_y0)
        clipped_y1 = min(in_h, in_y1)
        in_x0 = math.floor(out_x0 / scale_w)
        in_x1 = math.floor((out_x1 - 1) / scale_w) + 1
        clipped_x0 = max(0, in_x0)
        clipped_x1 = min(in_w, in_x1)
        clipped_w = max(clipped_x1 - clipped_x0, 0)
        clipped_h = max(clipped_y1 - clipped_y0, 0)
        total_b += clipped_w * clipped_h * max(c_in, 1) * bytes_act
    return total_b


def _main_source_input_read_no_cache(
    module_items: dict[int, dict],
    rows_by_id: dict[int, dict],
    module_id: int,
    regions: list[tuple[int, int, int, int]],
    bytes_act: int,
) -> int | None:
    item = module_items[module_id]
    input_spatial = main_input_spatial(item, shape_items)
    output_spatial = main_output_spatial(item, shape_items)
    c_in = sum_channels(item.get("input_shape"), shape_items)

    if module_type(item) == "Upsample":
        return _nearest_upsample_input_read_no_cache(
            input_spatial,
            output_spatial,
            c_in=max(c_in, 1),
            regions=regions,
            bytes_act=bytes_act,
        )

    row = rows_by_id.get(module_id, {})
    halo = parse_int_or_none(row.get("effective_halo"))
    if halo is None:
        halo = 0
    if input_spatial is None or output_spatial is None or not regions:
        return None
    in_w, in_h = input_spatial
    stride = effective_stride(item, shape_items)
    total_b = 0
    for out_x0, out_x1, out_y0, out_y1 in regions:
        input_x0 = out_x0 * stride - halo
        input_x1 = (out_x1 - 1) * stride + 1 + halo
        input_y0 = out_y0 * stride - halo
        input_y1 = (out_y1 - 1) * stride + 1 + halo
        clipped_x0 = max(0, input_x0)
        clipped_x1 = min(in_w, input_x1)
        clipped_y0 = max(0, input_y0)
        clipped_y1 = min(in_h, input_y1)
        clipped_w = max(clipped_x1 - clipped_x0, 0)
        clipped_h = max(clipped_y1 - clipped_y0, 0)
        total_b += clipped_w * clipped_h * max(c_in, 1) * bytes_act
    return total_b


def _branch_execution_module_ids(
    candidate: dict,
    main_source_id: int | None,
    concat_id: int | None,
) -> list[int]:
    module_ids = _module_ids_from_text(candidate["modules"])
    if main_source_id is None or concat_id is None:
        return module_ids
    try:
        concat_index = module_ids.index(concat_id)
    except ValueError:
        return module_ids
    execution_ids = [main_source_id, *module_ids[concat_index:]]
    deduped = []
    for module_id in execution_ids:
        if module_id not in deduped:
            deduped.append(module_id)
    return deduped


def _linear_ii_reuse_buffer_b(
    module_ids: list[int],
    module_items: dict[int, dict],
    module_halos: list[int],
    input_patch_h: int,
    input_patch_w: int,
    c_in: int,
    tile_h: int,
    tile_w: int,
    bytes_act: int,
) -> tuple[int, str]:
    core_h, core_w, _ = backward_required_tile(
        module_ids,
        module_items,
        [0 for _ in module_halos],
        tile_h,
        tile_w,
        shape_items,
    )
    halo_extra_area = max(input_patch_h * input_patch_w - core_h * core_w, 0)
    reuse_b = halo_extra_area * max(c_in, 1) * bytes_act
    note = (
        "II_simplified_segment_input_halo; "
        f"input_patch={input_patch_w}x{input_patch_h}; "
        f"zero_halo_core={core_w}x{core_h}"
    )
    return reuse_b, note


def _branch_ii_reuse_buffer_b(
    branch_values: dict,
    tile_h: int,
    tile_w: int,
) -> tuple[int | None, str]:
    concat_input_b = parse_int_or_none(branch_values.get("concat_input_tile_B"))
    concat_wh = _parse_wh_text(branch_values.get("concat_input_tile_wh"))
    if concat_input_b is None or concat_wh is None:
        return None, "II_simplified_concat_consumer_halo_unavailable"

    concat_w, concat_h = concat_wh
    concat_area = concat_w * concat_h
    if concat_area <= 0:
        return None, "II_simplified_concat_consumer_halo_invalid_area"

    bytes_per_spatial_point = concat_input_b / concat_area
    core_concat_b = math.ceil(tile_h * tile_w * bytes_per_spatial_point)
    reuse_b = max(concat_input_b - core_concat_b, 0)
    note = (
        "II_simplified_concat_consumer_halo; "
        f"concat_patch={concat_w}x{concat_h}; "
        f"concat_core={tile_w}x{tile_h}"
    )
    return reuse_b, note


def _detect_branch_conv_layers(dump: dict, detect_id: int, scale_index: int, branch: str) -> list[dict]:
    prefix = f"model.{detect_id}.{branch}.{scale_index}."
    return [
        layer
        for layer in dump.get("layers", [])
        if isinstance(layer, dict)
        and str(layer.get("path", "")).startswith(prefix)
        and layer.get("module_type") == "Conv2d"
    ]


def _conv_layer_halo(layer: dict) -> int:
    attrs = layer.get("attributes") or {}
    kernel = attrs.get("kernel_size", [1, 1])
    if isinstance(kernel, list):
        kernel_h = int(kernel[0])
        kernel_w = int(kernel[1] if len(kernel) > 1 else kernel[0])
    else:
        kernel_h = kernel_w = int(kernel)
    return max((kernel_h - 1) // 2, (kernel_w - 1) // 2, 0)


def _conv_out_channels(layer: dict) -> int:
    shape = _shape_chw(layer.get("output_shape"))
    return shape[0] if shape is not None else 0


def _detect_scale_resource(
    dump: dict,
    detect_id: int,
    scale_index: int,
    input_shape,
    tile_h: int,
    tile_w: int,
    bytes_act: int,
) -> dict:
    chw = _shape_chw(input_shape)
    if chw is None:
        return {}

    c_in, full_h, full_w = chw
    core_h = min(tile_h, full_h)
    core_w = min(tile_w, full_w)
    core_area = core_h * core_w

    reg_layers = _detect_branch_conv_layers(dump, detect_id, scale_index, "cv2")
    cls_layers = _detect_branch_conv_layers(dump, detect_id, scale_index, "cv3")
    branch_halo = max(
        sum(_conv_layer_halo(layer) for layer in reg_layers),
        sum(_conv_layer_halo(layer) for layer in cls_layers),
        0,
    )
    patch_h = min(full_h, core_h + 2 * branch_halo)
    patch_w = min(full_w, core_w + 2 * branch_halo)

    reg_channels = [_conv_out_channels(layer) for layer in reg_layers]
    cls_channels = [_conv_out_channels(layer) for layer in cls_layers]
    reg_final_c = reg_channels[-1] if reg_channels else 0
    cls_final_c = cls_channels[-1] if cls_channels else 0
    reg_intermediate_c = sum(reg_channels[:-1])
    cls_intermediate_c = sum(cls_channels[:-1])

    core_input_b = core_area * max(c_in, 1) * bytes_act
    input_patch_b = patch_h * patch_w * max(c_in, 1) * bytes_act
    intermediate_lower_b = core_area * max([*reg_channels[:-1], *cls_channels[:-1], 0]) * bytes_act
    intermediate_upper_b = core_area * (reg_intermediate_c + cls_intermediate_c) * bytes_act
    output_buffer_b = core_area * (reg_final_c + cls_final_c) * bytes_act
    peak_low_b = core_input_b + max(intermediate_lower_b, output_buffer_b)
    peak_high_b = core_input_b + intermediate_upper_b + output_buffer_b
    ii_reuse_b = max(input_patch_b - core_input_b, 0)

    return {
        "scale": f"P{scale_index + 3}",
        "full_w": full_w,
        "full_h": full_h,
        "c_in": c_in,
        "core_w": core_w,
        "core_h": core_h,
        "patch_w": patch_w,
        "patch_h": patch_h,
        "halo": branch_halo,
        "core_input_B": core_input_b,
        "input_patch_B": input_patch_b,
        "ii_reuse_B": ii_reuse_b,
        "intermediate_lower_B": intermediate_lower_b,
        "intermediate_upper_B": intermediate_upper_b,
        "output_buffer_B": output_buffer_b,
        "peak_low_B": peak_low_b,
        "peak_high_B": peak_high_b,
    }


def _detect_scale_total_read_no_cache(scale: dict, tile_h: int, tile_w: int, bytes_act: int) -> tuple[int, int]:
    full_w = int(scale["full_w"])
    full_h = int(scale["full_h"])
    c_in = int(scale["c_in"])
    halo = int(scale["halo"])
    if full_w <= 0 or full_h <= 0:
        return 0, 0

    tiles_w = math.ceil(full_w / tile_w)
    tiles_h = math.ceil(full_h / tile_h)
    total_b = 0
    for tile_y in range(tiles_h):
        y0 = tile_y * tile_h
        y1 = min((tile_y + 1) * tile_h, full_h)
        patch_y0 = max(0, y0 - halo)
        patch_y1 = min(full_h, y1 + halo)
        for tile_x in range(tiles_w):
            x0 = tile_x * tile_w
            x1 = min((tile_x + 1) * tile_w, full_w)
            patch_x0 = max(0, x0 - halo)
            patch_x1 = min(full_w, x1 + halo)
            total_b += (patch_x1 - patch_x0) * (patch_y1 - patch_y0) * max(c_in, 1) * bytes_act
    return total_b, tiles_w * tiles_h


def _status_and_reason(
    peak_low_b: int | None,
    peak_high_b: int | None,
    fm_buffer_kb: int | None,
    conditional: bool,
    structural_ok: bool = True,
    structural_reason: str = "",
    policy_label: str = "II",
) -> tuple[str, str]:
    if not structural_ok:
        return "structural-boundary", structural_reason or "structural constraint failed"
    if peak_low_b is None or peak_high_b is None or fm_buffer_kb is None:
        return "analysis-only", "requires --fm-buffer-kb for budget decision"

    budget_b = fm_buffer_kb * 1024
    decision = assess_segment_buffer(peak_high_b, budget_b, lower_bound_bytes=peak_low_b)
    if decision is BufferDecision.LOWER_BOUND_EXCEEDS_CAPACITY:
        return "boundary", f"peak_low_{policy_label}_B exceeds feature-map buffer budget"
    if decision is BufferDecision.PEAK_EXCEEDS_CAPACITY:
        return "buffer-sensitive", f"peak_high_{policy_label}_B exceeds feature-map buffer budget"
    if conditional:
        return (
            "conditional-fusion-capable",
            f"{policy_label} peak fits; branch schedule/synchronization still required",
        )
    return "fusion-capable", f"peak_high_{policy_label}_B fits feature-map buffer budget"


def _resolve_overlap_policy(
    *,
    peak_low_b: int | None,
    peak_high_b: int | None,
    peak_low_ii_b: int | None,
    peak_high_ii_b: int | None,
    fm_buffer_kb: int | None,
    conditional: bool,
    fallback_policy: str,
    structural_ok: bool = True,
    structural_reason: str = "",
) -> tuple[str, str, dict]:
    if fallback_policy not in FALLBACK_POLICIES:
        raise ValueError(f"Unsupported fallback policy: {fallback_policy}")

    ii_status, ii_reason = _status_and_reason(
        peak_low_ii_b,
        peak_high_ii_b,
        fm_buffer_kb,
        conditional=conditional,
        structural_ok=structural_ok,
        structural_reason=structural_reason,
        policy_label="II",
    )
    selected_policy = OVERLAP_POLICY
    selected_low_b = peak_low_ii_b
    selected_high_b = peak_high_ii_b
    fallback_applied = "no"
    status = ii_status
    reason = ii_reason

    if (
        fallback_policy == "ii-to-ic"
        and structural_ok
        and ii_status in {"boundary", "buffer-sensitive"}
    ):
        ic_status, ic_reason = _status_and_reason(
            peak_low_b,
            peak_high_b,
            fm_buffer_kb,
            conditional=conditional,
            structural_ok=structural_ok,
            structural_reason=structural_reason,
            policy_label="IC",
        )
        if ic_status in {"fusion-capable", "conditional-fusion-capable"}:
            selected_policy = "IC"
            selected_low_b = peak_low_b
            selected_high_b = peak_high_b
            fallback_applied = "yes"
            status = ic_status
            reason = (
                "II peak exceeds feature-map buffer budget; "
                "IC fallback fits without keeping the II reuse buffer"
            )
        else:
            reason = f"{ii_reason}; IC fallback also infeasible ({ic_reason})"

    selected_low_ratio_text, _ = _ratio_text(selected_low_b, fm_buffer_kb)
    selected_high_ratio_text, _ = _ratio_text(selected_high_b, fm_buffer_kb)
    return status, reason, {
        "fallback_policy": fallback_policy,
        "fallback_applied": fallback_applied,
        "selected_overlap_policy": selected_policy,
        "selected_peak_low_B": "-" if selected_low_b is None else selected_low_b,
        "selected_peak_high_B": "-" if selected_high_b is None else selected_high_b,
        "required_fm_buffer_low_selected_kb": _required_kb(selected_low_b),
        "required_fm_buffer_high_selected_kb": _required_kb(selected_high_b),
        "selected_peak_low_budget_ratio": selected_low_ratio_text,
        "selected_peak_high_budget_ratio": selected_high_ratio_text,
    }


def _fits_with_fallback(
    *,
    peak_low_b: int | None,
    peak_high_b: int | None,
    peak_low_ii_b: int | None,
    peak_high_ii_b: int | None,
    fm_buffer_kb: int | None,
    fallback_policy: str,
) -> bool:
    if _fits_budget(peak_low_ii_b, fm_buffer_kb) and _fits_budget(peak_high_ii_b, fm_buffer_kb):
        return True
    return (
        fallback_policy == "ii-to-ic"
        and _fits_budget(peak_low_b, fm_buffer_kb)
        and _fits_budget(peak_high_b, fm_buffer_kb)
    )


def _tile_recommendation(status: str, overlap_ratio_text: str) -> str:
    if status in {"structural-boundary", "boundary"}:
        return "not-recommended"
    if status == "buffer-sensitive":
        overlap = parse_float_or_none(overlap_ratio_text)
        if overlap is not None and overlap > 1.5:
            return "buffer-sensitive-overlap-heavy"
        return "buffer-sensitive"
    if status == "analysis-only":
        return "analysis-only"

    overlap = parse_float_or_none(overlap_ratio_text)
    if overlap is None:
        return "usable-no-overlap-data"
    if overlap <= 0.5:
        return "preferred"
    if overlap <= 1.5:
        return "acceptable"
    if overlap <= 3.0:
        return "overlap-heavy"
    return "overlap-prohibitive"


def _empty_branch_fields() -> dict:
    return {
        "concat_mode": "-",
        "concat_input_tile_wh": "-",
        "concat_input_tile_B": 0,
        "concat_materialized_tile_B": 0,
        "main_source": "-",
        "lateral_source": "-",
        "main_input_read_B_no_cache": 0,
        "lateral_input_read_B_no_cache": 0,
        "upsample_scale": "-",
        "upsample_input_tile_wh": "-",
        "upsample_input_tile_B": 0,
        "upsample_output_tile_B": 0,
        "upsample_mapping": "no_upsample",
        "lateral_distance": "-",
    }


def _linear_resource_row(
    candidate: dict,
    json_path: Path,
    module_items: dict[int, dict],
    rows_by_id: dict[int, dict],
    baseline_act_by_module: dict[int, int],
    tile_h: int,
    tile_w: int,
    bytes_act: int,
    fm_buffer_kb: int | None,
    fallback_policy: str,
) -> dict:
    module_ids = _module_ids_from_text(candidate["modules"])
    segment_module_rows = [rows_by_id[module_id] for module_id in module_ids]
    module_halos = [parse_int(row["effective_halo"]) for row in segment_module_rows]
    module_types = [row["module_type"] for row in segment_module_rows]

    mismatch_edges = []
    for src_id, dst_id in zip(module_ids[:-1], module_ids[1:]):
        src_out = main_output_spatial(module_items[src_id], shape_items)
        dst_in = main_input_spatial(module_items[dst_id], shape_items)
        if src_out != dst_in:
            mismatch_edges.append(f"{module_label(src_id)}->{module_label(dst_id)}")

    c_in = _first_input_channels(module_items, module_ids[0])
    c_out = _first_output_channels(module_items, module_ids[-1])
    segment_input_spatial = main_input_spatial(module_items[module_ids[0]], shape_items)
    segment_output_spatial = main_output_spatial(module_items[module_ids[-1]], shape_items)

    input_patch_h, input_patch_w, module_strides = backward_required_tile(
        module_ids,
        module_items,
        module_halos,
        tile_h,
        tile_w,
        shape_items,
    )
    input_patch_b = input_patch_h * input_patch_w * max(c_in, 1) * bytes_act

    overlap_row = clipped_backward_input_overlap(
        segment_input_spatial,
        segment_output_spatial,
        c_in=max(c_in, 1),
        module_strides=module_strides,
        module_halos=module_halos,
        tile_h=tile_h,
        tile_w=tile_w,
        bytes_act=bytes_act,
    )

    output_tile_values = [parse_int(row["output_tile_B"]) for row in segment_module_rows]
    tmp_tile_values = [parse_int(row["tile_tmp_B"]) for row in segment_module_rows]
    output_buffer_b = output_tile_values[-1]
    intermediate_lower_b = max(output_tile_values[:-1], default=0)
    intermediate_upper_b = sum(output_tile_values[:-1])
    base_tmp_values = [min(tmp_b, out_b) for tmp_b, out_b in zip(tmp_tile_values, output_tile_values)]
    internal_extra_values = [max(tmp_b - out_b, 0) for tmp_b, out_b in zip(tmp_tile_values, output_tile_values)]
    tmp_lower_b = max(base_tmp_values, default=0)
    tmp_upper_b = sum(base_tmp_values)
    internal_extra_b = sum(internal_extra_values)

    peak_low_b = input_patch_b + max(intermediate_lower_b, tmp_lower_b + internal_extra_b, output_buffer_b)
    peak_high_b = input_patch_b + intermediate_upper_b + tmp_upper_b + internal_extra_b + output_buffer_b
    ii_reuse_buffer_b, ii_reuse_note = _linear_ii_reuse_buffer_b(
        module_ids=module_ids,
        module_items=module_items,
        module_halos=module_halos,
        input_patch_h=input_patch_h,
        input_patch_w=input_patch_w,
        c_in=c_in,
        tile_h=tile_h,
        tile_w=tile_w,
        bytes_act=bytes_act,
    )
    peak_low_ii_b = peak_low_b + ii_reuse_buffer_b
    peak_high_ii_b = peak_high_b + ii_reuse_buffer_b

    if segment_output_spatial is None:
        fused_output_write_b = "-"
    else:
        out_w, out_h = segment_output_spatial
        fused_output_write_b = out_w * out_h * max(c_out, 1) * bytes_act
    baseline_layerwise_b = sum(baseline_act_by_module.get(module_id, 0) for module_id in module_ids)
    dram_row = dram_saving_annotation(
        baseline_layerwise_read_write_b=baseline_layerwise_b,
        fused_input_read_b=overlap_row["unique_input_B"],
        fused_output_write_b=fused_output_write_b,
    )
    dram_row["dram_model"] = "baseline_layerwise_vs_tiled_fused_II_overlap_reuse"

    structural_ok = not mismatch_edges
    status, reason, selected_policy_row = _resolve_overlap_policy(
        peak_low_b=peak_low_b,
        peak_high_b=peak_high_b,
        peak_low_ii_b=peak_low_ii_b,
        peak_high_ii_b=peak_high_ii_b,
        fm_buffer_kb=fm_buffer_kb,
        conditional=False,
        fallback_policy=fallback_policy,
        structural_ok=structural_ok,
        structural_reason="internal edge spatial mismatch: " + ",".join(mismatch_edges),
    )
    peak_low_ratio_text, _ = _ratio_text(peak_low_b, fm_buffer_kb)
    peak_high_ratio_text, _ = _ratio_text(peak_high_b, fm_buffer_kb)
    peak_low_ii_ratio_text, _ = _ratio_text(peak_low_ii_b, fm_buffer_kb)
    peak_high_ii_ratio_text, _ = _ratio_text(peak_high_ii_b, fm_buffer_kb)

    return {
        "file": json_path.name,
        "segment_id": candidate["segment_id"],
        "segment_type": candidate["segment_type"],
        "topology": candidate["topology"],
        "modules": candidate["modules"],
        "module_types": "->".join(module_types),
        "tile_h": tile_h,
        "tile_w": tile_w,
        "fm_buffer_kb": fm_buffer_kb if fm_buffer_kb is not None else "-",
        "bytes_act": bytes_act,
        "resource_model": "linear_sequential",
        "requested_concat_mode": "-",
        "concat_mode": "-",
        "concat_decision_reason": "-",
        "halo_method": HALO_METHOD_LINEAR,
        "module_halos": "->".join(str(value) for value in module_halos),
        "module_strides": "->".join(str(value) for value in module_strides),
        "input_patch_wh": f"{input_patch_w}x{input_patch_h}",
        "input_patch_B": input_patch_b,
        **_empty_branch_fields(),
        "intermediate_lower_B": intermediate_lower_b,
        "intermediate_upper_B": intermediate_upper_b,
        "tmp_lower_B": tmp_lower_b,
        "tmp_upper_B": tmp_upper_b,
        "internal_extra_B": internal_extra_b,
        "output_buffer_B": output_buffer_b,
        "peak_low_B": peak_low_b,
        "peak_high_B": peak_high_b,
        "required_fm_buffer_low_kb": _required_kb(peak_low_b),
        "required_fm_buffer_high_kb": _required_kb(peak_high_b),
        "peak_low_budget_ratio": peak_low_ratio_text,
        "peak_high_budget_ratio": peak_high_ratio_text,
        "overlap_policy": OVERLAP_POLICY,
        "ii_reuse_buffer_B": ii_reuse_buffer_b,
        "ii_reuse_buffer_note": ii_reuse_note,
        "peak_low_ii_B": peak_low_ii_b,
        "peak_high_ii_B": peak_high_ii_b,
        "required_fm_buffer_low_ii_kb": _required_kb(peak_low_ii_b),
        "required_fm_buffer_high_ii_kb": _required_kb(peak_high_ii_b),
        "peak_low_ii_budget_ratio": peak_low_ii_ratio_text,
        "peak_high_ii_budget_ratio": peak_high_ii_ratio_text,
        **selected_policy_row,
        **overlap_row,
        **dram_row,
        "full_onchip_peak_high_ii_B": "-",
        "full_onchip_budget_ratio": "-",
        "full_onchip_fused_read_write_B": "-",
        "full_onchip_saving_B": "-",
        "full_onchip_saving_ratio": "-",
        "dram_backed_peak_high_ii_B": "-",
        "dram_backed_budget_ratio": "-",
        "dram_backed_fused_read_write_B": "-",
        "dram_backed_saving_B": "-",
        "dram_backed_saving_ratio": "-",
        "cut_boundary_peak_high_B": "-",
        "cut_boundary_budget_ratio": "-",
        "tile_recommendation": _tile_recommendation(status, overlap_row["overlap_compensation_ratio"]),
        "status": status,
        "reason": reason,
    }


def _branch_resource_rows_by_concat(
    json_path: Path,
    tile_h: int,
    tile_w: int,
    bytes_act: int,
    fm_buffer_kb: int | None,
) -> dict[str, dict]:
    rows = build_neck_branch_checks(
        json_path,
        tile_h=tile_h,
        tile_w=tile_w,
        bytes_act=bytes_act,
        buffer_kb=fm_buffer_kb,
        max_buffer_frac=1.0,
    )
    return {row["concat_module"]: row for row in rows}


def _branch_resource_row(
    candidate: dict,
    json_path: Path,
    module_items: dict[int, dict],
    rows_by_id: dict[int, dict],
    baseline_act_by_module: dict[int, int],
    branch_rows_by_concat: dict[str, dict],
    tile_h: int,
    tile_w: int,
    bytes_act: int,
    fm_buffer_kb: int | None,
    concat_mode: str,
    fallback_policy: str,
    boundary_policy: str,
) -> dict:
    if concat_mode not in CONCAT_MODES:
        raise ValueError(f"Unsupported concat mode: {concat_mode}")

    module_ids = _module_ids_from_text(candidate["modules"])
    concat_ids = [
        module_id
        for module_id in module_ids
        if module_type(module_items[module_id]) == "Concat"
    ]
    concat_label = module_label(concat_ids[0]) if concat_ids else "-"
    branch_row = branch_rows_by_concat.get(concat_label)

    if branch_row is None:
        peak_low_b = None
        peak_high_b = None
        ii_reuse_buffer_b = None
        ii_reuse_note = "II_simplified_concat_consumer_halo_unavailable"
        peak_low_ii_b = None
        peak_high_ii_b = None
        main_source_id = None
        lateral_source_id = None
        main_input_read_b = None
        lateral_input_read_b = None
        fused_input_read_b = None
        fused_output_write_b = None
        baseline_layerwise_b = None
        execution_ids = []
        consumer_id = None
        cut_peak_high_b = None
        overlap_row = {
            "overlap_model": "missing_branch_resource_row",
            "scan_order": "-",
            "along_track_axis": "-",
            "across_track_axis": "-",
            "num_tiles_total": "-",
            "total_input_read_B_no_cache": "-",
            "unique_input_B": "-",
            "overlap_extra_B": "-",
            "overlap_compensation_ratio": "-",
        }
        structural_ok = False
        structural_reason = f"no branch resource row for {concat_label}"
        status, reason = _status_and_reason(
            peak_low_b,
            peak_high_b,
            fm_buffer_kb,
            conditional=True,
            structural_ok=structural_ok,
            structural_reason=structural_reason,
        )
        peak_low_ratio_text, peak_high_ratio_text = "-", "-"
        peak_low_ii_ratio_text, peak_high_ii_ratio_text = "-", "-"
        branch_values = {}
    else:
        main_source_id = _module_id_from_label(branch_row.get("main_source"))
        lateral_source_id = _module_id_from_label(branch_row.get("lateral_source"))
        peak_low_b = parse_int_or_none(branch_row.get("peak_low_B"))
        peak_high_b = parse_int_or_none(branch_row.get("peak_high_B"))
        ii_reuse_buffer_b, ii_reuse_note = _branch_ii_reuse_buffer_b(
            branch_row,
            tile_h=tile_h,
            tile_w=tile_w,
        )
        peak_low_ii_b = (
            None if peak_low_b is None or ii_reuse_buffer_b is None else peak_low_b + ii_reuse_buffer_b
        )
        peak_high_ii_b = (
            None if peak_high_b is None or ii_reuse_buffer_b is None else peak_high_b + ii_reuse_buffer_b
        )
        structural_ok = branch_row.get("resource_status") != "structural-boundary"
        status, reason = _status_and_reason(
            peak_low_ii_b,
            peak_high_ii_b,
            fm_buffer_kb,
            conditional=True,
            structural_ok=structural_ok,
            structural_reason=branch_row.get("reason", ""),
        )
        peak_low_ratio_text, _ = _ratio_text(peak_low_b, fm_buffer_kb)
        peak_high_ratio_text, _ = _ratio_text(peak_high_b, fm_buffer_kb)
        peak_low_ii_ratio_text, _ = _ratio_text(peak_low_ii_b, fm_buffer_kb)
        peak_high_ii_ratio_text, _ = _ratio_text(peak_high_ii_b, fm_buffer_kb)
        overlap_row = {
            "overlap_model": branch_row.get("overlap_model", "-"),
            "scan_order": branch_row.get("scan_order", "-"),
            "along_track_axis": branch_row.get("along_track_axis", "-"),
            "across_track_axis": branch_row.get("across_track_axis", "-"),
            "num_tiles_total": branch_row.get("num_tiles_total", "-"),
            "total_input_read_B_no_cache": branch_row.get("total_input_read_B_no_cache", "-"),
            "unique_input_B": branch_row.get("unique_input_B", "-"),
            "overlap_extra_B": branch_row.get("overlap_extra_B", "-"),
            "overlap_compensation_ratio": branch_row.get("overlap_compensation_ratio", "-"),
        }
        branch_values = branch_row
        consumer_halo = parse_int_or_none(branch_row.get("consumer_halo"))
        if consumer_halo is None:
            consumer_halo = 0
        consumer_module_id = _module_id_from_label(branch_row.get("consumer_module"))
        concat_regions = _concat_consumer_regions(
            concat_spatial=main_output_spatial(module_items[concat_ids[0]], shape_items) if concat_ids else None,
            consumer_output_spatial=(
                main_output_spatial(module_items[consumer_module_id], shape_items)
                if consumer_module_id is not None
                else None
            ),
            consumer_halo=consumer_halo,
            tile_h=tile_h,
            tile_w=tile_w,
        )

        main_input_read_b = (
            None
            if main_source_id is None
            else _main_source_input_read_no_cache(
                module_items=module_items,
                rows_by_id=rows_by_id,
                module_id=main_source_id,
                regions=concat_regions,
                bytes_act=bytes_act,
            )
        )
        lateral_input_read_b = (
            None
            if lateral_source_id is None
            else _source_output_read_no_cache(
                module_items=module_items,
                module_id=lateral_source_id,
                regions=concat_regions,
                bytes_act=bytes_act,
            )
        )

        execution_ids = _branch_execution_module_ids(candidate, main_source_id, concat_ids[0] if concat_ids else None)
        baseline_layerwise_b = sum(baseline_act_by_module.get(module_id, 0) for module_id in execution_ids)
        consumer_id = execution_ids[-1] if execution_ids else None
        fused_output_write_b = (
            None
            if consumer_id is None
            else _full_output_bytes(module_items, consumer_id, bytes_act=bytes_act)
        )
        fused_input_read_b = (
            None
            if main_input_read_b is None or lateral_input_read_b is None
            else main_input_read_b + lateral_input_read_b
        )
        cut_peak_values = [
            value
            for value in (
                parse_int_or_none(rows_by_id.get(module_id, {}).get("peak_upper_B"))
                for module_id in execution_ids
            )
            if value is not None
        ]
        cut_peak_high_b = max(cut_peak_values, default=None)

    conservative_input_read_b = None
    conservative_producers: tuple[int, ...] = ()
    if branch_row is not None and execution_ids:
        dump = load_json(json_path)
        sources_by_consumer, _ = infer_sources(top_level_modules(dump))
        output_bytes_by_producer = {
            module_id: value
            for module_id in module_items
            if (value := _full_output_bytes(module_items, module_id, bytes_act))
            is not None
        }
        conservative_input_read_b, conservative_producers = (
            conservative_boundary_input_bytes(
                execution_ids,
                sources_by_consumer,
                output_bytes_by_producer,
            )
        )

    dram_backed_input_read_b = (
        conservative_input_read_b
        if boundary_policy == CONSERVATIVE_DRAM
        else fused_input_read_b
    )
    dram_backed_dram_row = dram_saving_annotation(
        baseline_layerwise_read_write_b=baseline_layerwise_b,
        fused_input_read_b=dram_backed_input_read_b,
        fused_output_write_b=fused_output_write_b,
    )
    dram_backed_dram_row["dram_model"] = (
        "conservative_cross_unit_dram_materialization"
        if boundary_policy == CONSERVATIVE_DRAM
        else "baseline_layerwise_vs_materialized_dram_backed_concat"
    )

    full_input_read_b = main_input_read_b
    full_dram_row = dram_saving_annotation(
        baseline_layerwise_read_write_b=baseline_layerwise_b,
        fused_input_read_b=full_input_read_b,
        fused_output_write_b=fused_output_write_b,
    )
    full_dram_row["dram_model"] = "baseline_layerwise_vs_full_onchip_concat"

    cut_dram_row = _identity_dram_row(
        baseline_layerwise_b,
        "cut_boundary_uses_layerwise_baseline_for_unselected_branch_segment",
    )

    lateral_tile_b = parse_int_or_none(branch_values.get("lateral_input_tile_B"))
    full_peak_high_b = (
        None if peak_high_b is None or lateral_tile_b is None else peak_high_b + lateral_tile_b
    )
    full_peak_high_ii_b = (
        None if peak_high_ii_b is None or lateral_tile_b is None else peak_high_ii_b + lateral_tile_b
    )

    full_fits = (
        _fits_with_fallback(
            peak_low_b=peak_low_b,
            peak_high_b=full_peak_high_b,
            peak_low_ii_b=peak_low_ii_b,
            peak_high_ii_b=full_peak_high_ii_b,
            fm_buffer_kb=fm_buffer_kb,
            fallback_policy=fallback_policy,
        )
        and (_saving_value(full_dram_row) is not None and _saving_value(full_dram_row) > 0)
    )
    dram_backed_fits = (
        _fits_with_fallback(
            peak_low_b=peak_low_b,
            peak_high_b=peak_high_b,
            peak_low_ii_b=peak_low_ii_b,
            peak_high_ii_b=peak_high_ii_b,
            fm_buffer_kb=fm_buffer_kb,
            fallback_policy=fallback_policy,
        )
        and (_saving_value(dram_backed_dram_row) is not None and _saving_value(dram_backed_dram_row) > 0)
    )
    cut_fits = _fits_budget(cut_peak_high_b, fm_buffer_kb)
    concat_candidates = [
        {
            "mode": "full-on-chip",
            "fits": full_fits,
            "saving_B": _saving_value(full_dram_row),
            "saving_ratio": _saving_ratio_value(full_dram_row),
            "peak_high_ii_B": full_peak_high_ii_b,
            "priority": 0,
        },
        {
            "mode": "materialized-dram-backed",
            "fits": dram_backed_fits,
            "saving_B": _saving_value(dram_backed_dram_row),
            "saving_ratio": _saving_ratio_value(dram_backed_dram_row),
            "peak_high_ii_B": peak_high_ii_b,
            "priority": 1,
        },
        {
            "mode": "cut-boundary",
            "fits": cut_fits,
            "saving_B": _saving_value(cut_dram_row),
            "saving_ratio": _saving_ratio_value(cut_dram_row),
            "peak_high_ii_B": cut_peak_high_b,
            "priority": 2,
        },
    ]

    requested_concat_mode = concat_mode
    resolved_concat_mode = concat_mode
    concat_decision_reason = "fixed concat mode requested"
    if boundary_policy == CONSERVATIVE_DRAM:
        resolved_concat_mode = "materialized-dram-backed"
        concat_decision_reason = (
            "conservative boundary policy materializes every cross-unit Concat input in DRAM"
        )
    elif concat_mode == "auto":
        best_candidate = _best_concat_candidate(concat_candidates)
        if best_candidate is not None:
            resolved_concat_mode = best_candidate["mode"]
            concat_decision_reason = (
                "auto selected feasible concat mode with maximum estimated DRAM saving; "
                f"saving_B={best_candidate.get('saving_B')}"
            )
        else:
            resolved_concat_mode = "cut-boundary"
            concat_decision_reason = "auto found no positive-saving feasible concat mode; retile or split internals"

    if resolved_concat_mode == "full-on-chip":
        peak_high_b = full_peak_high_b
        peak_high_ii_b = full_peak_high_ii_b
        peak_high_ratio_text, _ = _ratio_text(peak_high_b, fm_buffer_kb)
        peak_high_ii_ratio_text, _ = _ratio_text(peak_high_ii_b, fm_buffer_kb)
        dram_row = full_dram_row
        status, reason, selected_policy_row = _resolve_overlap_policy(
            peak_low_b=peak_low_b,
            peak_high_b=peak_high_b,
            peak_low_ii_b=peak_low_ii_b,
            peak_high_ii_b=peak_high_ii_b,
            fm_buffer_kb=fm_buffer_kb,
            conditional=True,
            fallback_policy=fallback_policy,
            structural_ok=branch_row is not None and branch_row.get("resource_status") != "structural-boundary",
            structural_reason=branch_row.get("reason", "") if branch_row else "",
        )
        if status == "conditional-fusion-capable" and selected_policy_row["selected_overlap_policy"] == "II":
            reason = "II peak fits; full-on-chip concat keeps lateral tile on-chip across branch lifetime"
        resource_model = "branch_concat_consumer_full_onchip"
    elif resolved_concat_mode == "materialized-dram-backed":
        dram_row = dram_backed_dram_row
        status, reason, selected_policy_row = _resolve_overlap_policy(
            peak_low_b=peak_low_b,
            peak_high_b=peak_high_b,
            peak_low_ii_b=peak_low_ii_b,
            peak_high_ii_b=peak_high_ii_b,
            fm_buffer_kb=fm_buffer_kb,
            conditional=True,
            fallback_policy=fallback_policy,
            structural_ok=branch_row is not None and branch_row.get("resource_status") != "structural-boundary",
            structural_reason=branch_row.get("reason", "") if branch_row else "",
        )
        if status == "conditional-fusion-capable" and selected_policy_row["selected_overlap_policy"] == "II":
            reason = (
                "II peak fits; materialized concat uses DRAM-backed lateral tile "
                "and requires DMA readiness at concat time"
            )
        resource_model = (
            "branch_concat_consumer_conservative_dram"
            if boundary_policy == CONSERVATIVE_DRAM
            else "branch_concat_consumer_materialized_dram_backed"
        )
    elif resolved_concat_mode == "cut-boundary":
        peak_low_b = cut_peak_high_b
        peak_high_b = cut_peak_high_b
        peak_low_ii_b = cut_peak_high_b
        peak_high_ii_b = cut_peak_high_b
        ii_reuse_buffer_b = 0 if cut_peak_high_b is not None else None
        ii_reuse_note = "cut_boundary_no_segment_ii_reuse"
        peak_low_ratio_text, _ = _ratio_text(peak_low_b, fm_buffer_kb)
        peak_high_ratio_text, _ = _ratio_text(peak_high_b, fm_buffer_kb)
        peak_low_ii_ratio_text, _ = _ratio_text(peak_low_ii_b, fm_buffer_kb)
        peak_high_ii_ratio_text, _ = _ratio_text(peak_high_ii_b, fm_buffer_kb)
        dram_row = cut_dram_row
        status = "boundary"
        reason = "concat dataflow decision selected cut-boundary; branch segment is not fused"
        resource_model = "branch_concat_cut_boundary"
        _, _, selected_policy_row = _resolve_overlap_policy(
            peak_low_b=peak_low_b,
            peak_high_b=peak_high_b,
            peak_low_ii_b=peak_low_ii_b,
            peak_high_ii_b=peak_high_ii_b,
            fm_buffer_kb=fm_buffer_kb,
            conditional=True,
            fallback_policy=DEFAULT_FALLBACK_POLICY,
            structural_ok=False,
            structural_reason=reason,
        )
    else:
        raise ValueError(f"Unsupported resolved concat mode: {resolved_concat_mode}")

    if branch_row is not None:
        base_peak_high_b = parse_int_or_none(branch_row.get("peak_high_B"))
        base_ii_reuse_b, _ = _branch_ii_reuse_buffer_b(branch_row, tile_h=tile_h, tile_w=tile_w)
        base_peak_high_ii_b = (
            None if base_peak_high_b is None or base_ii_reuse_b is None else base_peak_high_b + base_ii_reuse_b
        )
    else:
        base_peak_high_ii_b = None
    full_budget_ratio, _ = _ratio_text(full_peak_high_ii_b, fm_buffer_kb)
    dram_backed_budget_ratio, _ = _ratio_text(base_peak_high_ii_b, fm_buffer_kb)
    cut_budget_ratio, _ = _ratio_text(cut_peak_high_b, fm_buffer_kb)

    return {
        "file": json_path.name,
        "segment_id": candidate["segment_id"],
        "segment_type": candidate["segment_type"],
        "topology": candidate["topology"],
        "modules": candidate["modules"],
        "module_types": candidate["module_types"],
        "tile_h": tile_h,
        "tile_w": tile_w,
        "fm_buffer_kb": fm_buffer_kb if fm_buffer_kb is not None else "-",
        "bytes_act": bytes_act,
        "resource_model": resource_model,
        **boundary_policy_annotation(boundary_policy),
        "boundary_input_producers": ",".join(
            f"M{module_id}" for module_id in conservative_producers
        ) or "-",
        "requested_concat_mode": requested_concat_mode,
        "concat_mode": resolved_concat_mode,
        "concat_decision_reason": concat_decision_reason,
        "halo_method": HALO_METHOD_BRANCH,
        "module_halos": str(branch_values.get("consumer_halo", "-")),
        "module_strides": "-",
        "input_patch_wh": branch_values.get("concat_input_tile_wh", "-"),
        "input_patch_B": branch_values.get("concat_input_tile_B", "-"),
        "concat_input_tile_wh": branch_values.get("concat_input_tile_wh", "-"),
        "concat_input_tile_B": branch_values.get("concat_input_tile_B", "-"),
        "concat_materialized_tile_B": branch_values.get("concat_materialized_tile_B", "-"),
        "main_source": branch_values.get("main_source", "-"),
        "lateral_source": branch_values.get("lateral_source", "-"),
        "main_input_read_B_no_cache": "-" if main_input_read_b is None else main_input_read_b,
        "lateral_input_read_B_no_cache": "-" if lateral_input_read_b is None else lateral_input_read_b,
        "upsample_scale": branch_values.get("upsample_scale", "-"),
        "upsample_input_tile_wh": branch_values.get("upsample_input_tile_wh", "-"),
        "upsample_input_tile_B": branch_values.get("upsample_input_tile_B", "-"),
        "upsample_output_tile_B": branch_values.get("upsample_output_tile_B", "-"),
        "upsample_mapping": branch_values.get("upsample_mapping", "-"),
        "lateral_distance": branch_values.get("lateral_distance", "-"),
        "lateral_lifetime_model": (
            "full-onchip-retained-until-concat-consumption"
            if resolved_concat_mode == "full-on-chip"
            else "external-or-cut-boundary"
        ),
        "lateral_lifetime_buffer_B": (
            "-" if lateral_tile_b is None else lateral_tile_b
        ),
        "base_peak_high_B_before_lateral_lifetime": (
            "-" if parse_int_or_none(branch_values.get("peak_high_B")) is None
            else parse_int_or_none(branch_values.get("peak_high_B"))
        ),
        "base_peak_high_ii_B_before_lateral_lifetime": (
            "-" if base_peak_high_ii_b is None else base_peak_high_ii_b
        ),
        "intermediate_lower_B": branch_values.get("main_input_tile_B", "-"),
        "intermediate_upper_B": branch_values.get("concat_input_tile_B", "-"),
        "tmp_lower_B": branch_values.get("consumer_tmp_B", "-"),
        "tmp_upper_B": branch_values.get("consumer_tmp_B", "-"),
        "internal_extra_B": branch_values.get("upsample_input_tile_B", "-"),
        "output_buffer_B": branch_values.get("consumer_output_tile_B", "-"),
        "peak_low_B": "-" if peak_low_b is None else peak_low_b,
        "peak_high_B": "-" if peak_high_b is None else peak_high_b,
        "required_fm_buffer_low_kb": _required_kb(peak_low_b),
        "required_fm_buffer_high_kb": _required_kb(peak_high_b),
        "peak_low_budget_ratio": peak_low_ratio_text,
        "peak_high_budget_ratio": peak_high_ratio_text,
        "overlap_policy": OVERLAP_POLICY,
        "ii_reuse_buffer_B": "-" if ii_reuse_buffer_b is None else ii_reuse_buffer_b,
        "ii_reuse_buffer_note": ii_reuse_note,
        "peak_low_ii_B": "-" if peak_low_ii_b is None else peak_low_ii_b,
        "peak_high_ii_B": "-" if peak_high_ii_b is None else peak_high_ii_b,
        "required_fm_buffer_low_ii_kb": _required_kb(peak_low_ii_b),
        "required_fm_buffer_high_ii_kb": _required_kb(peak_high_ii_b),
        "peak_low_ii_budget_ratio": peak_low_ii_ratio_text,
        "peak_high_ii_budget_ratio": peak_high_ii_ratio_text,
        **selected_policy_row,
        **overlap_row,
        **dram_row,
        "full_onchip_peak_high_ii_B": "-" if full_peak_high_ii_b is None else full_peak_high_ii_b,
        "full_onchip_budget_ratio": full_budget_ratio,
        "full_onchip_fused_read_write_B": full_dram_row["fused_segment_read_write_B"],
        "full_onchip_saving_B": full_dram_row["estimated_dram_saving_B"],
        "full_onchip_saving_ratio": full_dram_row["estimated_dram_saving_ratio"],
        "dram_backed_peak_high_ii_B": "-" if base_peak_high_ii_b is None else base_peak_high_ii_b,
        "dram_backed_budget_ratio": dram_backed_budget_ratio,
        "dram_backed_fused_read_write_B": dram_backed_dram_row["fused_segment_read_write_B"],
        "dram_backed_saving_B": dram_backed_dram_row["estimated_dram_saving_B"],
        "dram_backed_saving_ratio": dram_backed_dram_row["estimated_dram_saving_ratio"],
        "cut_boundary_peak_high_B": "-" if cut_peak_high_b is None else cut_peak_high_b,
        "cut_boundary_budget_ratio": cut_budget_ratio,
        "tile_recommendation": _tile_recommendation(status, overlap_row["overlap_compensation_ratio"]),
        "status": status,
        "reason": reason,
    }


def _terminal_head_resource_row(
    candidate: dict,
    json_path: Path,
    module_items: dict[int, dict],
    baseline_act_by_module: dict[int, int],
    tile_h: int,
    tile_w: int,
    bytes_act: int,
    fm_buffer_kb: int | None,
    fallback_policy: str,
) -> dict:
    dump = load_json(json_path)
    head_ids = _module_ids_from_text(candidate["modules"])
    if len(head_ids) != 1:
        raise ValueError(f"Expected one terminal head module, got: {candidate['modules']}")

    detect_id = head_ids[0]
    detect_item = module_items[detect_id]
    source_ids = _module_ids_from_text(candidate.get("entry_sources", ""))
    input_shapes = detect_item.get("input_shape")
    if not isinstance(input_shapes, list):
        input_shapes = []

    scales = []
    for scale_index, input_shape in enumerate(input_shapes):
        scale = _detect_scale_resource(
            dump,
            detect_id=detect_id,
            scale_index=scale_index,
            input_shape=input_shape,
            tile_h=tile_h,
            tile_w=tile_w,
            bytes_act=bytes_act,
        )
        if scale:
            scales.append(scale)

    if len(source_ids) != len(scales):
        raise ValueError(
            f"Detect M{detect_id} has {len(source_ids)} explicit sources but "
            f"{len(scales)} modeled scale paths"
        )

    source_core_b = sum(scale["core_input_B"] for scale in scales)
    intermediate_lower_b = max((scale["intermediate_lower_B"] for scale in scales), default=0)
    intermediate_upper_b = max((scale["intermediate_upper_B"] for scale in scales), default=0)
    output_buffer_b = max((scale["output_buffer_B"] for scale in scales), default=0)
    input_patch_b = max((scale["core_input_B"] for scale in scales), default=0)
    peak_low_b = max((scale["peak_low_B"] for scale in scales), default=None)
    peak_high_b = source_core_b + intermediate_upper_b + output_buffer_b
    ii_reuse_buffer_b = max((scale["ii_reuse_B"] for scale in scales), default=0)
    peak_low_ii_b = None if peak_low_b is None else peak_low_b + ii_reuse_buffer_b
    peak_high_ii_b = peak_high_b + ii_reuse_buffer_b

    scale_reads = [
        _detect_scale_total_read_no_cache(scale, tile_h=tile_h, tile_w=tile_w, bytes_act=bytes_act)
        for scale in scales
    ]
    total_input_read_b = sum(value for value, _ in scale_reads)
    unique_input_b = sum(
        int(scale["full_w"]) * int(scale["full_h"]) * max(int(scale["c_in"]), 1) * bytes_act
        for scale in scales
    )
    overlap_extra_b = max(total_input_read_b - unique_input_b, 0)
    overlap_ratio = overlap_extra_b / unique_input_b if unique_input_b > 0 else None
    total_tiles = sum(count for _, count in scale_reads)

    raw_output_shapes = detect_raw_head_shapes(dump, detect_id)
    if not raw_output_shapes:
        raise ValueError(f"Could not reconstruct raw Detect-head outputs for M{detect_id}")
    fused_output_write_b = tensor_shapes_bytes(raw_output_shapes, bytes_act)
    baseline_layerwise_b = baseline_act_by_module.get(detect_id, 0)
    # H0 is a distinct terminal execution unit in the complete SALF
    # partition.  Its P3/P4/P5 producers therefore materialize their outputs
    # at the preceding unit boundaries, and H0 must read those tensors back.
    # Under the base homogeneous-II treatment, spatial overlap is retained
    # within the registered Detect dataflow, so each terminal source tensor is
    # charged once.  enumerate_strategy_configurations() adds the IC boundary
    # refetch term when a nonzero IC prefix is selected.
    dram_row = dram_saving_annotation(
        baseline_layerwise_read_write_b=baseline_layerwise_b,
        fused_input_read_b=unique_input_b,
        fused_output_write_b=fused_output_write_b,
    )
    dram_row["dram_model"] = (
        "materialized_multiscale_input_read_plus_raw_detect_head_output_"
        "before_decoder_nms"
    )

    status, reason, selected_policy_row = _resolve_overlap_policy(
        peak_low_b=peak_low_b,
        peak_high_b=peak_high_b,
        peak_low_ii_b=peak_low_ii_b,
        peak_high_ii_b=peak_high_ii_b,
        fm_buffer_kb=fm_buffer_kb,
        conditional=True,
        fallback_policy=fallback_policy,
    )
    if status == "conditional-fusion-capable" and selected_policy_row["selected_overlap_policy"] == "II":
        reason = (
            "II peak fits; raw Detect-head tensors form the SALF terminal output; "
            "pre-NMS decoder and NMS execute outside the terminal boundary"
        )

    peak_low_ratio_text, _ = _ratio_text(peak_low_b, fm_buffer_kb)
    peak_high_ratio_text, _ = _ratio_text(peak_high_b, fm_buffer_kb)
    peak_low_ii_ratio_text, _ = _ratio_text(peak_low_ii_b, fm_buffer_kb)
    peak_high_ii_ratio_text, _ = _ratio_text(peak_high_ii_b, fm_buffer_kb)
    overlap_ratio_text = "-" if overlap_ratio is None else f"{overlap_ratio:.6f}"

    scale_text = "+".join(
        f"{scale['scale']}:{scale['core_w']}x{scale['core_h']}+h{scale['halo']}"
        for scale in scales
    ) or "-"
    input_patch_text = "+".join(
        f"{scale['patch_w']}x{scale['patch_h']}"
        for scale in scales
    ) or "-"

    return {
        "file": json_path.name,
        "segment_id": candidate["segment_id"],
        "segment_type": candidate["segment_type"],
        "topology": candidate["topology"],
        "modules": candidate["modules"],
        "module_types": candidate["module_types"],
        "tile_h": tile_h,
        "tile_w": tile_w,
        "fm_buffer_kb": fm_buffer_kb if fm_buffer_kb is not None else "-",
        "bytes_act": bytes_act,
        "resource_model": "raw_detect_head_terminal",
        "terminal_source_modules": module_list(source_ids),
        "terminal_scale_names": "+".join(scale["scale"] for scale in scales),
        "terminal_scale_core_input_B": "+".join(
            str(scale["core_input_B"]) for scale in scales
        ),
        "terminal_concurrent_source_B": source_core_b,
        "terminal_active_scale_intermediate_upper_B": intermediate_upper_b,
        "terminal_active_scale_output_buffer_B": output_buffer_b,
        "terminal_lifetime_model": (
            "all-scale-source-cores-live-plus-one-active-scale-workspace"
        ),
        "terminal_execution_boundary": (
            "raw-head-tensors-before-dfl-decode-formatting-and-nms"
        ),
        "requested_concat_mode": "-",
        "concat_mode": "-",
        "concat_decision_reason": "-",
        "halo_method": "detect_head_branch_halo",
        "module_halos": scale_text,
        "module_strides": "per-scale",
        "input_patch_wh": input_patch_text,
        "input_patch_B": input_patch_b,
        **_empty_branch_fields(),
        "intermediate_lower_B": intermediate_lower_b,
        "intermediate_upper_B": intermediate_upper_b,
        "tmp_lower_B": intermediate_lower_b,
        "tmp_upper_B": intermediate_upper_b,
        "internal_extra_B": source_core_b,
        "output_buffer_B": output_buffer_b,
        "peak_low_B": "-" if peak_low_b is None else peak_low_b,
        "peak_high_B": peak_high_b,
        "required_fm_buffer_low_kb": _required_kb(peak_low_b),
        "required_fm_buffer_high_kb": _required_kb(peak_high_b),
        "peak_low_budget_ratio": peak_low_ratio_text,
        "peak_high_budget_ratio": peak_high_ratio_text,
        "overlap_policy": OVERLAP_POLICY,
        "ii_reuse_buffer_B": ii_reuse_buffer_b,
        "ii_reuse_buffer_note": "terminal_head_per_scale_halo_reuse",
        "peak_low_ii_B": "-" if peak_low_ii_b is None else peak_low_ii_b,
        "peak_high_ii_B": peak_high_ii_b,
        "required_fm_buffer_low_ii_kb": _required_kb(peak_low_ii_b),
        "required_fm_buffer_high_ii_kb": _required_kb(peak_high_ii_b),
        "peak_low_ii_budget_ratio": peak_low_ii_ratio_text,
        "peak_high_ii_budget_ratio": peak_high_ii_ratio_text,
        **selected_policy_row,
        "overlap_model": "terminal_head_per_scale_halo",
        "scan_order": "per-scale",
        "along_track_axis": "x",
        "across_track_axis": "y",
        "num_tiles_total": total_tiles,
        "total_input_read_B_no_cache": total_input_read_b,
        "unique_input_B": unique_input_b,
        "overlap_extra_B": overlap_extra_b,
        "overlap_compensation_ratio": overlap_ratio_text,
        **dram_row,
        "full_onchip_peak_high_ii_B": "-",
        "full_onchip_budget_ratio": "-",
        "full_onchip_fused_read_write_B": "-",
        "full_onchip_saving_B": "-",
        "full_onchip_saving_ratio": "-",
        "dram_backed_peak_high_ii_B": "-",
        "dram_backed_budget_ratio": "-",
        "dram_backed_fused_read_write_B": "-",
        "dram_backed_saving_B": "-",
        "dram_backed_saving_ratio": "-",
        "cut_boundary_peak_high_B": "-",
        "cut_boundary_budget_ratio": "-",
        "tile_recommendation": _tile_recommendation(status, overlap_ratio_text),
        "status": status,
        "reason": reason,
    }


def build_segment_resource_feasibility(
    json_path: str | Path,
    tile_h: int,
    tile_w: int,
    bytes_act: int,
    fm_buffer_kb: int | None,
    linear_mode: str,
    concat_mode: str = DEFAULT_CONCAT_MODE,
    fallback_policy: str = DEFAULT_FALLBACK_POLICY,
    boundary_policy: str = DEFAULT_BOUNDARY_POLICY,
    module_support: dict[str, dict] | None = None,
    structural_candidates: list[dict] | None = None,
) -> list[dict]:
    if fallback_policy not in FALLBACK_POLICIES:
        raise ValueError(f"Unsupported fallback policy: {fallback_policy}")
    if boundary_policy not in BOUNDARY_POLICIES:
        raise ValueError(f"Unsupported boundary policy: {boundary_policy}")

    json_path = Path(json_path)
    module_items = _module_shape_maps(json_path)
    module_rows = build_feasibility_checks(
        json_path,
        tile_h=tile_h,
        tile_w=tile_w,
        bytes_act=bytes_act,
        buffer_kb=fm_buffer_kb,
        max_buffer_frac=1.0,
    )
    rows_by_id = {int(row["module_id"][1:]): row for row in module_rows}
    baseline_act_by_module = _baseline_act_bytes_by_module(json_path, bytes_act=bytes_act)
    branch_rows_by_concat = _branch_resource_rows_by_concat(
        json_path,
        tile_h=tile_h,
        tile_w=tile_w,
        bytes_act=bytes_act,
        fm_buffer_kb=fm_buffer_kb,
    )
    candidates = (structural_candidates if structural_candidates is not None
                  else build_module_segment_candidates(
                      json_path, linear_mode=linear_mode, module_support=module_support))

    rows = []
    for candidate in candidates:
        if candidate['segment_type'] == 'neck-branch-partial':
            from salf.flat_op.partial_neck import build_partial_neck_configurations
            configurations = build_partial_neck_configurations(
                json_path, candidate, tile_h=tile_h, tile_w=tile_w,
                bytes_act=bytes_act, fm_buffer_kb=fm_buffer_kb,
                concat_mode=concat_mode, boundary_policy=boundary_policy)
            base = dict(configurations[0])
            base['partial_neck_strategy_rows'] = configurations
            rows.append(base)
        elif str(candidate["segment_type"]).startswith("linear-"):
            rows.append(
                _linear_resource_row(
                    candidate,
                    json_path=json_path,
                    module_items=module_items,
                    rows_by_id=rows_by_id,
                    baseline_act_by_module=baseline_act_by_module,
                    tile_h=tile_h,
                    tile_w=tile_w,
                    bytes_act=bytes_act,
                    fm_buffer_kb=fm_buffer_kb,
                    fallback_policy=fallback_policy,
                )
            )
        elif "branch" in str(candidate["segment_type"]):
            rows.append(
                _branch_resource_row(
                    candidate,
                    json_path=json_path,
                    module_items=module_items,
                    rows_by_id=rows_by_id,
                    baseline_act_by_module=baseline_act_by_module,
                    branch_rows_by_concat=branch_rows_by_concat,
                    tile_h=tile_h,
                    tile_w=tile_w,
                    bytes_act=bytes_act,
                    fm_buffer_kb=fm_buffer_kb,
                    concat_mode=concat_mode,
                    fallback_policy=fallback_policy,
                    boundary_policy=boundary_policy,
                )
            )
        elif candidate["segment_type"] == "terminal-head":
            rows.append(
                _terminal_head_resource_row(
                    candidate,
                    json_path=json_path,
                    module_items=module_items,
                    baseline_act_by_module=baseline_act_by_module,
                    tile_h=tile_h,
                    tile_w=tile_w,
                    bytes_act=bytes_act,
                    fm_buffer_kb=fm_buffer_kb,
                    fallback_policy=fallback_policy,
                )
            )
        else:
            raise ValueError(f"Unsupported candidate type: {candidate['segment_type']}")

    annotation = boundary_policy_annotation(boundary_policy)
    for row in rows:
        for key, value in annotation.items():
            row.setdefault(key, value)
        row.setdefault("boundary_input_producers", "-")
    return rows


def _execution_module_ids(row: dict) -> list[int]:
    """Mirror the Stage 3 execution-set rule without importing Stage 3."""

    from common.execution_ownership import explicit_execution_module_ids
    explicit = explicit_execution_module_ids(row)
    if explicit is not None:
        return explicit

    segment_type = str(row.get("segment_type", ""))
    topology = str(row.get("topology", ""))
    if segment_type == "terminal-head" or (
        "branch" not in segment_type and "+" not in topology
    ):
        return _module_ids_from_text(row.get("modules", ""))
    parts = [part.strip() for part in topology.split("->") if part.strip()]
    if not parts:
        return _module_ids_from_text(row.get("modules", ""))
    labels = [parts[0].split("+", 1)[0].strip(), *parts[1:]]
    result = []
    for label in labels:
        if re.fullmatch(r"M\d+", label):
            module_id = int(label[1:])
            if module_id not in result:
                result.append(module_id)
    return result or _module_ids_from_text(row.get("modules", ""))


def _policy_conv_ops(
    dump: dict,
    row: dict,
    *,
    tile_h: int,
    tile_w: int,
) -> list[dict]:
    module_ids = set(_execution_module_ids(row))
    result = []
    for layer in dump.get("layers", []):
        if not isinstance(layer, dict) or layer.get("module_type") != "Conv2d":
            continue
        path = str(layer.get("path", ""))
        match = re.match(r"model\.(\d+)(?:\.|$)", path)
        if match is None or int(match.group(1)) not in module_ids:
            continue
        # DFL belongs to the pre-NMS decoder, outside the raw-head boundary.
        if ".dfl" in path:
            continue
        attrs = layer.get("attributes") or {}
        output = _shape_chw(layer.get("output_shape"))
        if output is None:
            continue
        out_c, out_h, out_w = output
        kernel = attrs.get("kernel_size", [1, 1])
        if isinstance(kernel, int):
            kernel_h = kernel_w = int(kernel)
        else:
            kernel_h = int(kernel[0])
            kernel_w = int(kernel[1] if len(kernel) > 1 else kernel[0])
        in_c = int(attrs.get("in_channels", 0))
        groups = max(int(attrs.get("groups", 1)), 1)
        k_raw = (in_c // groups) * kernel_h * kernel_w
        base_macs = out_h * out_w * out_c * k_raw
        across_boundaries = max(math.ceil(out_w / tile_w) - 1, 0)
        # IC recomputes the across-track stripe. This per-operation estimate
        # charges the output positions induced by K_w-1 at each x boundary.
        recompute_positions = min(
            across_boundaries * max(kernel_w - 1, 0) * out_h,
            out_h * out_w,
        )
        result.append(
            {
                "path": path,
                "base_macs": base_macs,
                "ic_recompute_macs": recompute_positions * out_c * k_raw,
            }
        )
    return result


def enumerate_strategy_configurations(
    json_path: str | Path,
    rows: list[dict],
) -> list[dict]:
    """Expand segment rows into IC, II, and IC-prefix/II-tail configs.

    A configuration is identified by ``q=(s,T,p)``.  For a segment with
    ``L`` policy-bearing convolution operations, ``d_ic`` spans ``0..L``:
    zero is homogeneous II, ``L`` is homogeneous IC, and intermediate values
    are the complete IC-prefix/II-tail family.  The existing Stage 2 endpoint
    estimates provide the IC and II buffer bounds.  Hybrid bounds retain the
    fraction of the II reuse buffer associated with the II tail; this is an
    explicit conservative prefix model, not an II-to-IC fallback decision.
    """

    dump = load_json(Path(json_path))
    expanded = []
    for row in rows:
        if 'partial_neck_strategy_rows' in row:
            base = {k: v for k, v in row.items() if k != 'partial_neck_strategy_rows'}
            for configuration in row['partial_neck_strategy_rows']:
                expanded.append(dict(base, **configuration))
            continue
        if row.get('strategy_preexpanded') == 'module-partial-neck-v1':
            expanded.append(dict(row))
            continue
        ops = _policy_conv_ops(
            dump,
            row,
            tile_h=int(row.get("tile_h", 1)),
            tile_w=int(row.get("tile_w", 1)),
        )
        op_ids = [op["path"] for op in ops]
        layer_count = len(ops)
        trace = trace_yolo_strategy_depths(
            dump,
            op_ids,
            tile_h=int(row.get("tile_h", 1)),
            tile_w=int(row.get("tile_w", 1)),
            bytes_act=int(row.get("bytes_act", 1)),
        )
        traces_by_depth = {
            int(item["d_ic"]): item for item in trace["configurations"]
        }
        trace_ic_peak = traces_by_depth.get(layer_count, {}).get("peak_live_B", 0)
        depths = range(layer_count + 1) if layer_count else range(1)
        base_low = parse_int_or_none(row.get("peak_low_B"))
        base_high = parse_int_or_none(row.get("peak_high_B"))
        ii_reuse = parse_int_or_none(row.get("ii_reuse_buffer_B"))
        fm_buffer_kb = parse_int_or_none(row.get("fm_buffer_kb"))
        conditional = "branch" in str(row.get("segment_type", "")) or row.get("segment_type") == "terminal-head"
        structural_ok = str(row.get("status", "")) != "structural-boundary"

        for d_ic in depths:
            if layer_count == 0 or d_ic == 0:
                policy = "II"
                pattern = "II"
            elif d_ic == layer_count:
                policy = "IC"
                pattern = "IC"
            else:
                policy = "IC_PREFIX_II"
                pattern = f"IC^{d_ic}+II^{layer_count - d_ic}"

            depth_trace = traces_by_depth[d_ic]
            trace_peak = int(depth_trace["peak_live_B"])
            trace_buffer_delta = max(trace_peak - int(trace_ic_peak), 0)
            if base_low is None or base_high is None:
                selected_low = selected_high = None
            else:
                selected_low = base_low + trace_buffer_delta
                selected_high = base_high + trace_buffer_delta

            status, reason = _status_and_reason(
                selected_low,
                selected_high,
                fm_buffer_kb,
                conditional=conditional,
                structural_ok=structural_ok,
                structural_reason=str(row.get("reason", "")),
                policy_label=pattern,
            )
            low_ratio, _ = _ratio_text(selected_low, fm_buffer_kb)
            high_ratio, _ = _ratio_text(selected_high, fm_buffer_kb)
            config = dict(row)
            base_macs = int(depth_trace["base_macs"])
            recompute_extra_macs = int(depth_trace["recompute_extra_macs"])
            base_activation_ema = parse_int_or_none(
                row.get("fused_segment_read_write_B")
            )
            boundary_input_extra_b = int(
                depth_trace.get("boundary_input_extra_B", 0)
            )
            if (
                row.get("boundary_policy") == CONSERVATIVE_DRAM
                and d_ic > 0
            ):
                main_no_cache = parse_int_or_none(
                    row.get("main_input_read_B_no_cache")
                )
                lateral_no_cache = parse_int_or_none(
                    row.get("lateral_input_read_B_no_cache")
                )
                unique_boundary_read = parse_int_or_none(
                    row.get("fused_input_read_B_no_cache")
                )
                if None not in (
                    main_no_cache,
                    lateral_no_cache,
                    unique_boundary_read,
                ):
                    boundary_input_extra_b = max(
                        boundary_input_extra_b,
                        main_no_cache
                        + lateral_no_cache
                        - unique_boundary_read,
                        0,
                    )
            trace_activation_ema = (
                None
                if base_activation_ema is None
                else base_activation_ema
                + boundary_input_extra_b
            )
            baseline_activation_ema = parse_int_or_none(
                row.get("baseline_layerwise_read_write_B")
            )
            trace_saving = (
                None
                if baseline_activation_ema is None or trace_activation_ema is None
                else baseline_activation_ema - trace_activation_ema
            )
            trace_saving_ratio = (
                None
                if trace_saving is None or not baseline_activation_ema
                else trace_saving / baseline_activation_ema
            )
            suffix = policy if policy != "IC_PREFIX_II" else f"HYBRID-dIC{d_ic}"
            config.update(
                {
                    "configuration_id": (
                        f"{row.get('segment_id')}|T{row.get('tile_h')}x{row.get('tile_w')}|{suffix}"
                    ),
                    "overlap_policy": policy,
                    "overlap_pattern": pattern,
                    "d_ic": d_ic,
                    "policy_layer_count": layer_count,
                    "policy_assignment": ";".join(
                        f"{op_id}:{'IC' if index < d_ic else 'II'}"
                        for index, op_id in enumerate(op_ids)
                    ) or "-",
                    "strategy_buffer_model": trace["trace_model"],
                    "base_macs": base_macs,
                    "recompute_extra_macs": recompute_extra_macs,
                    "effective_macs": int(depth_trace["effective_macs"]),
                    "strategy_compute_model": trace["trace_model"],
                    "trace_peak_live_B": trace_peak,
                    "trace_compute_cycles": int(depth_trace["compute_cycles"]),
                    "trace_activation_ema_B": (
                        "-" if trace_activation_ema is None else trace_activation_ema
                    ),
                    "trace_activation_ema_model": (
                        "conservative_cross_unit_dram_plus_ic_refetch"
                        if row.get("boundary_policy") == CONSERVATIVE_DRAM
                        else "stage2_boundary_traffic_plus_trace_ic_input_refetch"
                    ),
                    "fused_segment_read_write_B": (
                        row.get("fused_segment_read_write_B", "-")
                        if trace_activation_ema is None
                        else trace_activation_ema
                    ),
                    "estimated_dram_saving_B": (
                        row.get("estimated_dram_saving_B", "-")
                        if trace_saving is None
                        else trace_saving
                    ),
                    "estimated_dram_saving_ratio": (
                        row.get("estimated_dram_saving_ratio", "-")
                        if trace_saving_ratio is None
                        else f"{trace_saving_ratio:.6f}"
                    ),
                    "trace_tile_event_count": int(trace["tile_event_count"]),
                    "trace_mac_count": (
                        int(trace["conv_engine"]["clusters"])
                        * int(trace["conv_engine"]["sa_rows"])
                        * int(trace["conv_engine"]["sa_cols"])
                    ),
                    "fallback_policy": "none",
                    "fallback_applied": "no",
                    "selected_overlap_policy": policy,
                    "selected_peak_low_B": "-" if selected_low is None else selected_low,
                    "selected_peak_high_B": "-" if selected_high is None else selected_high,
                    "required_fm_buffer_low_selected_kb": _required_kb(selected_low),
                    "required_fm_buffer_high_selected_kb": _required_kb(selected_high),
                    "selected_peak_low_budget_ratio": low_ratio,
                    "selected_peak_high_budget_ratio": high_ratio,
                    "status": status,
                    "reason": reason,
                }
            )
            expanded.append(config)
    return expanded


def write_csv(path: str | Path, rows: list[dict]):
    write_csv_rows(path, rows, CSV_FIELDS)


def print_summary(rows: list[dict]):
    status_counts = Counter(row["status"] for row in rows)
    type_counts = Counter(row["segment_type"] for row in rows)
    print(f"Rows: {len(rows)}")
    if status_counts:
        print("Statuses: " + ", ".join(f"{key}={value}" for key, value in sorted(status_counts.items())))
    if type_counts:
        print("Segment types: " + ", ".join(f"{key}={value}" for key, value in sorted(type_counts.items())))


def print_table(rows: list[dict], include_file: bool):
    fields = [
        "segment_id",
        "segment_type",
        "topology",
        "tile_h",
        "tile_w",
        "fm_buffer_kb",
        "input_patch_wh",
        "concat_mode",
        "selected_overlap_policy",
        "fallback_applied",
        "ii_reuse_buffer_B",
        "selected_peak_low_budget_ratio",
        "selected_peak_high_budget_ratio",
        "required_fm_buffer_high_selected_kb",
        "overlap_compensation_ratio",
        "tile_recommendation",
        "status",
        "reason",
    ]
    if include_file:
        fields = ["file", *fields]

    headers = {
        "file": "file",
        "segment_id": "Segment",
        "segment_type": "Type",
        "topology": "Topology",
        "tile_h": "Tile H",
        "tile_w": "Tile W",
        "fm_buffer_kb": "FM KB",
        "input_patch_wh": "Input/concat WH",
        "concat_mode": "Concat mode",
        "selected_overlap_policy": "Policy",
        "fallback_applied": "Fallback",
        "ii_reuse_buffer_B": "II reuse B",
        "selected_peak_low_budget_ratio": "Peak sel low/B",
        "selected_peak_high_budget_ratio": "Peak sel high/B",
        "required_fm_buffer_high_selected_kb": "Req sel high KB",
        "overlap_compensation_ratio": "Overlap",
        "tile_recommendation": "Tile rec",
        "status": "Status",
        "reason": "Reason",
    }
    print_aligned_table(
        rows,
        fields,
        headers,
        right_align={
            "tile_h",
            "tile_w",
            "fm_buffer_kb",
            "ii_reuse_buffer_B",
            "selected_peak_low_budget_ratio",
            "selected_peak_high_budget_ratio",
            "required_fm_buffer_high_selected_kb",
            "overlap_compensation_ratio",
        },
    )


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Stage 2 YOLO module-level candidate segments under output tile and FM buffer budget."
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=str(DEFAULT_PROFILE_JSON),
        help="JSON file or directory of JSON dumps. Default: 1920x1080 YOLOv8n JSON",
    )
    parser.add_argument(
        "--strategy-mode",
        choices=("enumerate", "selected"),
        default="enumerate",
        help=(
            "enumerate emits IC, II, and every IC-prefix/II-tail configuration; "
            "selected preserves the legacy II/fallback row."
        ),
    )
    parser.add_argument("--tile-h", type=int, default=32, help="Output tile height.")
    parser.add_argument("--tile-w", type=int, default=32, help="Output tile width.")
    parser.add_argument("--bytes-act", type=int, default=1, help="Activation bytes per element.")
    parser.add_argument("--fm-buffer-kb", type=int, default=1024, help="Feature-map buffer budget in KiB.")
    parser.add_argument(
        "--linear-mode",
        choices=("maximal", "pairs", "all"),
        default="maximal",
        help="Linear candidate mode passed to yolo_module_segment_candidates.py.",
    )
    parser.add_argument(
        "--concat-mode",
        choices=CONCAT_MODES,
        default=DEFAULT_CONCAT_MODE,
        help="Top-level Concat implementation model for branch segments.",
    )
    parser.add_argument(
        "--fallback-policy",
        choices=FALLBACK_POLICIES,
        default=DEFAULT_FALLBACK_POLICY,
        help="Overlap fallback policy. ii-to-ic keeps II as first choice and tries IC when II exceeds FM buffer.",
    )
    parser.add_argument(
        "--boundary-policy",
        choices=BOUNDARY_POLICIES,
        default=DEFAULT_BOUNDARY_POLICY,
        help="Execution-unit boundary materialization contract.",
    )
    parser.add_argument("--csv", default=None, help="Optional output CSV path.")
    args = parser.parse_args()

    json_paths = json_files(Path(args.path))
    rows = []
    for json_path in json_paths:
        profile_rows = build_segment_resource_feasibility(
                json_path,
                tile_h=args.tile_h,
                tile_w=args.tile_w,
                bytes_act=args.bytes_act,
                fm_buffer_kb=args.fm_buffer_kb,
                linear_mode=args.linear_mode,
                concat_mode=args.concat_mode,
                fallback_policy=args.fallback_policy,
                boundary_policy=args.boundary_policy,
            )
        rows.extend(
            enumerate_strategy_configurations(json_path, profile_rows)
            if args.strategy_mode == "enumerate"
            else profile_rows
        )

    print(
        f"tile={args.tile_w}x{args.tile_h} bytes_act={args.bytes_act} "
        f"fm_buffer_kb={args.fm_buffer_kb} linear_mode={args.linear_mode} "
        f"concat_mode={args.concat_mode} fallback_policy={args.fallback_policy}"
        f" boundary_policy={args.boundary_policy}"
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
