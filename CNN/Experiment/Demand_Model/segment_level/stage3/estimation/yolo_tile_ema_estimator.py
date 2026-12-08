from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any


DEMAND_MODEL_DIR = Path(__file__).resolve().parents[3]
MODEL_LEVEL_DIR = DEMAND_MODEL_DIR / "model_level"
SEGMENT_LEVEL_DIR = DEMAND_MODEL_DIR / "segment_level"
for import_dir in (DEMAND_MODEL_DIR, MODEL_LEVEL_DIR, SEGMENT_LEVEL_DIR):
    if str(import_dir) not in sys.path:
        sys.path.insert(0, str(import_dir))

from common.yolo_profile_utils import (  # noqa: E402
    detect_raw_head_shapes,
    load_json,
    parsed_rows_by_module,
    top_level_modules,
)
from hardware_level.cycle_model.common.data_types import LayerTransform  # noqa: E402
from hardware_level.cycle_model.schedule.module_nofuse_pipeline_model import (  # noqa: E402
    build_standalone_module_schedule,
    first_shape,
)
from hardware_level.cycle_model.schedule.tile_schedule import (  # noqa: E402
    build_linear_segment_tile_schedule,
)
from model_level.selection.yolo_module_nofuse_tile_search import (  # noqa: E402
    DEFAULT_TILE_SPECS,
    collect_detail_rows,
    selection_rank,
)
from stage3.core.performance_utils import (  # noqa: E402
    execution_module_ids_from_stage2_row,
    fps,
    module_ids_from_text,
    module_list,
    ms,
    real_time_pass,
    roofline_time_s,
)


CYCLE_MODEL_DIR = DEMAND_MODEL_DIR / "hardware_level" / "cycle_model"
DEFAULT_CYCLE_OUTPUT_DIR = CYCLE_MODEL_DIR / "outputs"
DEFAULT_CYCLE_SPEC_DIR = CYCLE_MODEL_DIR / "specs"


def _normalize_topology(value: Any) -> str:
    return re.sub(r"\s+", "", str(value or ""))


def _spec_tile(spec: dict[str, Any]) -> tuple[int, int]:
    if "output_tile" in spec:
        tile_h, tile_w = spec["output_tile"]
        return int(tile_h), int(tile_w)
    return int(spec["output_tile_h"]), int(spec["output_tile_w"])


def _cycle_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    if "refined_rows" in payload:
        return list(payload["refined_rows"])
    return [tile["refined"] for tile in payload.get("tiles", [])]


def load_cycle_trace_registry(
    *,
    tile_h: int,
    tile_w: int,
    cycle_output_dir: Path = DEFAULT_CYCLE_OUTPUT_DIR,
) -> list[dict[str, Any]]:
    """Load pre-generated cycle traces matching the requested output tile."""

    registry = []
    pattern = f"yolov8n_s*_{tile_h}x{tile_w}_latency.json"
    for path in sorted(Path(cycle_output_dir).glob(pattern)):
        payload = load_json(path)
        spec = payload.get("spec", {})
        if not spec or _spec_tile(spec) != (tile_h, tile_w):
            continue
        registry.append(
            {
                "path": path,
                "payload": payload,
                "spec": spec,
                "rows": _cycle_rows(payload),
                "segment_id": str(spec.get("segment_id", "")),
                "topology": _normalize_topology(spec.get("topology", "")),
                "bytes_per_element": int(spec.get("bytes_per_element", 1)),
            }
        )
    return registry


def _matching_cycle_trace(
    registry: list[dict[str, Any]],
    *,
    topology: str | None = None,
    module_id: int | None = None,
    terminal_head: bool = False,
) -> dict[str, Any] | None:
    if terminal_head or module_id == 22:
        for trace in registry:
            if trace["segment_id"] == "S8":
                return trace

    normalized = _normalize_topology(topology)
    if normalized:
        for trace in registry:
            if trace["topology"] == normalized:
                return trace

    if module_id is not None:
        expected = f"M{module_id}"
        for trace in registry:
            if trace["topology"] == expected:
                return trace
    return None


def _value(row: Any, field: str, default: Any = None) -> Any:
    if isinstance(row, dict):
        return row.get(field, default)
    return getattr(row, field, default)


def _build_tile_trace(
    rows: list[Any],
    *,
    bytes_scale: float = 1.0,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    tile_trace = []
    total_input_b = 0
    total_output_b = 0

    for index, row in enumerate(rows):
        full_input_b = int(round(int(_value(row, "input_bytes", 0)) * bytes_scale))
        new_input_b = int(round(int(_value(row, "new_input_bytes", full_input_b)) * bytes_scale))
        reuse_b = int(round(int(_value(row, "reuse_bytes", 0)) * bytes_scale))
        output_b = _value(row, "segment_output_bytes")
        if output_b is None:
            output_b = _value(row, "output_bytes", 0)
        output_b = int(round(int(output_b) * bytes_scale))

        # The first tile has no predecessor in the II reuse schedule. Later
        # tiles fetch only the region not retained from earlier tile inputs.
        input_read_b = full_input_b if index == 0 else new_input_b
        activation_ema_b = input_read_b + output_b
        total_input_b += input_read_b
        total_output_b += output_b

        tile = {
                "tile_id": int(_value(row, "tile_id", index)),
                "grid_y": int(_value(row, "grid_y", 0)),
                "grid_x": int(_value(row, "grid_x", 0)),
                "scale_name": str(_value(row, "scale_name", "")),
                "category": str(_value(row, "category", "")),
                "full_input_bytes": full_input_b,
                "new_input_bytes": new_input_b,
                "reuse_bytes": reuse_b,
                "input_read_bytes": input_read_b,
                "output_write_bytes": output_b,
                "activation_ema_bytes": activation_ema_b,
            }
        for region_field in (
            "output_region",
            "input_region",
            "deep_input_region",
            "main_input_region",
            "lateral_input_region",
        ):
            value = _value(row, region_field)
            if value is None:
                continue
            tile[region_field] = value.to_dict() if hasattr(value, "to_dict") else dict(value)
        if _value(row, "source_module_id") is not None:
            tile["source_module_id"] = int(_value(row, "source_module_id"))
        if _value(row, "analytical_compute_cycles") is not None:
            tile["analytical_compute_cycles"] = int(
                _value(row, "analytical_compute_cycles")
            )
        for key in ('accounted_base_macs','accounted_recompute_macs','accounted_effective_macs'):
            if _value(row,key) is not None:
                tile[key]=int(_value(row,key))
        tile_trace.append(tile)

    return tile_trace, {
        "tile_count": len(tile_trace),
        "input_read_bytes": total_input_b,
        "output_write_bytes": total_output_b,
        "activation_ema_bytes": total_input_b + total_output_b,
    }


def _parse_int_chain(value: Any, *, expected: int, field: str) -> list[int]:
    tokens = [token.strip() for token in str(value or "").split("->") if token.strip()]
    if len(tokens) != expected:
        raise ValueError(
            f"Expected {expected} values in {field}, got {len(tokens)}: {value}"
        )
    return [int(token) for token in tokens]


def _generic_linear_schedule(
    stage2_row: dict[str, Any],
    *,
    modules_by_id: dict[int, dict[str, Any]],
    tile_h: int,
    tile_w: int,
    bytes_act: int,
) -> list[Any]:
    module_ids = execution_module_ids_from_stage2_row(stage2_row)
    halos = _parse_int_chain(
        stage2_row.get("module_halos"),
        expected=len(module_ids),
        field="module_halos",
    )
    strides = _parse_int_chain(
        stage2_row.get("module_strides"),
        expected=len(module_ids),
        field="module_strides",
    )

    transforms = []
    for module_id, halo, stride in zip(module_ids, halos, strides):
        item = modules_by_id[module_id]
        input_shape = first_shape(item.get("input_shape"))
        output_shape = first_shape(item.get("output_shape"))
        if input_shape is None or output_shape is None:
            raise ValueError(f"M{module_id} does not have a spatial input/output shape")
        input_c, input_h, input_w = input_shape
        output_c, output_h, output_w = output_shape
        kernel = 2 * halo + 1
        transforms.append(
            LayerTransform(
                module_id=module_id,
                module_type=str(item.get("module_type", "Unknown")),
                input_c=input_c,
                input_h=input_h,
                input_w=input_w,
                output_c=output_c,
                output_h=output_h,
                output_w=output_w,
                kernel_h=kernel,
                kernel_w=kernel,
                stride_h=stride,
                stride_w=stride,
                padding_h=halo,
                padding_w=halo,
            )
        )

    return build_linear_segment_tile_schedule(
        transforms,
        tile_h=tile_h,
        tile_w=tile_w,
        bytes_per_element=bytes_act,
    )


def _allocate_exact(total: int, weights: list[int]) -> list[int]:
    """Distribute an aggregate count without changing its exact total."""
    if total < 0 or not weights or any(weight < 0 for weight in weights):
        raise ValueError("invalid analytical tile allocation")
    weight_sum = sum(weights)
    if weight_sum <= 0:
        result = [0] * len(weights)
        result[-1] = total
        return result
    result = [total * weight // weight_sum for weight in weights]
    for index in range(total - sum(result)):
        result[index % len(result)] += 1
    return result


def _rect(y0: int, x0: int, y1: int, x1: int) -> dict[str, int]:
    return {"y0": y0, "x0": x0, "y1": y1, "x1": x1}


def _shape_general_dataflow_schedule(
    stage2_row: dict[str, Any],
    *,
    profile: dict[str, Any],
    modules_by_id: dict[int, dict[str, Any]],
    tile_h: int,
    tile_w: int,
    bytes_act: int,
) -> list[dict[str, Any]]:
    """Lower a non-linear Stage-3 unit into analytical rectangular tile rows.

    Stage 3 remains the numerical source for aggregate activation traffic and
    compute cycles.  This lowering only distributes those exact totals over
    coordinate-bearing tiles so Stage 4 can replay dependencies and resource
    contention for any global ``(T_h,T_w)``.
    """
    execution_modules = execution_module_ids_from_stage2_row(stage2_row)
    if not execution_modules:
        raise ValueError("dataflow schedule has no execution modules")
    segment_type = str(stage2_row.get("segment_type", ""))
    if segment_type == 'terminal-head' and stage2_row.get('terminal_region_model'):
        from salf.detect_execution import CONTRACT
        if stage2_row['terminal_region_model'] != CONTRACT:
            raise ValueError('Unknown raw Detect region contract')
        return json.loads(stage2_row['terminal_region_tiles_json'])
    total_activation = int(stage2_row.get("trace_activation_ema_B", 0) or 0)
    output_value = stage2_row.get("fused_output_write_B", 0)
    if str(output_value).strip() in {"", "-"}:
        final_shape = first_shape(
            modules_by_id[execution_modules[-1]].get("output_shape")
        )
        if final_shape is None:
            raise ValueError("dataflow unit lacks an output size for Stage-4 lowering")
        total_output = math.prod(final_shape) * bytes_act
    else:
        total_output = int(output_value or 0)
    total_input = max(total_activation - total_output, 0)
    total_compute = int(stage2_row.get("trace_compute_cycles", 0) or 0)
    rows = []

    if segment_type == "terminal-head":
        from salf.compute_trace.yolo_strategy import trace_yolo_strategy_depths

        detect_id = execution_modules[-1]
        op_ids = [str(layer["path"]) for layer in profile.get("layers", [])
                  if layer.get("module_type") == "Conv2d"
                  and str(layer.get("path", "")).startswith(f"model.{detect_id}.")
                  and ".dfl" not in str(layer["path"])]
        trace = trace_yolo_strategy_depths(
            profile, op_ids, tile_h=tile_h, tile_w=tile_w,
            bytes_act=bytes_act, include_events=True)
        depth = int(stage2_row.get("d_ic", 0) or 0)
        cycles_by_tile = {}
        first_scale = None
        for index, operation in enumerate(trace["operations"]):
            match = re.fullmatch(rf"model\.{detect_id}\.cv[23]\.(\d+)\..+", operation["op_id"])
            if match is None:
                raise ValueError("Unregistered Detect branch mapping")
            scale = int(match.group(1))
            if first_scale is None:
                first_scale = scale
            for event in operation["events"]:
                key = (scale, event["grid_y"], event["grid_x"])
                cycles_by_tile[key] = cycles_by_tile.get(key, 0) + int(
                    event["ic_cycles" if index < depth else "ii_cycles"])
        if sum(cycles_by_tile.values()) != total_compute:
            raise ValueError("Detect operation cycles disagree with admitted total")
        source_ids = [
            int(value.removeprefix("M"))
            for value in str(stage2_row.get("terminal_source_modules", "")).split(",")
            if value.strip()
        ]
        raw_shapes = detect_raw_head_shapes(profile, detect_id)
        if len(source_ids) != len(raw_shapes):
            raise ValueError("Detect analytical lowering cannot match scales to sources")
        for scale_index, (shape, source_id) in enumerate(zip(raw_shapes, source_ids)):
            _, channels, full_h, full_w = map(int, shape)
            source_shape = first_shape(modules_by_id[source_id].get("output_shape"))
            if source_shape is None:
                raise ValueError(f"M{source_id} lacks a Detect source shape")
            source_c, source_h, source_w = source_shape
            for grid_y, y0 in enumerate(range(0, full_h, tile_h)):
                for grid_x, x0 in enumerate(range(0, full_w, tile_w)):
                    y1, x1 = min(y0 + tile_h, full_h), min(x0 + tile_w, full_w)
                    required = _rect(
                        max(0, y0 - 2),
                        max(0, x0 - 2),
                        min(source_h, y1 + 2),
                        min(source_w, x1 + 2),
                    )
                    rows.append(
                        {
                            "grid_y": grid_y,
                            "grid_x": grid_x,
                            "scale_name": f"P{scale_index + 3}",
                            "source_module_id": source_id,
                            "output_region": _rect(y0, x0, y1, x1),
                            "input_region": required,
                            "weight": (y1 - y0) * (x1 - x0) * channels,
                            "raw_input_bytes": (y1 - y0) * (x1 - x0) * source_c * bytes_act,
                            "raw_compute_cycles": cycles_by_tile[(scale_index, grid_y, grid_x)],
                        }
                    )
    else:
        final = modules_by_id[execution_modules[-1]]
        output_shape = first_shape(final.get("output_shape"))
        if output_shape is None:
            raise ValueError("dataflow unit lacks one spatial output shape")
        channels, full_h, full_w = output_shape
        halo_text = str(stage2_row.get("module_halos", "0")).split("->")[-1]
        try:
            halo = max(int(halo_text), 0)
        except ValueError:
            halo = 0
        for grid_y, y0 in enumerate(range(0, full_h, tile_h)):
            for grid_x, x0 in enumerate(range(0, full_w, tile_w)):
                y1, x1 = min(y0 + tile_h, full_h), min(x0 + tile_w, full_w)
                rows.append(
                    {
                        "grid_y": grid_y,
                        "grid_x": grid_x,
                        "output_region": _rect(y0, x0, y1, x1),
                        "input_region": _rect(
                            max(0, y0 - halo),
                            max(0, x0 - halo),
                            min(full_h, y1 + halo),
                            min(full_w, x1 + halo),
                        ),
                        "weight": (y1 - y0) * (x1 - x0) * channels,
                    }
                )

    weights = [int(row.pop("weight")) for row in rows]
    input_values = _allocate_exact(total_input, weights)
    output_values = _allocate_exact(total_output, weights)
    compute_values = _allocate_exact(total_compute, weights)
    if segment_type == "terminal-head":
        input_values = [row.pop("raw_input_bytes") for row in rows]
        compute_values = [row.pop("raw_compute_cycles") for row in rows]
        extra_input = total_input - sum(input_values)
        if extra_input < 0 or (depth == 0 and extra_input != 0):
            raise ValueError("Detect source traffic disagrees with raw source shapes")
        if extra_input:
            # Stage 2's registered IC boundary-refetch term belongs to the
            # first policy operation, not all three scales by output area.
            indices = [i for i, row in enumerate(rows)
                       if row["scale_name"] == f"P{first_scale + 3}"]
            extra_values = _allocate_exact(extra_input, [weights[i] for i in indices])
            for i, extra in zip(indices, extra_values):
                input_values[i] += extra
    for tile_id, (row, input_b, output_b, compute_cycles) in enumerate(
        zip(rows, input_values, output_values, compute_values)
    ):
        row.update(
            {
                "tile_id": tile_id,
                "input_bytes": input_b,
                "new_input_bytes": input_b,
                "reuse_bytes": 0,
                "segment_output_bytes": output_b,
                "analytical_compute_cycles": compute_cycles,
            }
        )
    return rows


def _detect_spec_path(
    *,
    tile_h: int,
    tile_w: int,
    cycle_spec_dir: Path,
) -> Path:
    path = Path(cycle_spec_dir) / f"yolov8n_s8_{tile_h}x{tile_w}_1536kb.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Detect tile schedule spec not found for {tile_h}x{tile_w}: {path}"
        )
    return path


def _max_fit_detect_spec(
    *,
    fm_buffer_kb: int,
    cycle_spec_dir: Path,
) -> tuple[Path, int, int]:
    candidates = []
    pattern = f"yolov8n_s8_*x*_{fm_buffer_kb}kb.json"
    for path in Path(cycle_spec_dir).glob(pattern):
        spec = load_json(path)
        tile_h, tile_w = _spec_tile(spec)
        candidates.append((tile_h * tile_w, tile_h, tile_w, path))
    if not candidates:
        raise FileNotFoundError(
            "No Detect schedule spec found for FM buffer budget "
            f"{fm_buffer_kb} KiB in {cycle_spec_dir}"
        )
    _, tile_h, tile_w, path = max(candidates)
    return path, tile_h, tile_w


def _max_fit_module_tiles(
    *,
    profile_json: Path,
    fm_buffer_kb: int,
    bytes_act: int,
    tile_specs: list[tuple[int, int]] | None,
) -> dict[int, dict[str, Any]]:
    detail_rows = collect_detail_rows(
        json_path=profile_json,
        tile_specs=list(tile_specs or DEFAULT_TILE_SPECS),
        bytes_act=bytes_act,
        fm_buffer_kb=fm_buffer_kb,
    )
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in detail_rows:
        module_id = int(str(row["module_id"]).removeprefix("M"))
        grouped.setdefault(module_id, []).append(row)

    selected = {}
    for module_id, rows in grouped.items():
        feasible = [row for row in rows if row.get("fit") == "yes"]
        if feasible:
            selected[module_id] = min(feasible, key=selection_rank)
            continue
        special = [row for row in rows if row.get("fit") == "special"]
        if special:
            selected[module_id] = special[0]
            continue
        raise ValueError(
            f"No standalone tile for M{module_id} fits {fm_buffer_kb} KiB"
        )
    return selected


def _unit_result(
    *,
    unit_id: str,
    unit_type: str,
    source: str,
    modules: list[int],
    execution_modules: list[int],
    topology: str,
    rows: list[Any],
    bytes_scale: float = 1.0,
    cycle_segment_id: str = "",
    cycle_trace_path: str = "",
    stage2_activation_ema_b: int | None = None,
) -> dict[str, Any]:
    tile_trace, totals = _build_tile_trace(rows, bytes_scale=bytes_scale)
    result = {
        "unit_id": unit_id,
        "unit_type": unit_type,
        "source": source,
        "topology": topology,
        "modules": module_list(modules),
        "execution_modules": module_list(execution_modules),
        "cycle_segment_id": cycle_segment_id,
        "cycle_trace_path": cycle_trace_path,
        **totals,
        "tile_trace": tile_trace,
    }
    if stage2_activation_ema_b is not None:
        result["stage2_activation_ema_bytes"] = int(stage2_activation_ema_b)
        result["tile_minus_stage2_activation_ema_bytes"] = (
            totals["activation_ema_bytes"] - int(stage2_activation_ema_b)
        )
    return result


def estimate_configuration_tile_ema(
    selected_stage2_rows: list[dict[str, Any]],
    *,
    profile_json: Path,
    tile_h: int,
    tile_w: int,
    bytes_act: int = 1,
    cycle_output_dir: Path = DEFAULT_CYCLE_OUTPUT_DIR,
    cycle_spec_dir: Path = DEFAULT_CYCLE_SPEC_DIR,
    allow_precomputed_cycle_traces: bool = True,
    terminal_configurations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate a selected non-overlapping configuration tile by tile.

    Selected Stage 2 rows represent fused execution units. Top-level modules
    not covered by those rows are evaluated as standalone units so the result
    always covers one complete model execution.
    """

    if tile_h <= 0 or tile_w <= 0:
        raise ValueError("tile_h and tile_w must be positive")
    if bytes_act <= 0:
        raise ValueError("bytes_act must be positive")

    profile_json = Path(profile_json)
    profile = load_json(profile_json)
    modules = top_level_modules(profile)
    modules_by_id = {int(item["index"]): item for item in modules}
    rows_by_module = parsed_rows_by_module(profile_json)
    registry = (
        load_cycle_trace_registry(
            tile_h=tile_h,
            tile_w=tile_w,
            cycle_output_dir=cycle_output_dir,
        )
        if allow_precomputed_cycle_traces
        else []
    )

    selected_units = []
    covered: set[int] = set()
    for stage2_row in selected_stage2_rows:
        execution_modules = execution_module_ids_from_stage2_row(stage2_row)
        overlap = covered.intersection(execution_modules)
        if overlap:
            raise ValueError(
                "Selected configuration contains overlapping execution modules: "
                + module_list(sorted(overlap))
            )
        covered.update(execution_modules)

        segment_type = str(stage2_row.get("segment_type", ""))
        topology = str(stage2_row.get("topology", ""))
        exact = _matching_cycle_trace(
            registry,
            topology=topology,
            terminal_head=segment_type == "terminal-head",
        )
        if segment_type == "terminal-head":
            # Raw-head timing always comes from the registered configuration,
            # never from a fixed-shape S8 trace (even in calibrated mode).
            exact = None
        if exact is not None:
            bytes_scale = bytes_act / exact["bytes_per_element"]
            selected_units.append(
                _unit_result(
                    unit_id=str(stage2_row.get("segment_id", "")),
                    unit_type="fused-segment",
                    source="precomputed_cycle_trace",
                    modules=module_ids_from_text(stage2_row.get("modules", "")),
                    execution_modules=execution_modules,
                    topology=topology,
                    rows=exact["rows"],
                    bytes_scale=bytes_scale,
                    cycle_segment_id=exact["segment_id"],
                    cycle_trace_path=str(exact["path"]),
                    stage2_activation_ema_b=int(
                        stage2_row.get("fused_segment_read_write_B", 0) or 0
                    ),
                )
            )
            continue

        if segment_type.startswith("linear"):
            schedules = _generic_linear_schedule(
                stage2_row,
                modules_by_id=modules_by_id,
                tile_h=tile_h,
                tile_w=tile_w,
                bytes_act=bytes_act,
            )
            generated_source = "generated_linear_schedule"
        else:
            schedules = _shape_general_dataflow_schedule(
                stage2_row,
                profile=profile,
                modules_by_id=modules_by_id,
                tile_h=tile_h,
                tile_w=tile_w,
                bytes_act=bytes_act,
            )
            generated_source = "generated_shape_general_dataflow_schedule"
        selected_units.append(
            _unit_result(
                unit_id=str(stage2_row.get("segment_id", "")),
                unit_type="fused-segment",
                source=generated_source,
                modules=module_ids_from_text(stage2_row.get("modules", "")),
                execution_modules=execution_modules,
                topology=topology,
                rows=schedules,
                stage2_activation_ema_b=int(
                    stage2_row.get("fused_segment_read_write_B", 0) or 0
                ),
            )
        )

    singleton_units = []
    for module_id in sorted(modules_by_id):
        if module_id in covered:
            continue
        item = modules_by_id[module_id]
        if str(item.get("module_type", "")) == "Detect":
            if terminal_configurations is None:
                # Compatibility entry points still use the same H0 resource
                # model. The normalized pipeline supplies admitted, lifetime-
                # aligned rows directly and does not reconstruct them here.
                from segment_level.stage2.yolo_segment_resource_feasibility import (
                    build_segment_resource_feasibility,
                    enumerate_strategy_configurations,
                )
                base = build_segment_resource_feasibility(
                    profile_json, tile_h=tile_h, tile_w=tile_w,
                    bytes_act=bytes_act, fm_buffer_kb=None,
                    linear_mode="all", concat_mode="auto", fallback_policy="none")
                terminal_configurations = enumerate_strategy_configurations(
                    profile_json, [row for row in base if row.get("segment_type") == "terminal-head"])
            matches = [row for row in terminal_configurations
                       if row.get("segment_type") == "terminal-head"
                       and execution_module_ids_from_stage2_row(row) == [module_id]
                       and str(row.get("selected_overlap_policy")) == "II"]
            if len(matches) != 1:
                raise ValueError(f"M{module_id} requires one registered II raw-head configuration")
            terminal = dict(matches[0])
            schedules = _shape_general_dataflow_schedule(
                terminal, profile=profile, modules_by_id=modules_by_id,
                tile_h=tile_h, tile_w=tile_w, bytes_act=bytes_act)
            unit = _unit_result(
                unit_id=f"M{module_id}", unit_type="singleton-module",
                source="registered_raw_head_standalone_detect",
                modules=[module_id], execution_modules=[module_id],
                topology=f"M{module_id}", rows=schedules)
            unit["terminal_configuration"] = terminal
            singleton_units.append(unit)
            continue
        exact = _matching_cycle_trace(registry, module_id=module_id)
        if exact is not None:
            singleton_units.append(
                _unit_result(
                    unit_id=f"M{module_id}",
                    unit_type="singleton-module",
                    source="precomputed_cycle_trace",
                    modules=[module_id],
                    execution_modules=[module_id],
                    topology=f"M{module_id}",
                    rows=exact["rows"],
                    bytes_scale=bytes_act / exact["bytes_per_element"],
                    cycle_segment_id=exact["segment_id"],
                    cycle_trace_path=str(exact["path"]),
                )
            )
            continue

        spec, schedules = build_standalone_module_schedule(
            item=item,
            rows=rows_by_module.get(module_id, []),
            tile_h=tile_h,
            tile_w=tile_w,
            bytes_per_element=bytes_act,
            detect_spec_path=None,
            profile=profile,
        )
        spec_bytes = int(getattr(spec, "bytes_per_element", bytes_act))
        singleton_units.append(
            _unit_result(
                unit_id=f"M{module_id}",
                unit_type="singleton-module",
                source="generated_standalone_schedule",
                modules=[module_id],
                execution_modules=[module_id],
                topology=f"M{module_id}",
                rows=schedules,
                bytes_scale=bytes_act / spec_bytes,
            )
        )

    units = sorted(
        [*selected_units, *singleton_units],
        key=lambda unit: min(module_ids_from_text(unit["execution_modules"])),
    )
    return {
        "schema_version": 1,
        "model": "YOLOv8n",
        "profile": str(profile_json),
        "tile_h": tile_h,
        "tile_w": tile_w,
        "bytes_act": bytes_act,
        "reuse_policy": "II_segment_input_only",
        "selected_segment_ids": [
            str(row.get("segment_id", "")) for row in selected_stage2_rows
        ],
        "execution_unit_count": len(units),
        "total_tile_count": sum(unit["tile_count"] for unit in units),
        "total_input_read_bytes": sum(unit["input_read_bytes"] for unit in units),
        "total_output_write_bytes": sum(unit["output_write_bytes"] for unit in units),
        "total_activation_ema_bytes": sum(
            unit["activation_ema_bytes"] for unit in units
        ),
        "units": units,
    }


def estimate_max_fit_baseline_tile_ema(
    *,
    profile_json: Path,
    fm_buffer_kb: int,
    bytes_act: int = 1,
    tile_specs: list[tuple[int, int]] | None = None,
    cycle_spec_dir: Path = DEFAULT_CYCLE_SPEC_DIR,
) -> dict[str, Any]:
    """Evaluate a no-cross-module-fusion baseline with per-module max tiles.

    Every top-level module is a standalone execution unit. Each non-Detect
    module independently selects the largest feasible output tile under the
    same FM-buffer budget. Detect uses the largest available schedule spec
    generated for that budget.
    """

    if fm_buffer_kb <= 0:
        raise ValueError("fm_buffer_kb must be positive")
    if bytes_act <= 0:
        raise ValueError("bytes_act must be positive")

    profile_json = Path(profile_json)
    profile = load_json(profile_json)
    modules = top_level_modules(profile)
    rows_by_module = parsed_rows_by_module(profile_json)
    selected_tiles = _max_fit_module_tiles(
        profile_json=profile_json,
        fm_buffer_kb=fm_buffer_kb,
        bytes_act=bytes_act,
        tile_specs=tile_specs,
    )

    units = []
    tile_choices = {}
    for item in modules:
        module_id = int(item["index"])
        module_type = str(item.get("module_type", "Unknown"))
        selected = selected_tiles[module_id]
        detect_spec_path = None
        if module_type == "Detect":
            detect_spec_path, tile_h, tile_w = _max_fit_detect_spec(
                fm_buffer_kb=fm_buffer_kb,
                cycle_spec_dir=cycle_spec_dir,
            )
        else:
            tile_h = int(selected["tile_h"])
            tile_w = int(selected["tile_w"])

        spec, schedules = build_standalone_module_schedule(
            item=item,
            rows=rows_by_module.get(module_id, []),
            tile_h=tile_h,
            tile_w=tile_w,
            bytes_per_element=bytes_act,
            detect_spec_path=detect_spec_path,
            profile=profile,
        )
        spec_bytes = int(getattr(spec, "bytes_per_element", bytes_act))
        unit = _unit_result(
            unit_id=f"M{module_id}",
            unit_type="singleton-module",
            source="generated_max_fit_standalone_schedule",
            modules=[module_id],
            execution_modules=[module_id],
            topology=f"M{module_id}",
            rows=schedules,
            bytes_scale=bytes_act / spec_bytes,
            cycle_trace_path=str(detect_spec_path or ""),
        )
        unit["selected_tile_h"] = tile_h
        unit["selected_tile_w"] = tile_w
        if selected.get("peak_fm_kb") not in {None, "-", ""}:
            unit["peak_fm_kb"] = float(selected["peak_fm_kb"])
        units.append(unit)
        tile_choices[f"M{module_id}"] = f"{tile_w}x{tile_h}"

    return {
        "schema_version": 1,
        "model": "YOLOv8n",
        "profile": str(profile_json),
        "tile_mode": "per_module_max_fit",
        "fm_buffer_kb": fm_buffer_kb,
        "bytes_act": bytes_act,
        "reuse_policy": "II_module_input_only",
        "execution_unit_count": len(units),
        "total_tile_count": sum(unit["tile_count"] for unit in units),
        "total_input_read_bytes": sum(unit["input_read_bytes"] for unit in units),
        "total_output_write_bytes": sum(unit["output_write_bytes"] for unit in units),
        "total_activation_ema_bytes": sum(
            unit["activation_ema_bytes"] for unit in units
        ),
        "selected_tiles": tile_choices,
        "units": units,
    }


def apply_tile_ema_to_execution_plan(
    plan_rows: list[dict[str, Any]],
    tile_ema: dict[str, Any],
    hw: Any,
) -> list[dict[str, Any]]:
    """Replace Stage 2 activation traffic in a plan with tile-trace EMA."""

    units_by_id = {unit["unit_id"]: unit for unit in tile_ema.get("units", [])}
    updated_rows = []
    for original in plan_rows:
        row = dict(original)
        unit_id = str(row.get("unit_id", ""))
        if unit_id not in units_by_id:
            raise ValueError(f"Tile EMA result is missing execution unit {unit_id}")
        trace = units_by_id[unit_id]
        act_b = int(trace["activation_ema_bytes"])
        weight_b = int(row.get("weight_bytes", 0))
        dram_b = act_b + weight_b
        compute_s, memory_s, latency_s, bottleneck = roofline_time_s(
            row.get("macs", 0), dram_b, hw
        )
        row.update(
            {
                "source": str(trace["source"]),
                "dram_model": "tile_trace_II_activation+weights_once",
                "act_bytes": act_b,
                "dram_bytes": dram_b,
                "tile_count": int(trace["tile_count"]),
                "cycle_segment_id": str(trace.get("cycle_segment_id", "")),
                "compute_time_s": compute_s,
                "memory_time_s": memory_s,
                "latency_s": latency_s,
                "compute_time_ms": ms(compute_s),
                "memory_time_ms": ms(memory_s),
                "latency_ms": ms(latency_s),
                "bottleneck": bottleneck,
                "fps_if_alone": fps(latency_s),
                "real_time_pass_if_alone": real_time_pass(latency_s, hw),
            }
        )
        updated_rows.append(row)
    return updated_rows


def write_tile_ema_json(path: Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
