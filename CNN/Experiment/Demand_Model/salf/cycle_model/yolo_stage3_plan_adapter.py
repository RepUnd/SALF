"""Lower YOLO Stage-3 winners into the Stage-4 execution-plan interface."""

from __future__ import annotations

import copy
import csv
import json
import math
from pathlib import Path
from typing import Any

from common.yolo_profile_utils import (
    infer_sources,
    load_json,
    parsed_rows_by_module,
    top_level_modules,
)
from hardware_level.cycle_model.schedule.module_nofuse_pipeline_model import (
    build_standalone_module_schedule,
    build_standalone_module_tile_latency,
    first_shape,
)
from hardware_level.cycle_model.units.bypass_add_model import BypassAddModel
from hardware_level.cycle_model.units.channel_router_model import ChannelRouterModel
from hardware_level.cycle_model.units.conv_engine_model import ConvEngineModel
from hardware_level.cycle_model.units.maxpool_model import MaxPoolModel
from hardware_level.cycle_model.units.sfmb_bbi_model import SfmbBbiModel
from hardware_level.cycle_model.units.upsample_model import UpsampleModel
from hardware_level.cycle_model.units.base import StreamUnitModel
from salf.cycle_model.yolo_partition_event_simulator import (
    _Region,
    build_yolo_partition_workloads,
    load_yolo_partition_traces,
)
from segment_level.stage2.yolo_segment_resource_feasibility import (
    build_segment_resource_feasibility,
    enumerate_strategy_configurations,
)
from segment_level.stage3.estimation.yolo_tile_ema_estimator import (
    estimate_configuration_tile_ema,
)
from segment_level.stage3.core.performance_utils import (
    execution_module_ids_from_stage2_row,
    module_demands_by_id,
)
from salf.yolo_cost_contract import CONTRACT_ID


DEMAND_MODEL_DIR = Path(__file__).resolve().parents[2]
DEFAULT_PROFILE = (
    DEMAND_MODEL_DIR.parent
    / "Model_Layer_Profile"
    / "forward_ok"
    / "yolov8n_1920_1080_ceil_fused.json"
)
DEFAULT_TRACE_DIR = DEMAND_MODEL_DIR / "hardware_level" / "cycle_model" / "outputs"

_FIXED_TRACE_MODULES = {
    "S0": [0, 1, 2, 3, 4],
    "S1": [5, 6],
    "S2": [7, 8],
    "S3": [9],
    "S4": [10, 11, 12],
    "S5": [13, 14, 15],
    "S6": [16, 17, 18],
    "S7": [19, 20, 21],
    "S8": [22],
}
_FIXED_OUTPUT_MODULE = {unit_id: modules[-1] for unit_id, modules in _FIXED_TRACE_MODULES.items()}


def _module_ids(text: Any) -> list[int]:
    return [int(token.strip().upper().removeprefix("M")) for token in str(text).split(",") if token.strip()]


def _profile_edges(profile_json: Path) -> list[tuple[int, int]]:
    """Load the same top-level dependency graph used by Stages 1--3."""
    dump = load_json(profile_json)
    sources, _ = infer_sources(top_level_modules(dump))
    return [
        (source_id, target_id)
        for target_id, source_ids in sources.items()
        for source_id in source_ids
    ]


def load_stage3_selection(
    selected_csv: Path,
    *,
    objective: str = "fps-opt",
    tile_h: int = 24,
    tile_w: int = 24,
    nominal_bandwidth_gbps: float | None = None,
    allow_empty_selection: bool = False,
) -> list[dict[str, str]]:
    """Load exactly one Stage-3 winner partition from a selected-row CSV."""
    # Region-derived terminal tile payloads can exceed csv's 128-KiB default.
    csv.field_size_limit(max(csv.field_size_limit(), 16*1024*1024))
    with Path(selected_csv).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows and allow_empty_selection:
        return []
    selected = []
    for row in rows:
        if row.get("objective") and row["objective"] != objective:
            continue
        if not row.get("objective") and row.get("objective_unit"):
            inferred_objective = (
                "fps-opt" if str(row["objective_unit"]).lower() == "cycles" else "ema-opt"
            )
            if inferred_objective != objective:
                continue
        if row.get("tile_h") and row.get("tile_w"):
            if int(row["tile_h"]) != tile_h or int(row["tile_w"]) != tile_w:
                continue
        elif f"|T{tile_h}x{tile_w}|" not in str(row.get("configuration_id", "")):
            continue
        if nominal_bandwidth_gbps is not None and row.get("nominal_io_bandwidth_gbps"):
            if not math.isclose(float(row["nominal_io_bandwidth_gbps"]), nominal_bandwidth_gbps):
                continue
        selected.append(row)
    if not selected:
        raise ValueError(
            f"No Stage-3 rows match objective={objective}, T={tile_h}x{tile_w}"
        )
    configuration_ids = [row["configuration_id"] for row in selected]
    if len(configuration_ids) != len(set(configuration_ids)):
        raise ValueError(
            "Stage-3 CSV contains multiple winner sets; select one nominal bandwidth"
        )
    return sorted(selected, key=lambda row: int(row.get("rank", 0)))


def rebuild_selected_configurations(
    selected_rows: list[dict[str, str]],
    *,
    profile_json: Path,
    tile_h: int,
    tile_w: int,
    fm_buffer_kb: int,
) -> list[dict[str, Any]]:
    """Restore full Stage-2 metadata omitted from the compact winner CSV."""
    if not selected_rows:
        return []
    boundary_policies = {
        str(row.get("boundary_policy", "legacy-model-specific"))
        or "legacy-model-specific"
        for row in selected_rows
    }
    if len(boundary_policies) != 1:
        raise ValueError("Stage-3 selection mixes execution-unit boundary policies")
    boundary_policy = next(iter(boundary_policies))
    base = build_segment_resource_feasibility(
        profile_json,
        tile_h=tile_h,
        tile_w=tile_w,
        bytes_act=1,
        fm_buffer_kb=fm_buffer_kb,
        linear_mode="all",
        concat_mode="auto",
        fallback_policy="none",
        boundary_policy=boundary_policy,
    )
    configurations = enumerate_strategy_configurations(profile_json, base)
    by_id = {str(row["configuration_id"]): row for row in configurations}
    restored = []
    for compact in selected_rows:
        configuration_id = compact["configuration_id"]
        if configuration_id not in by_id:
            raise ValueError(f"Stage-3 configuration cannot be rebuilt: {configuration_id}")
        row = dict(by_id[configuration_id])
        if _module_ids(compact["execution_modules"]) != execution_module_ids_from_stage2_row(row):
            raise ValueError(f"Module coverage changed for {configuration_id}")
        # The compact Stage-3 artifact is the admission contract.  Preserve
        # the exact operation-lifetime peak selected by the normalized
        # pipeline instead of reconstructing the older module approximation.
        for key in (
            "terminal_region_model",
            "raw_detect_execution_contract",
            "terminal_region_tiles_json",
            "selected_peak_high_B",
            "required_fm_buffer_high_selected_kb",
            "lifetime_contract_id",
            "cost_contract_id",
            "strategy_buffer_model",
            "trace_activation_ema_B",
            "fused_segment_read_write_B",
            "fused_input_read_B_no_cache",
            "fused_output_write_B",
            "baseline_layerwise_read_write_B",
            "base_macs",
            "recompute_extra_macs",
            "effective_macs",
        ):
            value = compact.get(key)
            if value not in (None, ""):
                row[key] = value
        restored.append(row)
    return restored


def _allocate(total: int, weights: list[int]) -> list[int]:
    weight_sum = sum(weights)
    if not weights:
        return []
    if weight_sum <= 0:
        return [0] * (len(weights) - 1) + [total]
    result, previous, cumulative = [], 0, 0
    for weight in weights:
        cumulative += weight
        current = total * cumulative // weight_sum
        result.append(current - previous)
        previous = current
    return result


def _region(payload: dict[str, Any]) -> _Region:
    return _Region(*(int(payload[key]) for key in ("y0", "x0", "y1", "x1")))


def _standalone_latency_rows(
    module_id: int,
    *,
    profile_json: Path,
    tile_h: int,
    tile_w: int,
) -> tuple[list[Any], list[Any]]:
    profile = load_json(profile_json)
    modules = {int(item["index"]): item for item in top_level_modules(profile)}
    parsed = parsed_rows_by_module(profile_json)
    item = modules[module_id]
    _, schedules = build_standalone_module_schedule(
        item=item,
        rows=parsed.get(module_id, []),
        tile_h=tile_h,
        tile_w=tile_w,
        bytes_per_element=1,
        profile=profile,
    )
    conv = ConvEngineModel(clusters=6, sa_rows=32, sa_cols=32)
    bbi = SfmbBbiModel(read_bytes_per_cycle=192, write_bytes_per_cycle=192)
    router = ChannelRouterModel(lanes=6, lane_bits=256, startup_cycles=1)
    bypass = BypassAddModel(lanes=6, lane_bits=256, startup_cycles=1)
    upsample = UpsampleModel(name="upsample", elements_per_cycle=192, startup_cycles=1)
    pool = MaxPoolModel(name="maxpool", elements_per_cycle=96, startup_cycles=1)
    dfl = StreamUnitModel(name="dfl", elements_per_cycle=64, startup_cycles=1)
    formatter = StreamUnitModel(name="formatter", elements_per_cycle=64, startup_cycles=1)
    latency_rows = [
        build_standalone_module_tile_latency(
            item=item,
            rows=parsed.get(module_id, []),
            tile=tile,
            profile=profile,
            conv=conv,
            bbi=bbi,
            router=router,
            bypass=bypass,
            upsample=upsample,
            pool=pool,
            dfl=dfl,
            formatter=formatter,
            k_align=32,
        )
        for tile in schedules
    ]
    return schedules, latency_rows


def _generic_workload(
    unit: dict[str, Any],
    *,
    full_row: dict[str, Any] | None,
    profile_json: Path,
    tile_h: int,
    tile_w: int,
    fm_buffer_kb: int,
) -> dict[str, Any]:
    full_row = full_row or unit.get("terminal_configuration")
    execution_modules = _module_ids(unit["execution_modules"])
    tile_trace = unit["tile_trace"]
    latency_rows = None
    analytical_cycles = [
        tile.get("analytical_compute_cycles") for tile in tile_trace
    ]
    if (
        len(execution_modules) == 1
        and unit.get("unit_type") == "singleton-module"
        and not all(value is not None for value in analytical_cycles)
    ):
        schedules, latency_rows = _standalone_latency_rows(
            execution_modules[0], profile_json=profile_json, tile_h=tile_h, tile_w=tile_w
        )
        tile_trace = [
            {
                **tile,
                "output_region": schedule.output_region.to_dict(),
                "input_region": schedule.input_region.to_dict(),
            }
            for tile, schedule in zip(tile_trace, schedules)
        ]

    if all(value is not None for value in analytical_cycles):
        compute_cycles = [int(value) for value in analytical_cycles]
    elif latency_rows is not None:
        compute_cycles = [int(row.internal_cycles) for row in latency_rows]
    else:
        total_compute = int((full_row or {}).get("trace_compute_cycles", 0))
        if total_compute <= 0:
            raise ValueError(f"No compute trace is available for {unit['unit_id']}")
        compute_cycles = _allocate(
            total_compute,
            [int(tile["output_write_bytes"]) for tile in tile_trace],
        )

    read_bytes = [int(tile["input_read_bytes"]) for tile in tile_trace]
    write_bytes = [int(tile["output_write_bytes"]) for tile in tile_trace]
    if all(
        (full_row or {}).get(key) not in (None, "")
        for key in (
            "trace_activation_ema_B",
            "fused_output_write_B",
        )
    ):
        # Shape-general lowering supplies coordinates and dependency regions,
        # but it must not reconstruct a second aggregate traffic model.  A
        # hybrid IC/II winner in particular may read more data than a single
        # shape-derived pass even under the legacy boundary policy.  Preserve
        # the coordinate distribution while normalizing its totals to the
        # selected Stage-3 admission contract.
        exact_activation = int((full_row or {})["trace_activation_ema_B"])
        exact_output = int((full_row or {})["fused_output_write_B"])
        if exact_output < 0 or exact_output > exact_activation:
            raise ValueError(
                f"Invalid exact activation split for {unit['unit_id']}: "
                f"activation={exact_activation}, output={exact_output}"
            )
        read_bytes = _allocate(exact_activation - exact_output, read_bytes)
        write_bytes = _allocate(exact_output, write_bytes)

    tiles = []
    for index, (tile, cycles, read_b, write_b) in enumerate(
        zip(tile_trace, compute_cycles, read_bytes, write_bytes)
    ):
        if "output_region" not in tile or "input_region" not in tile:
            raise ValueError(f"Generated unit {unit['unit_id']} lacks spatial regions")
        lowered_tile = {
                "tile_id": int(tile["tile_id"]),
                "grid_y": int(tile["grid_y"]),
                "grid_x": int(tile["grid_x"]),
                "read_bytes": int(read_b),
                "write_bytes": int(write_b),
                "read_cycles": math.ceil(int(read_b) / 32),
                "compute_cycles": int(cycles),
                "write_cycles": math.ceil(int(write_b) / 32),
                "required_regions": [],
                "input_region": _region(tile["input_region"]),
            }
        if tile.get("scale_name"):
            lowered_tile["scale_name"] = str(tile["scale_name"])
        if tile.get("source_module_id") is not None:
            lowered_tile["source_module_id"] = int(tile["source_module_id"])
        for key in ('accounted_base_macs','accounted_recompute_macs','accounted_effective_macs'):
            if key in tile:
                lowered_tile[key]=int(tile[key])
        tiles.append(lowered_tile)
    if (full_row or {}).get('selected_peak_high_B') in (None, '', '-'):
        raise ValueError(f"Missing live-tensor peak certificate for {unit['unit_id']}")
    peak_b = int(full_row['selected_peak_high_B'])
    if peak_b < 0 or not full_row.get('lifetime_contract_id'):
        raise ValueError(f"Invalid live-tensor certificate for {unit['unit_id']}")
    workload = {
        "segment_id": str(unit["unit_id"]),
        "unit_id": str(unit["unit_id"]),
        "execution_modules": execution_modules,
        "topology": unit["topology"],
        "timing_source": "generated-standalone-hardware-trace" if latency_rows is not None else "stage3-aggregate-distributed-over-generated-tiles",
        "peak_fm_buffer_B": peak_b,
        "peak_source": "registered-live-tensor-lifetime",
        "buffer_lifetime_certificate": {
            'contract_id': full_row['lifetime_contract_id'],
            'peak_B': peak_b,
            'scope': 'internal operation DAG / live regions; one-tile working set and retention',
        },
        "output_regions": [_region(tile["output_region"]) for tile in tile_trace],
        "tiles": tiles,
    }
    if unit.get('source') == 'generated_linear_schedule':
        workload['input_region_coordinate_contract'] = 'linear-source-local-v1'
    if (
        str((full_row or {}).get("segment_type", "")) == "terminal-head"
        or (
            execution_modules == [22]
            and "standalone_detect" in str(unit.get("source", ""))
        )
    ):
        workload.update(
            {
                "execution_model_id": "registered-raw-detect-head-v1",
                "uses_internal_fusion": True,
                "raw_head_configuration": {
                    key: value for key, value in (full_row or {}).items()
                    if key.startswith("terminal_") or key in {
                        "configuration_id", "peak_high_B", "trace_compute_cycles",
                        "trace_activation_ema_B", "selected_peak_high_B",
                        "fused_segment_read_write_B", "fused_output_write_B", "unique_input_B",
                        "required_fm_buffer_high_selected_kb", "selected_overlap_policy",
                    }
                },
                "execution_boundary": (
                    "raw-head-tensors-before-dfl-decode-formatting-and-nms"
                ),
                "excluded_postprocessing": ["DFL", "formatting", "NMS"],
            }
        )
    return workload


def build_stage4_workloads_from_stage3(
    selected_csv: Path,
    *,
    profile_json: Path = DEFAULT_PROFILE,
    trace_dir: Path = DEFAULT_TRACE_DIR,
    objective: str = "fps-opt",
    tile_h: int = 24,
    tile_w: int = 24,
    fm_buffer_kb: int = 1536,
    nominal_bandwidth_gbps: float | None = None,
    timing_mode: str = "auto",
    terminal_configurations: list[dict[str, Any]] | None = None,
    dram_bytes_per_cycle: float = 32.0,
    lifetime_report: dict[str, Any] | None = None,
    compute_efficiency: float = 1.0,
    allow_empty_selection: bool = False,
    n1_region_accounting: bool = False,
    neck_region_accounting: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build Stage-4 workloads directly from one Stage-3 preselection."""
    if timing_mode not in {"auto", "calibrated", "analytical"}:
        raise ValueError("timing_mode must be auto, calibrated, or analytical")
    if not math.isfinite(dram_bytes_per_cycle) or dram_bytes_per_cycle <= 0:
        raise ValueError("dram_bytes_per_cycle must be finite and positive")
    if not 0 < compute_efficiency <= 1:
        raise ValueError('compute_efficiency must be in (0,1]')
    if timing_mode == "calibrated" and (tile_h, tile_w) != (24, 24):
        raise ValueError("calibrated YOLOv8n Stage-4 timing is available only at 24x24")
    compact = load_stage3_selection(
        selected_csv,
        objective=objective,
        tile_h=tile_h,
        tile_w=tile_w,
        nominal_bandwidth_gbps=nominal_bandwidth_gbps,
        allow_empty_selection=allow_empty_selection,
    )
    if not compact and (lifetime_report is None or terminal_configurations is None):
        raise ValueError('Explicit all-standalone selection requires lifetime and terminal context')
    full = rebuild_selected_configurations(
        compact,
        profile_json=profile_json,
        tile_h=tile_h,
        tile_w=tile_w,
        fm_buffer_kb=fm_buffer_kb,
    )
    if terminal_configurations is None and any(r.get('raw_detect_execution_contract') for r in compact):
        from salf.detect_execution import align_detect_rows, CONTRACT
        from salf.detect_reference import audited_detect_configurations
        from salf.flat_op.module_lifetime_alignment import align_module_salf_lifetimes
        if any(r.get('raw_detect_execution_contract')!=CONTRACT for r in compact):
            raise ValueError('Mixed or unknown raw Detect execution contracts')
        base=build_segment_resource_feasibility(profile_json,tile_h=tile_h,tile_w=tile_w,
            bytes_act=1,fm_buffer_kb=fm_buffer_kb,linear_mode='all',concat_mode='auto',fallback_policy='none',
            boundary_policy=compact[0].get('boundary_policy','legacy-model-specific'))
        heads=[r for r in enumerate_strategy_configurations(profile_json,base) if r['segment_type']=='terminal-head']
        heads,_=align_module_salf_lifetimes(profile_json,heads,tile_h=tile_h,tile_w=tile_w,
                                          fm_buffer_kib=fm_buffer_kb,bytes_act=1)
        configs,_,audit=audited_detect_configurations(Path(profile_json).read_text(),tile_h,tile_w,1)
        if not audit['passed']:raise ValueError('Independent raw Detect region audit failed')
        terminal_configurations=align_detect_rows(heads,configs)
    if lifetime_report is None:
        from salf.flat_op.module_lifetime_alignment import align_module_salf_lifetimes
        full, lifetime_report = align_module_salf_lifetimes(
            profile_json, full, tile_h=tile_h, tile_w=tile_w,
            fm_buffer_kib=fm_buffer_kb, bytes_act=1)
    fallback_by_module = {int(row['module_id']): row
                          for row in lifetime_report['module_fallbacks']}
    if terminal_configurations is not None:
        terminal_by_id = {str(row["configuration_id"]): row
                          for row in terminal_configurations
                          if row.get("segment_type") == "terminal-head"}
        full = [dict(terminal_by_id[str(row["configuration_id"])])
                if row.get("segment_type") == "terminal-head" else row
                for row in full]
    uses_calibrated_trace = (
        (tile_h, tile_w) == (24, 24) and timing_mode != "analytical"
    )
    tile_ema = estimate_configuration_tile_ema(
        full,
        profile_json=profile_json,
        tile_h=tile_h,
        tile_w=tile_w,
        bytes_act=1,
        cycle_output_dir=trace_dir,
        allow_precomputed_cycle_traces=uses_calibrated_trace,
        terminal_configurations=terminal_configurations,
    )
    full_by_segment = {str(row["segment_id"]): row for row in full}
    canonical = (estimate_configuration_tile_ema(
        full, profile_json=profile_json, tile_h=tile_h, tile_w=tile_w,
        bytes_act=1, allow_precomputed_cycle_traces=False,
        terminal_configurations=terminal_configurations) if uses_calibrated_trace else tile_ema)
    canonical_by_owners = {tuple(_module_ids(u['execution_modules'])): u for u in canonical['units']}
    demands = module_demands_by_id(profile_json, bytes_act=1, bytes_w=1)
    fixed = (
        build_yolo_partition_workloads(
            load_yolo_partition_traces(trace_dir, tile_size=24)
        )
        if uses_calibrated_trace
        else []
    )
    fixed_by_modules = {
        tuple(_FIXED_TRACE_MODULES[item["unit_id"]]): item for item in fixed
    }

    workloads = []
    for unit in tile_ema["units"]:
        modules = _module_ids(unit["execution_modules"])
        full_row = full_by_segment.get(str(unit["unit_id"]))
        if full_row is None:
            if len(modules) != 1 or modules[0] not in fallback_by_module:
                raise ValueError(f"Missing standalone lifetime certificate for {unit['unit_id']}")
            fallback = fallback_by_module[modules[0]]
            full_row = dict(unit.get('terminal_configuration') or {})
            full_row.update(selected_peak_high_B=int(fallback['B_peak_high_B']),
                            lifetime_contract_id=lifetime_report['lifetime_contract_id'])
        exact = fixed_by_modules.get(tuple(modules))
        if exact is not None and unit["source"] == "precomputed_cycle_trace":
            workload = copy.deepcopy(exact)
            workload.update(
                {
                    "segment_id": str(unit["unit_id"]),
                    "unit_id": str(unit["unit_id"]),
                    "execution_modules": modules,
                    "topology": unit["topology"],
                    "timing_source": "precomputed-hardware-tile-trace",
                }
            )
            if full_row.get('selected_peak_high_B') in (None, '', '-') or not full_row.get('lifetime_contract_id'):
                raise ValueError('Missing calibrated workload lifetime certificate')
            workload['peak_fm_buffer_B'] = int(full_row['selected_peak_high_B'])
            workload['peak_source'] = 'registered-live-tensor-lifetime'
            workload['buffer_lifetime_certificate'] = {
                'contract_id': full_row['lifetime_contract_id'],
                'peak_B': workload['peak_fm_buffer_B']}
        else:
            workload = _generic_workload(
                unit,
                full_row=full_row,
                profile_json=profile_json,
                tile_h=tile_h,
                tile_w=tile_w,
                fm_buffer_kb=fm_buffer_kb,
            )
        # External DMA timing is independent of internal SRAM/compute timing.
        canonical_unit = canonical_by_owners[tuple(modules)]
        reference_tiles = canonical_unit['tile_trace']
        base_macs = int(full_row.get('base_macs', sum(demands[m]['macs'] for m in modules)))
        extra_macs = int(full_row.get('recompute_extra_macs', 0))
        if int(full_row.get('effective_macs', base_macs+extra_macs)) != base_macs+extra_macs:
            raise ValueError('Inconsistent base/recompute/effective MAC contract')
        read_total = sum(t['input_read_bytes'] for t in reference_tiles)
        write_total = sum(t['output_write_bytes'] for t in reference_tiles)
        if full_row.get('trace_activation_ema_B') not in (None, '', '-'):
            write_total = int(full_row['fused_output_write_B'])
            read_total = int(full_row['trace_activation_ema_B']) - write_total
        if min(read_total, write_total) < 0:
            raise ValueError('Invalid activation read/write contract')
        reads = _allocate(read_total, [t['read_bytes'] for t in workload['tiles']])
        writes = _allocate(write_total, [t['write_bytes'] for t in workload['tiles']])
        weights = [t['compute_cycles'] for t in workload['tiles']]
        bases, extras = _allocate(base_macs, weights), _allocate(extra_macs, weights)
        exact_tile_macs = all('accounted_base_macs' in t for t in workload['tiles'])
        if exact_tile_macs:
            bases=[t['accounted_base_macs'] for t in workload['tiles']]
            extras=[t['accounted_recompute_macs'] for t in workload['tiles']]
            if sum(bases)!=base_macs or sum(extras)!=extra_macs:
                raise ValueError('Region-derived tile MACs disagree with selected cost')
        for tile, read, write, base, extra in zip(workload['tiles'], reads, writes, bases, extras):
            tile.update(read_bytes=read, write_bytes=write, accounted_base_macs=base,
                        accounted_recompute_macs=extra, accounted_effective_macs=base+extra)
        workload['cost_contract_id'] = CONTRACT_ID
        workload['mac_accounting_source'] = ('operation-DAG computed regions' if exact_tile_macs
            else 'registered unit demand; cycle-weighted tile allocation')
        workload['buffer_lifetime_certificate'].update(
            execution_modules=modules,
            configuration_id=full_row.get('configuration_id'),
            catalog=lifetime_report.get('catalog', {}),
            tile=[tile_h, tile_w],
        )
        # Apply the same hardware rate to generated and calibrated workloads.
        for tile in workload["tiles"]:
            tile['compute_cycles'] = math.ceil(tile['compute_cycles'] / compute_efficiency)
            tile["read_cycles"] = math.ceil(tile["read_bytes"] / dram_bytes_per_cycle)
            tile["write_cycles"] = math.ceil(tile["write_bytes"] / dram_bytes_per_cycle)
        terminal = full_row or unit.get('terminal_configuration', {})
        if terminal.get('terminal_region_model'):
            reference_tiles=json.loads(terminal['terminal_region_tiles_json'])
            if len(reference_tiles)!=len(workload['tiles']):
                raise ValueError('Detect region tile count changed in lowering')
            for index,(tile,ref) in enumerate(zip(workload['tiles'],reference_tiles)):
                expected=(ref['input_bytes'],ref['segment_output_bytes'],ref['accounted_base_macs'],
                          ref['accounted_recompute_macs'],math.ceil(ref['analytical_compute_cycles']/compute_efficiency))
                actual=(tile['read_bytes'],tile['write_bytes'],tile['accounted_base_macs'],
                        tile['accounted_recompute_macs'],tile['compute_cycles'])
                if actual!=expected:raise ValueError('Detect region tile costs changed in lowering')
                if any(tile[k]!=ref[k] for k in ('scale_name','grid_x','grid_y','source_module_id')):
                    raise ValueError('Detect region tile identity changed in lowering')
                for region,label in ((tile['input_region'],'input_region'),
                                     (workload['output_regions'][index],'output_region')):
                    if {k:getattr(region,k) for k in ('y0','x0','y1','x1')}!=ref[label]:
                        raise ValueError('Detect dependency region changed in lowering')
            workload['timing_source']='raw-detect-dag-region-analytical'
        workloads.append(workload)

    module_to_unit = {
        module_id: workload["unit_id"]
        for workload in workloads
        for module_id in workload["execution_modules"]
    }
    fixed_output_to_current = {
        fixed_id: module_to_unit[module_id]
        for fixed_id, module_id in _FIXED_OUTPUT_MODULE.items()
        if module_id in module_to_unit
    }
    profile_edges = _profile_edges(profile_json)
    profile = load_json(profile_json)
    profile_modules = {
        int(item["index"]): item for item in top_level_modules(profile)
    }

    def scaled_requirement(
        required: _Region,
        *,
        producer_module: int,
        consumer_h: int,
        consumer_w: int,
    ) -> _Region:
        producer_shape = first_shape(
            profile_modules[producer_module].get("output_shape")
        )
        if producer_shape is None:
            return required
        _, producer_h, producer_w = producer_shape
        return _Region(
            max(0, required.y0 * producer_h // max(consumer_h, 1)),
            max(0, required.x0 * producer_w // max(consumer_w, 1)),
            min(
                producer_h,
                math.ceil(required.y1 * producer_h / max(consumer_h, 1)),
            ),
            min(
                producer_w,
                math.ceil(required.x1 * producer_w / max(consumer_w, 1)),
            ),
        )
    for workload in workloads:
        modules = set(workload["execution_modules"])
        if (tuple(workload['execution_modules']) in ((16, 17, 18), (19, 20, 21))
                and workload.get('timing_source') == 'stage3-aggregate-distributed-over-generated-tiles'):
            # A source/output shape ratio loses k3/s2/p1's leading halo.
            # Derive each external edge from the operation DAG instead; leave
            # aggregate/tile traffic and compute accounting untouched here.
            from common.spatial_regions import Region
            from salf.flat_op.profile import FlatOpGraphView
            from salf.flat_op.yolov8n import build_yolov8n_flat_op_profile
            from salf.flat_op.stage2_demand import _trace_output_tile
            view = FlatOpGraphView(build_yolov8n_flat_op_profile(profile))
            ops = [o['id'] for o in view.profile['operations']
                   if o['top_module_id'] in modules]
            if len(workload['tiles']) != len(workload['output_regions']):
                raise ValueError('Neck dependency tile/output coverage mismatch')
            for tile, out in zip(workload['tiles'], workload['output_regions']):
                trace = _trace_output_tile(view, ops, (ops[-1], 0),
                                          Region(out.x0, out.x1, out.y0, out.y1))
                required = []
                for entry in trace['boundary_inputs'].values():
                    source = view.operation(entry['source'])['top_module_id']
                    regions = entry['regions']
                    y0,y1 = min(r.y0 for r in regions),max(r.y1 for r in regions)
                    x0,x1 = min(r.x0 for r in regions),max(r.x1 for r in regions)
                    # The supported neck dependencies are rectangular unions.
                    # Fail closed rather than silently overfetch a disjoint ROI.
                    if sum(r.area for r in regions) != (y1-y0)*(x1-x0):
                        raise ValueError('Nonrectangular neck source dependency')
                    h,w = entry['shape'][-2:]
                    if not (0 <= y0 < y1 <= h and 0 <= x0 < x1 <= w):
                        raise ValueError('Neck source dependency out of bounds')
                    required.append((module_to_unit[source], _Region(y0,x0,y1,x1)))
                tile['required_regions'] = required
                tile.pop('input_region', None)
                tile.pop('source_module_id', None)
            workload['input_region_coordinate_contract'] = 'neck-stride2-flatop-source-v1'
            continue
        external_producers = sorted(
            {
                producer
                for producer, consumer in profile_edges
                if consumer in modules and producer not in modules
            }
        )
        for tile in workload["tiles"]:
            if tile["required_regions"]:
                tile["required_regions"] = [
                    (fixed_output_to_current[producer_id], required)
                    for producer_id, required in tile["required_regions"]
                ]
                continue
            if not external_producers:
                continue
            required = tile.pop("input_region", None)
            if required is None:
                raise ValueError(f"Unit {workload['unit_id']} lacks an input region")
            source_hint = tile.pop("source_module_id", None)
            producers = (
                [int(source_hint)]
                if source_hint is not None and int(source_hint) in external_producers
                else external_producers
            )
            if workload.get('input_region_coordinate_contract') == 'linear-source-local-v1':
                # Linear schedule has already propagated stride/halo backwards
                # into the first module's INPUT coordinates. Scaling it by the
                # final output shape again doubles L10's stride-2 mapping.
                if len(external_producers) != 1:
                    raise ValueError('Source-local linear unit requires one external producer')
                producer = external_producers[0]
                shape = first_shape(profile_modules[producer].get('output_shape'))
                if shape is None or not (0 <= required.y0 < required.y1 <= shape[1] and
                                         0 <= required.x0 < required.x1 <= shape[2]):
                    raise ValueError('Linear source-local input region out of bounds')
                tile['required_regions'] = [(module_to_unit[producer], required)]
                continue
            if workload.get('timing_source') == 'raw-detect-dag-region-analytical':
                # Raw Detect regions already use the hinted producer's scale
                # coordinates. Scaling against the largest head (P3) shrinks
                # P4/P5 twice and corrupts dependency coverage.
                if source_hint is None or int(source_hint) not in external_producers:
                    raise ValueError('Raw Detect tile lacks a valid source module')
                shape = first_shape(profile_modules[int(source_hint)].get('output_shape'))
                if shape is None:
                    raise ValueError('Raw Detect source shape missing')
                _, source_h, source_w = shape
                if not (0 <= required.y0 < required.y1 <= source_h and
                        0 <= required.x0 < required.x1 <= source_w):
                    raise ValueError('Raw Detect scale-local region out of bounds')
                tile['required_regions'] = [(module_to_unit[int(source_hint)], required)]
                continue
            consumer_h = max(region.y1 for region in workload["output_regions"])
            consumer_w = max(region.x1 for region in workload["output_regions"])
            tile["required_regions"] = [
                (
                    module_to_unit[producer],
                    scaled_requirement(
                        required,
                        producer_module=producer,
                        consumer_h=consumer_h,
                        consumer_w=consumer_w,
                    ),
                )
                for producer in producers
            ]

    metadata = {
        "schema_version": 1,
        "source": "stage3-selected-configurations",
        "selected_csv": str(selected_csv),
        "objective": objective,
        "tile_h": tile_h,
        "tile_w": tile_w,
        "fm_buffer_kb": fm_buffer_kb,
        "timing_mode": (
            "mixed-calibrated-compute-and-analytical-raw-head"
            if uses_calibrated_trace
            else "shape-general-analytical-stage4-lowering"
        ),
        "dram_bytes_per_cycle": dram_bytes_per_cycle,
        "compute_efficiency": compute_efficiency,
        "selected_configuration_ids": [row["configuration_id"] for row in compact],
        "cost_contract_id": CONTRACT_ID,
        "execution_units": [
            {
                "unit_id": workload["unit_id"],
                "execution_modules": workload["execution_modules"],
                "topology": workload["topology"],
                "timing_source": workload["timing_source"],
            }
            for workload in workloads
        ],
    }
    if n1_region_accounting:
        from .n1_region_accounting import lower, CONTRACT
        workloads = lower(workloads, metadata, profile)
        metadata['n1_region_accounting_contract'] = CONTRACT
        for entry in metadata['execution_units']:
            entry['timing_source'] = next(w['timing_source'] for w in workloads if w['unit_id']==entry['unit_id'])
    if neck_region_accounting:
        from .neck_region_accounting import lower, CONTRACT
        workloads = lower(workloads, metadata, profile)
        metadata['neck_region_accounting_contract'] = CONTRACT
        for entry in metadata['execution_units']:
            entry['timing_source'] = next(w['timing_source'] for w in workloads if w['unit_id']==entry['unit_id'])
    return workloads, metadata


def execution_plan_to_json(workloads: list[dict[str, Any]], metadata: dict[str, Any]) -> dict[str, Any]:
    def encode(value: Any) -> Any:
        if isinstance(value, _Region):
            return {"y0": value.y0, "x0": value.x0, "y1": value.y1, "x1": value.x1}
        if isinstance(value, tuple):
            return [encode(item) for item in value]
        if isinstance(value, list):
            return [encode(item) for item in value]
        if isinstance(value, dict):
            return {key: encode(item) for key, item in value.items()}
        return value
    return {**metadata, "workloads": encode(workloads)}


def execution_plan_from_json(payload: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    workloads = copy.deepcopy(payload["workloads"])
    for workload in workloads:
        workload["output_regions"] = [_region(region) for region in workload["output_regions"]]
        for tile in workload["tiles"]:
            tile["required_regions"] = [
                (str(producer), _region(region)) for producer, region in tile["required_regions"]
            ]
            if "input_region" in tile:
                tile["input_region"] = _region(tile["input_region"])
    metadata = {key: value for key, value in payload.items() if key != "workloads"}
    return workloads, metadata


def write_execution_plan(path: Path, workloads: list[dict[str, Any]], metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(execution_plan_to_json(workloads, metadata), handle, indent=2)
        handle.write("\n")


def load_execution_plan(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        return execution_plan_from_json(json.load(handle))
