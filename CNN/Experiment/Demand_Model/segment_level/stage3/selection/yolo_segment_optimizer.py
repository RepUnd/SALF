import argparse
import math
import sys
from bisect import bisect_left
from pathlib import Path


DEMAND_MODEL_DIR = Path(__file__).resolve().parents[3]
MODEL_LEVEL_DIR = DEMAND_MODEL_DIR / "model_level"
SEGMENT_LEVEL_DIR = DEMAND_MODEL_DIR / "segment_level"
for import_dir in (DEMAND_MODEL_DIR, MODEL_LEVEL_DIR, SEGMENT_LEVEL_DIR):
    if str(import_dir) not in sys.path:
        sys.path.insert(0, str(import_dir))

from common.feasibility_utils import parse_float_or_none, parse_int_or_none
from common.table_utils import print_aligned_table, write_csv_rows
from common.yolo_profile_utils import EXPERIMENT_DIR
from stage2.yolo_segment_resource_feasibility import (
    CONCAT_MODES,
    DEFAULT_CONCAT_MODE,
    DEFAULT_FALLBACK_POLICY,
    FALLBACK_POLICIES,
    build_segment_resource_feasibility,
    enumerate_strategy_configurations,
)
from stage3.core.performance_utils import (
    SELECTABLE_STATUSES,
    STRICT_STATUSES,
    build_baseline_module_rows,
    build_execution_plan_from_selected_segments,
    build_fused_segment_rows,
    compare_baseline_vs_fusion,
    execution_module_ids_from_stage2_row,
    load_hardware_config,
    module_demands_by_id,
    module_list,
    read_csv_rows,
    summarize_execution_plan,
)
from stage3.estimation.yolo_segment_performance_estimator import (
    DEFAULT_HARDWARE_CONFIG,
    PLAN_FIELDS,
    SUMMARY_FIELDS,
    _format_comparison,
    _format_plan_row,
    _format_summary,
)
from stage3.estimation.yolo_tile_ema_estimator import (
    apply_tile_ema_to_execution_plan,
    estimate_configuration_tile_ema,
    estimate_max_fit_baseline_tile_ema,
    write_tile_ema_json,
)


DEFAULT_PROFILE_JSON = (
    EXPERIMENT_DIR / "Model_Layer_Profile" / "forward_ok" / "yolov8n_1920_1080_ceil_fused.json"
)

OBJECTIVES = ("ema-opt", "fps-opt", "max-dram-saving")
SELECTION_POLICIES = ("recommended-only", "recommended+conditional")

SELECTED_FIELDS = [
    "rank",
    "configuration_id",
    "segment_id",
    "segment_type",
    "topology",
    "execution_modules",
    "concat_mode",
    "selected_overlap_policy",
    "overlap_pattern",
    "d_ic",
    "policy_layer_count",
    "recompute_extra_macs",
    "effective_macs",
    "trace_compute_cycles",
    "trace_peak_live_B",
    "fallback_applied",
    "status",
    "objective_score_B",
    "objective_score",
    "objective_unit",
    "baseline_latency_cycles",
    "configuration_latency_cycles",
    "estimated_cycle_saving",
    "estimated_dram_saving_B",
    "estimated_dram_saving_ratio",
    "baseline_layerwise_read_write_B",
    "fused_segment_read_write_B",
    "peak_high_ii_budget_ratio",
    "required_fm_buffer_high_ii_kb",
    "selected_peak_high_budget_ratio",
    "required_fm_buffer_high_selected_kb",
    "tile_recommendation",
    "reason",
]

CANDIDATE_FIELDS = [
    "configuration_id",
    "segment_id",
    "segment_type",
    "topology",
    "execution_modules",
    "concat_mode",
    "selected_overlap_policy",
    "overlap_pattern",
    "d_ic",
    "policy_layer_count",
    "recompute_extra_macs",
    "effective_macs",
    "trace_compute_cycles",
    "trace_peak_live_B",
    "fallback_applied",
    "status",
    "eligible",
    "objective_score_B",
    "objective_score",
    "objective_unit",
    "baseline_latency_cycles",
    "configuration_latency_cycles",
    "estimated_cycle_saving",
    "estimated_dram_saving_B",
    "estimated_dram_saving_ratio",
    "baseline_layerwise_read_write_B",
    "fused_segment_read_write_B",
    "peak_high_ii_budget_ratio",
    "required_fm_buffer_high_ii_kb",
    "selected_peak_high_budget_ratio",
    "required_fm_buffer_high_selected_kb",
    "ineligibility_reason",
]

COMPARISON_FIELDS = [
    "selection_objective",
    "selection_policy",
    "ema_model",
    "baseline_tile_mode",
    "hardware_config",
    "baseline_latency_ms",
    "fusion_latency_ms",
    "speedup",
    "latency_reduction_ratio",
    "baseline_dram_bytes",
    "fusion_dram_bytes",
    "dram_reduction_ratio",
    "baseline_fps",
    "fusion_fps",
    "target_fps",
    "baseline_real_time_pass",
    "fusion_real_time_pass",
    "baseline_bottleneck",
    "fusion_bottleneck",
    "baseline_execution_units",
    "fusion_execution_units",
]


def _fmt_float(value, digits: int = 6) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isinf(number):
        return "inf"
    return f"{number:.{digits}f}"


def _fmt_int(value) -> str:
    try:
        return str(int(value))
    except (TypeError, ValueError):
        return str(value)


def _objective_unit(objective: str) -> str:
    return "cycles" if objective == "fps-opt" else "B"


def _allowed_statuses(policy: str) -> set[str]:
    if policy == "recommended-only":
        return STRICT_STATUSES
    if policy == "recommended+conditional":
        return SELECTABLE_STATUSES
    raise ValueError(f"Unsupported optimizer selection policy: {policy}")


def _activation_saving(row: dict) -> int:
    """Use incremental standalone-module savings for normalized SALF rows.

    Legacy, wholly unannotated callers retain their original cost contract.
    The public optimizer rejects mixed contracts rather than combining them.
    """
    if "estimated_activation_ema_saving_B" in row:
        value = parse_int_or_none(row["estimated_activation_ema_saving_B"])
        if value is None:
            raise ValueError("Invalid normalized activation EMA saving")
        return value
    return parse_int_or_none(row.get("estimated_dram_saving_B")) or 0


def _score_row(row: dict, objective: str) -> int:
    if objective in {"ema-opt", "max-dram-saving"}:
        return _activation_saving(row)
    if objective == "fps-opt":
        value = parse_int_or_none(row.get("estimated_cycle_saving"))
        if value is None:
            raise ValueError(
                "fps-opt requires hardware-aware cycle annotation; call "
                "annotate_stage2_fps_costs() before optimization"
            )
        return value
    raise ValueError(f"Unsupported objective: {objective}")


def annotate_stage2_fps_costs(
    rows: list[dict],
    demands_by_module: dict[int, dict],
    hw,
    *,
    baseline_activation_by_module: dict[int, int] | None = None,
    baseline_configurations_by_module: dict[int, dict] | None = None,
) -> list[dict]:
    """Attach additive full-plan cycle savings to every q configuration.

    The complete plan latency is the sum of its execution-unit latencies.
    Replacing covered singleton modules with one fused configuration therefore
    saves ``sum(baseline module cycles) - configuration cycles``. Maximizing
    these savings over non-overlapping configurations is exactly equivalent to
    minimizing total plan cycles under the current sequential-unit model.
    """

    baseline_rows = build_baseline_module_rows(demands_by_module, hw=hw)
    baseline_cycles = {
        int(row["start_module"]): math.ceil(float(row["latency_s"]) * hw.freq_hz)
        for row in baseline_rows
    }
    for module_id, configuration in (baseline_configurations_by_module or {}).items():
        if execution_module_ids_from_stage2_row(configuration) != [module_id]:
            raise ValueError("Standalone baseline configuration must own one module")
        modeled = build_fused_segment_rows(
            [configuration], demands_by_module=demands_by_module, hw=hw,
            selection_policy="all", non_overlapping=False)
        if len(modeled) != 1:
            raise ValueError("Missing registered standalone configuration cost")
        baseline_cycles[module_id] = math.ceil(float(modeled[0]["latency_s"]) * hw.freq_hz)
    if baseline_activation_by_module is None:
        baseline_activation = {
            module_id: int(demands_by_module[module_id]["act_bytes"])
            for module_id in demands_by_module
        }
    else:
        missing = set(demands_by_module) - set(baseline_activation_by_module)
        if missing:
            raise ValueError(
                "module-level activation baseline is incomplete: "
                + ",".join(f"M{module_id}" for module_id in sorted(missing))
            )
        baseline_activation = {
            module_id: int(baseline_activation_by_module[module_id])
            for module_id in demands_by_module
        }
    baseline_macs = {
        module_id: int(demands_by_module[module_id]["macs"])
        for module_id in demands_by_module
    }
    complete_baseline_cycles = sum(baseline_cycles.values())
    complete_baseline_activation = sum(baseline_activation.values())
    complete_baseline_macs = sum(baseline_macs.values())
    annotated = []
    for original in rows:
        row = dict(original)
        execution_modules = execution_module_ids_from_stage2_row(row)
        covered_baseline_cycles = sum(
            baseline_cycles.get(module_id, 0) for module_id in execution_modules
        )
        covered_baseline_activation = sum(
            baseline_activation.get(module_id, 0) for module_id in execution_modules
        )
        covered_baseline_macs = sum(
            baseline_macs.get(module_id, 0) for module_id in execution_modules
        )
        configuration_activation = parse_int_or_none(
            row.get("trace_activation_ema_B")
        )
        if configuration_activation is None:
            configuration_activation = parse_int_or_none(
                row.get("fused_segment_read_write_B")
            )
        configuration_macs = parse_int_or_none(row.get("effective_macs"))
        fused = build_fused_segment_rows(
            [row],
            demands_by_module=demands_by_module,
            hw=hw,
            selection_policy="all",
            non_overlapping=False,
        )
        configuration_cycles = (
            math.ceil(float(fused[0]["latency_s"]) * hw.freq_hz)
            if fused
            else math.inf
        )
        cycle_saving = (
            covered_baseline_cycles - configuration_cycles
            if not math.isinf(configuration_cycles)
            else -math.inf
        )
        row.update(
            {
                "baseline_latency_cycles": covered_baseline_cycles,
                "configuration_latency_cycles": (
                    "-" if math.isinf(configuration_cycles) else int(configuration_cycles)
                ),
                "estimated_cycle_saving": (
                    "-" if math.isinf(cycle_saving) else int(cycle_saving)
                ),
                "fps_cost_hardware": hw.name,
                "fps_cost_model": "additive_sequential_execution_unit_cycles",
                "complete_network_baseline_cycles": complete_baseline_cycles,
                "covered_baseline_activation_ema_B": covered_baseline_activation,
                "configuration_activation_ema_B": (
                    "-" if configuration_activation is None else configuration_activation
                ),
                "estimated_activation_ema_saving_B": (
                    "-"
                    if configuration_activation is None
                    else covered_baseline_activation - configuration_activation
                ),
                "covered_baseline_macs": covered_baseline_macs,
                "configuration_effective_macs": (
                    "-" if configuration_macs is None else configuration_macs
                ),
                "estimated_effective_mac_saving": (
                    "-"
                    if configuration_macs is None
                    else covered_baseline_macs - configuration_macs
                ),
                "complete_network_baseline_activation_ema_B": complete_baseline_activation,
                "complete_network_baseline_macs": complete_baseline_macs,
                "fps_cost_clock_hz": hw.freq_hz,
            }
        )
        annotated.append(row)
    return annotated


def _fps_contract_from_rows(
    rows: list[dict],
    *,
    minimum_fps: float,
    clock_hz: float | None,
) -> tuple[int, float, int, int]:
    if minimum_fps <= 0:
        raise ValueError("minimum_fps must be positive")
    baseline_values = {
        parse_int_or_none(row.get("complete_network_baseline_cycles"))
        for row in rows
    }
    baseline_values.discard(None)
    if len(baseline_values) != 1:
        raise ValueError(
            "FPS-constrained selection requires one complete-network baseline "
            "cycle count from annotate_stage2_fps_costs()"
        )
    baseline_cycles = int(next(iter(baseline_values)))

    if clock_hz is None:
        clock_values = {
            parse_float_or_none(row.get("fps_cost_clock_hz")) for row in rows
        }
        clock_values.discard(None)
        if len(clock_values) != 1:
            raise ValueError(
                "FPS-constrained selection requires one hardware clock rate"
            )
        clock_hz = float(next(iter(clock_values)))
    if clock_hz <= 0:
        raise ValueError("clock_hz must be positive")

    maximum_cycles = math.floor(clock_hz / minimum_fps)
    required_cycle_saving = max(0, baseline_cycles - maximum_cycles)
    return baseline_cycles, clock_hz, maximum_cycles, required_cycle_saving


def _state_tie_key(state: dict) -> tuple:
    return (
        state["dram_saving"],
        state["cycle_saving"],
        _sort_key_for_tie(state["rows"]),
    )


def _prune_partition_frontier(states: list[dict]) -> list[dict]:
    """Retain nondominated (DRAM saving, cycle saving) partitions."""
    best_by_point: dict[tuple[int, int], dict] = {}
    for state in states:
        point = (state["dram_saving"], state["cycle_saving"])
        incumbent = best_by_point.get(point)
        if incumbent is None or _state_tie_key(state) > _state_tie_key(incumbent):
            best_by_point[point] = state

    ordered = sorted(
        best_by_point.values(),
        key=lambda state: (
            -state["dram_saving"],
            -state["cycle_saving"],
            _sort_key_for_tie(state["rows"]),
        ),
    )
    frontier: list[dict] = []
    best_cycles = -math.inf
    for state in ordered:
        if state["cycle_saving"] <= best_cycles:
            continue
        frontier.append(state)
        best_cycles = state["cycle_saving"]
    return frontier


def _optimize_with_fps_constraint(
    rows: list[dict],
    *,
    objective: str,
    selection_policy: str,
    minimum_fps: float,
    clock_hz: float | None,
) -> list[dict]:
    (
        baseline_cycles,
        resolved_clock_hz,
        maximum_cycles,
        required_cycle_saving,
    ) = _fps_contract_from_rows(
        rows,
        minimum_fps=minimum_fps,
        clock_hz=clock_hz,
    )

    candidates = []
    for row in rows:
        if str(row.get("status", "")) not in _allowed_statuses(selection_policy):
            continue
        start, end, execution_modules = _candidate_interval(row)
        if not execution_modules:
            continue
        dram_saving = _activation_saving(row)
        cycle_saving = parse_int_or_none(row.get("estimated_cycle_saving"))
        if cycle_saving is None:
            raise ValueError(
                "FPS-constrained selection requires cycle annotations from "
                "annotate_stage2_fps_costs()"
            )
        # A configuration may be necessary for the throughput constraint even
        # when it does not reduce activation traffic. Configurations that
        # improve neither objective cannot contribute to an optimal partition.
        if dram_saving <= 0 and cycle_saving <= 0:
            continue
        candidates.append(
            {
                "row": row,
                "start": start,
                "end": end,
                "dram_saving": dram_saving,
                "cycle_saving": cycle_saving,
            }
        )

    candidates.sort(
        key=lambda item: (
            item["end"],
            item["start"],
            -item["dram_saving"],
            -item["cycle_saving"],
            str(item["row"].get("configuration_id", "")),
        )
    )
    ends = [item["end"] for item in candidates]
    previous = [
        bisect_left(ends, item["start"]) - 1 for item in candidates
    ]
    empty = {"dram_saving": 0, "cycle_saving": 0, "rows": []}
    dp: list[list[dict]] = [[empty]]
    for index, item in enumerate(candidates):
        skip_states = dp[index]
        prev_index = previous[index]
        source_states = dp[prev_index + 1] if prev_index >= 0 else [empty]
        take_states = [
            {
                "dram_saving": state["dram_saving"] + item["dram_saving"],
                "cycle_saving": state["cycle_saving"] + item["cycle_saving"],
                "rows": [*state["rows"], item["row"]],
            }
            for state in source_states
        ]
        dp.append(_prune_partition_frontier([*skip_states, *take_states]))

    feasible = [
        state
        for state in dp[-1]
        if state["cycle_saving"] >= required_cycle_saving
        and baseline_cycles - state["cycle_saving"] <= maximum_cycles
    ]
    if not feasible:
        best_cycles = max(
            (state["cycle_saving"] for state in dp[-1]),
            default=0,
        )
        best_fps = resolved_clock_hz / max(1, baseline_cycles - best_cycles)
        raise ValueError(
            "No complete YOLOv8n partition satisfies the modeled minimum FPS "
            f"({best_fps:.3f} < {minimum_fps:.3f})"
        )

    if objective in {"ema-opt", "max-dram-saving"}:
        selected_state = max(
            feasible,
            key=lambda state: (
                state["dram_saving"],
                state["cycle_saving"],
                _sort_key_for_tie(state["rows"]),
            ),
        )
    elif objective == "fps-opt":
        selected_state = max(
            feasible,
            key=lambda state: (
                state["cycle_saving"],
                state["dram_saving"],
                _sort_key_for_tie(state["rows"]),
            ),
        )
    else:
        raise ValueError(f"Unsupported objective: {objective}")

    selected = list(selected_state["rows"])
    selected.sort(key=lambda row: _candidate_interval(row)[:2])
    return selected


def _prune_aggregate_roofline_frontier(states: list[dict]) -> list[dict]:
    """Retain nondominated activation- and effective-MAC-saving states."""
    best_by_point = {}
    for state in states:
        point = (state["activation_saving"], state["mac_saving"])
        incumbent = best_by_point.get(point)
        if incumbent is None or _sort_key_for_tie(state["rows"]) > _sort_key_for_tie(
            incumbent["rows"]
        ):
            best_by_point[point] = state
    ordered = sorted(
        best_by_point.values(),
        key=lambda state: (-state["activation_saving"], -state["mac_saving"]),
    )
    frontier = []
    best_mac_saving = -math.inf
    for state in ordered:
        if state["mac_saving"] <= best_mac_saving:
            continue
        frontier.append(state)
        best_mac_saving = state["mac_saving"]
    return frontier


def _optimize_with_aggregate_activation_roofline(
    rows: list[dict],
    *,
    objective: str,
    selection_policy: str,
    minimum_fps: float,
    hardware,
    admission_mode: str,
) -> list[dict]:
    """Select a partition using a complete-network compute or roofline limit."""
    if hardware is None:
        raise ValueError("aggregate activation roofline requires a hardware config")
    if admission_mode not in {"bandwidth-constrained", "compute-only"}:
        raise ValueError(f"Unsupported FPS admission mode: {admission_mode}")
    baseline_activation_values = {
        parse_int_or_none(row.get("complete_network_baseline_activation_ema_B"))
        for row in rows
    }
    baseline_mac_values = {
        parse_int_or_none(row.get("complete_network_baseline_macs")) for row in rows
    }
    baseline_activation_values.discard(None)
    baseline_mac_values.discard(None)
    if len(baseline_activation_values) != 1 or len(baseline_mac_values) != 1:
        raise ValueError("aggregate roofline requires one complete-network baseline")
    baseline_activation = int(next(iter(baseline_activation_values)))
    baseline_macs = int(next(iter(baseline_mac_values)))

    candidates = []
    for row in rows:
        if str(row.get("status", "")) not in _allowed_statuses(selection_policy):
            continue
        start, end, execution_modules = _candidate_interval(row)
        if not execution_modules:
            continue
        activation_saving = parse_int_or_none(
            row.get("estimated_activation_ema_saving_B")
        )
        mac_saving = parse_int_or_none(row.get("estimated_effective_mac_saving"))
        if activation_saving is None or mac_saving is None:
            continue
        if activation_saving <= 0 and mac_saving <= 0:
            continue
        candidates.append(
            {
                "row": row,
                "start": start,
                "end": end,
                "activation_saving": activation_saving,
                "mac_saving": mac_saving,
            }
        )
    candidates.sort(
        key=lambda item: (
            item["end"], item["start"], -item["activation_saving"], -item["mac_saving"]
        )
    )
    ends = [item["end"] for item in candidates]
    previous = [bisect_left(ends, item["start"]) - 1 for item in candidates]
    empty = {"activation_saving": 0, "mac_saving": 0, "rows": []}
    dp = [[empty]]
    for index, item in enumerate(candidates):
        source = dp[previous[index] + 1] if previous[index] >= 0 else [empty]
        take = [
            {
                "activation_saving": state["activation_saving"]
                + item["activation_saving"],
                "mac_saving": state["mac_saving"] + item["mac_saving"],
                "rows": [*state["rows"], item["row"]],
            }
            for state in source
        ]
        dp.append(_prune_aggregate_roofline_frontier([*dp[index], *take]))

    def timing(state: dict) -> tuple[float, int, int]:
        activation = baseline_activation - state["activation_saving"]
        macs = baseline_macs - state["mac_saving"]
        compute_time = macs / hardware.compute_rate_macs_per_s
        latency = (
            compute_time
            if admission_mode == "compute-only"
            else max(activation / hardware.memory_rate_Bps, compute_time)
        )
        return (1.0 / latency if latency else math.inf), activation, macs

    feasible = [state for state in dp[-1] if timing(state)[0] + 1e-12 >= minimum_fps]
    if not feasible:
        best_fps = max((timing(state)[0] for state in dp[-1]), default=0.0)
        raise ValueError(
            "No complete YOLOv8n partition satisfies the "
            f"{admission_mode} minimum FPS ({best_fps:.3f} < {minimum_fps:.3f})"
        )
    if objective in {"ema-opt", "max-dram-saving"}:
        selected_state = max(
            feasible,
            key=lambda state: (
                state["activation_saving"],
                timing(state)[0],
                _sort_key_for_tie(state["rows"]),
            ),
        )
    elif objective == "fps-opt":
        selected_state = max(
            feasible,
            key=lambda state: (
                timing(state)[0],
                state["activation_saving"],
                _sort_key_for_tie(state["rows"]),
            ),
        )
    else:
        raise ValueError(f"Unsupported objective: {objective}")
    selected = list(selected_state["rows"])
    selected.sort(key=lambda row: _candidate_interval(row)[:2])
    return selected


def _candidate_interval(row: dict) -> tuple[int, int, list[int]]:
    execution_modules = execution_module_ids_from_stage2_row(row)
    if not execution_modules:
        return math.inf, -1, []
    return min(execution_modules), max(execution_modules), execution_modules


def _eligible_candidate(row: dict, objective: str, policy: str) -> tuple[bool, str, int]:
    status = str(row.get("status", ""))
    if status not in _allowed_statuses(policy):
        return False, f"status={status} not allowed by {policy}", 0

    score = _score_row(row, objective)
    if score <= 0:
        return False, "non-positive estimated DRAM saving", score

    _, _, execution_modules = _candidate_interval(row)
    if not execution_modules:
        return False, "empty execution module set", score

    return True, "-", score


def _sort_key_for_tie(rows: list[dict]) -> tuple:
    # Prefer fewer selected units when total saving is tied, then larger covered
    # module count, then lower fused traffic. This keeps the selected set simple
    # without changing the primary EMA objective.
    covered = set()
    fused_b = 0
    ids = []
    strategy_preference = 0
    strategy_effective_macs = 0
    for row in rows:
        covered.update(execution_module_ids_from_stage2_row(row))
        fused_b += parse_int_or_none(row.get("fused_segment_read_write_B")) or 0
        ids.append(str(row.get("segment_id", "")))
        policy = str(row.get("selected_overlap_policy", row.get("overlap_policy", "")))
        layer_count = parse_int_or_none(row.get("policy_layer_count")) or 0
        d_ic = parse_int_or_none(row.get("d_ic")) or 0
        strategy_effective_macs += parse_int_or_none(row.get("effective_macs")) or 0
        # With equal EMA, prefer less recomputation: II, then the shallowest
        # IC prefix, then homogeneous IC.
        if policy == "II":
            strategy_preference += layer_count + 1
        elif policy == "IC_PREFIX_II":
            strategy_preference += max(layer_count - d_ic, 0)
    return (
        -len(rows),
        len(covered),
        -fused_b,
        -strategy_effective_macs,
        strategy_preference,
        tuple(ids),
    )


def _better_solution(left: tuple[int, list[dict]], right: tuple[int, list[dict]]) -> tuple[int, list[dict]]:
    left_score, left_rows = left
    right_score, right_rows = right
    if left_score != right_score:
        return left if left_score > right_score else right
    return left if _sort_key_for_tie(left_rows) >= _sort_key_for_tie(right_rows) else right


def optimize_stage2_segments(
    rows: list[dict],
    *,
    objective: str = "max-dram-saving",
    selection_policy: str = "recommended+conditional",
    minimum_fps: float | None = None,
    clock_hz: float | None = None,
    fps_model: str = "additive-unit-roofline",
    fps_admission_mode: str = "bandwidth-constrained",
    hardware=None,
) -> list[dict]:
    """Select non-overlapping Stage 2 rows that maximize the objective.

    The current YOLO module-level candidates are intervals over top-level
    execution modules. Weighted interval scheduling gives an exact optimum for
    these interval candidates while allowing shorter fallback segments when a
    maximal segment does not fit the buffer budget.
    """

    if minimum_fps is not None and minimum_fps < 0:
        raise ValueError("minimum_fps must be nonnegative")
    normalized = ["estimated_activation_ema_saving_B" in row for row in rows]
    if any(normalized) and not all(normalized):
        raise ValueError("Cannot mix normalized and legacy activation EMA savings")
    if any(normalized):
        for row in rows:
            _activation_saving(row)

    # The cost model and tie-breaking must not change when FPS admission is
    # disabled. Zero/None removes only the aggregate model's feasibility gate.
    if fps_model == "aggregate-activation-roofline":
        return _optimize_with_aggregate_activation_roofline(
            rows,
            objective=objective,
            selection_policy=selection_policy,
            minimum_fps=minimum_fps or 0.0,
            hardware=hardware,
            admission_mode=fps_admission_mode,
        )
    if minimum_fps is not None and minimum_fps > 0:
        if fps_model != "additive-unit-roofline":
            raise ValueError(f"Unsupported FPS model: {fps_model}")
        return _optimize_with_fps_constraint(
            rows,
            objective=objective,
            selection_policy=selection_policy,
            minimum_fps=minimum_fps,
            clock_hz=clock_hz,
        )

    candidates = []
    for row in rows:
        eligible, _, score = _eligible_candidate(row, objective, selection_policy)
        if not eligible:
            continue
        start, end, execution_modules = _candidate_interval(row)
        if not execution_modules:
            continue
        candidates.append(
            {
                "row": row,
                "start": start,
                "end": end,
                "score": score,
            }
        )

    candidates.sort(
        key=lambda item: (
            item["end"],
            item["start"],
            -item["score"],
            str(item["row"].get("segment_id", "")),
        )
    )
    if not candidates:
        return []

    starts = [item["start"] for item in candidates]
    ends = [item["end"] for item in candidates]

    # p[j] is the last candidate index ending before candidate j starts.
    previous = []
    for item in candidates:
        previous.append(bisect_left(ends, item["start"]) - 1)

    dp: list[tuple[int, list[dict]]] = [(0, [])]
    for index, item in enumerate(candidates):
        skip = dp[index]
        prev_index = previous[index]
        prev_solution = dp[prev_index + 1] if prev_index >= 0 else (0, [])
        take = (
            prev_solution[0] + item["score"],
            [*prev_solution[1], item["row"]],
        )
        dp.append(_better_solution(skip, take))

    selected = dp[-1][1]
    selected.sort(key=lambda row: _candidate_interval(row)[:2])
    return selected


def build_optimized_execution_plan(
    selected_stage2_rows: list[dict],
    demands_by_module: dict[int, dict],
    hw,
) -> list[dict]:
    """Compatibility wrapper for callers using the original optimizer API."""

    return build_execution_plan_from_selected_segments(
        selected_stage2_rows,
        demands_by_module,
        hw,
    )


def _format_selected_rows(selected_rows: list[dict], objective: str) -> list[dict]:
    out = []
    for rank, row in enumerate(selected_rows, start=1):
        execution_modules = execution_module_ids_from_stage2_row(row)
        out.append(
            {
                "rank": rank,
                "configuration_id": row.get("configuration_id", row.get("segment_id", "")),
                "segment_id": row.get("segment_id", ""),
                "segment_type": row.get("segment_type", ""),
                "topology": row.get("topology", ""),
                "execution_modules": module_list(execution_modules),
                "concat_mode": row.get("concat_mode", "-"),
                "selected_overlap_policy": row.get("selected_overlap_policy", row.get("overlap_policy", "")),
                "overlap_pattern": row.get("overlap_pattern", row.get("overlap_policy", "")),
                "d_ic": row.get("d_ic", "-"),
                "policy_layer_count": row.get("policy_layer_count", "-"),
                "recompute_extra_macs": row.get("recompute_extra_macs", "-"),
                "effective_macs": row.get("effective_macs", "-"),
                "trace_compute_cycles": row.get("trace_compute_cycles", "-"),
                "trace_peak_live_B": row.get("trace_peak_live_B", "-"),
                "fallback_applied": row.get("fallback_applied", ""),
                "status": row.get("status", ""),
                "objective_score_B": (
                    "-" if objective == "fps-opt" else _fmt_int(_score_row(row, objective))
                ),
                "objective_score": _fmt_int(_score_row(row, objective)),
                "objective_unit": _objective_unit(objective),
                "baseline_latency_cycles": row.get("baseline_latency_cycles", "-"),
                "configuration_latency_cycles": row.get("configuration_latency_cycles", "-"),
                "estimated_cycle_saving": row.get("estimated_cycle_saving", "-"),
                "estimated_dram_saving_B": row.get("estimated_dram_saving_B", ""),
                "estimated_dram_saving_ratio": row.get("estimated_dram_saving_ratio", ""),
                "baseline_layerwise_read_write_B": row.get("baseline_layerwise_read_write_B", ""),
                "fused_segment_read_write_B": row.get("fused_segment_read_write_B", ""),
                "peak_high_ii_budget_ratio": row.get("peak_high_ii_budget_ratio", ""),
                "required_fm_buffer_high_ii_kb": row.get("required_fm_buffer_high_ii_kb", ""),
                "selected_peak_high_budget_ratio": row.get(
                    "selected_peak_high_budget_ratio",
                    row.get("peak_high_ii_budget_ratio", ""),
                ),
                "required_fm_buffer_high_selected_kb": row.get(
                    "required_fm_buffer_high_selected_kb",
                    row.get("required_fm_buffer_high_ii_kb", ""),
                ),
                "tile_recommendation": row.get("tile_recommendation", ""),
                "reason": row.get("reason", ""),
            }
        )
    return out


def _format_candidate_rows(rows: list[dict], objective: str, selection_policy: str) -> list[dict]:
    out = []
    for row in rows:
        eligible, reason, score = _eligible_candidate(row, objective, selection_policy)
        execution_modules = execution_module_ids_from_stage2_row(row)
        out.append(
            {
                "configuration_id": row.get("configuration_id", row.get("segment_id", "")),
                "segment_id": row.get("segment_id", ""),
                "segment_type": row.get("segment_type", ""),
                "topology": row.get("topology", ""),
                "execution_modules": module_list(execution_modules),
                "concat_mode": row.get("concat_mode", "-"),
                "selected_overlap_policy": row.get("selected_overlap_policy", row.get("overlap_policy", "")),
                "overlap_pattern": row.get("overlap_pattern", row.get("overlap_policy", "")),
                "d_ic": row.get("d_ic", "-"),
                "policy_layer_count": row.get("policy_layer_count", "-"),
                "recompute_extra_macs": row.get("recompute_extra_macs", "-"),
                "effective_macs": row.get("effective_macs", "-"),
                "trace_compute_cycles": row.get("trace_compute_cycles", "-"),
                "trace_peak_live_B": row.get("trace_peak_live_B", "-"),
                "fallback_applied": row.get("fallback_applied", ""),
                "status": row.get("status", ""),
                "eligible": "yes" if eligible else "no",
                "objective_score_B": "-" if objective == "fps-opt" else _fmt_int(score),
                "objective_score": _fmt_int(score),
                "objective_unit": _objective_unit(objective),
                "baseline_latency_cycles": row.get("baseline_latency_cycles", "-"),
                "configuration_latency_cycles": row.get("configuration_latency_cycles", "-"),
                "estimated_cycle_saving": row.get("estimated_cycle_saving", "-"),
                "estimated_dram_saving_B": row.get("estimated_dram_saving_B", ""),
                "estimated_dram_saving_ratio": row.get("estimated_dram_saving_ratio", ""),
                "baseline_layerwise_read_write_B": row.get("baseline_layerwise_read_write_B", ""),
                "fused_segment_read_write_B": row.get("fused_segment_read_write_B", ""),
                "peak_high_ii_budget_ratio": row.get("peak_high_ii_budget_ratio", ""),
                "required_fm_buffer_high_ii_kb": row.get("required_fm_buffer_high_ii_kb", ""),
                "selected_peak_high_budget_ratio": row.get(
                    "selected_peak_high_budget_ratio",
                    row.get("peak_high_ii_budget_ratio", ""),
                ),
                "required_fm_buffer_high_selected_kb": row.get(
                    "required_fm_buffer_high_selected_kb",
                    row.get("required_fm_buffer_high_ii_kb", ""),
                ),
                "ineligibility_reason": reason,
            }
        )
    return out


def _format_comparison_with_objective(row: dict, objective: str, selection_policy: str, hw_name: str) -> dict:
    out = _format_comparison(row, selection_policy, hw_name)
    out["selection_objective"] = objective
    return out


def _load_or_build_stage2_rows(args) -> tuple[list[dict], str]:
    if args.stage2_csv:
        return read_csv_rows(args.stage2_csv), str(args.stage2_csv)

    rows = build_segment_resource_feasibility(
        args.profile_json,
        tile_h=args.tile_h,
        tile_w=args.tile_w,
        bytes_act=args.bytes_act,
        fm_buffer_kb=args.fm_buffer_kb,
        linear_mode=args.linear_mode,
        concat_mode=args.concat_mode,
        fallback_policy=args.fallback_policy,
    )
    if args.strategy_mode == "enumerate":
        rows = enumerate_strategy_configurations(args.profile_json, rows)
    return rows, "built_from_profile"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Optimize YOLO segment/overlap configurations with a global "
            "non-overlap EMA-opt or FPS-opt objective."
        )
    )
    parser.add_argument("profile_json", nargs="?", type=Path, default=DEFAULT_PROFILE_JSON)
    parser.add_argument("--stage2-csv", default=None, help="Optional Stage 2 candidate CSV. If omitted, build from profile.")
    parser.add_argument("--hardware-config", type=Path, default=DEFAULT_HARDWARE_CONFIG)
    parser.add_argument("--tile-h", type=int, default=16)
    parser.add_argument("--tile-w", type=int, default=16)
    parser.add_argument("--fm-buffer-kb", type=int, default=1536)
    parser.add_argument("--bytes-act", type=int, default=1)
    parser.add_argument("--bytes-w", type=int, default=1)
    parser.add_argument("--count-activation-ops", action="store_true")
    parser.add_argument("--linear-mode", choices=("maximal", "pairs", "all"), default="all")
    parser.add_argument("--concat-mode", choices=CONCAT_MODES, default=DEFAULT_CONCAT_MODE)
    parser.add_argument("--fallback-policy", choices=FALLBACK_POLICIES, default=DEFAULT_FALLBACK_POLICY)
    parser.add_argument(
        "--strategy-mode",
        choices=("enumerate", "selected"),
        default="enumerate",
        help="Enumerate IC/II/hybrid q rows or preserve one legacy selected-policy row.",
    )
    parser.add_argument("--selection-policy", choices=SELECTION_POLICIES, default="recommended+conditional")
    parser.add_argument(
        "--objective",
        choices=OBJECTIVES,
        default="ema-opt",
        help="ema-opt minimizes activation EMA; fps-opt minimizes complete-plan cycles.",
    )
    parser.add_argument(
        "--ema-model",
        choices=("stage2", "tile-trace"),
        default="stage2",
        help=(
            "Activation-traffic model used after segment selection. "
            "'stage2' keeps the aggregate feasibility estimate; 'tile-trace' "
            "replays the complete selected configuration tile by tile."
        ),
    )
    parser.add_argument(
        "--tile-ema-json",
        type=Path,
        default=None,
        help="Optional detailed per-tile EMA trace JSON (requires --ema-model tile-trace).",
    )
    parser.add_argument(
        "--baseline-tile-mode",
        choices=("same-tile", "max-fit"),
        default="max-fit",
        help=(
            "Baseline tile selection used with --ema-model tile-trace. "
            "'same-tile' uses the fusion tile for every singleton module; "
            "'max-fit' selects the largest feasible tile per module under the "
            "same FM-buffer budget."
        ),
    )
    parser.add_argument(
        "--baseline-tile-ema-json",
        type=Path,
        default=None,
        help=(
            "Optional detailed baseline tile-EMA trace JSON "
            "(requires --ema-model tile-trace)."
        ),
    )
    parser.add_argument("--candidate-csv", default=None, help="Optional CSV for all Stage 2 candidates with optimizer eligibility.")
    parser.add_argument("--selected-csv", default=None, help="Optional CSV for optimized selected segments.")
    parser.add_argument("--plan-csv", default=None, help="Optional CSV for optimized mixed execution plan.")
    parser.add_argument("--summary-csv", default=None, help="Optional CSV for baseline/fusion execution summaries.")
    parser.add_argument("--comparison-csv", default=None, help="Optional CSV for baseline-vs-optimized-fusion comparison.")
    return parser.parse_args()


def main():
    args = parse_args()
    hw = load_hardware_config(args.hardware_config)
    stage2_rows, stage2_source = _load_or_build_stage2_rows(args)
    demands_by_module = module_demands_by_id(
        args.profile_json,
        bytes_act=args.bytes_act,
        bytes_w=args.bytes_w,
        count_activation_ops=args.count_activation_ops,
    )
    stage2_rows = annotate_stage2_fps_costs(stage2_rows, demands_by_module, hw)

    selected_rows = optimize_stage2_segments(
        stage2_rows,
        objective=args.objective,
        selection_policy=args.selection_policy,
    )
    baseline_rows = build_baseline_module_rows(demands_by_module, hw=hw)
    fusion_rows = build_optimized_execution_plan(selected_rows, demands_by_module, hw)
    tile_ema = None
    baseline_tile_ema = None
    if args.ema_model == "tile-trace":
        tile_ema = estimate_configuration_tile_ema(
            selected_rows,
            profile_json=args.profile_json,
            tile_h=args.tile_h,
            tile_w=args.tile_w,
            bytes_act=args.bytes_act,
        )
        fusion_rows = apply_tile_ema_to_execution_plan(fusion_rows, tile_ema, hw)
        if args.baseline_tile_mode == "max-fit":
            baseline_tile_ema = estimate_max_fit_baseline_tile_ema(
                profile_json=args.profile_json,
                fm_buffer_kb=args.fm_buffer_kb,
                bytes_act=args.bytes_act,
            )
        else:
            baseline_tile_ema = estimate_configuration_tile_ema(
                [],
                profile_json=args.profile_json,
                tile_h=args.tile_h,
                tile_w=args.tile_w,
                bytes_act=args.bytes_act,
            )
        baseline_rows = apply_tile_ema_to_execution_plan(
            baseline_rows,
            baseline_tile_ema,
            hw,
        )
    elif args.tile_ema_json or args.baseline_tile_ema_json:
        raise SystemExit(
            "--tile-ema-json and --baseline-tile-ema-json require "
            "--ema-model tile-trace"
        )
    baseline_summary = summarize_execution_plan(baseline_rows, hw, case_type="baseline")
    fusion_summary = summarize_execution_plan(fusion_rows, hw, case_type="fusion")
    comparison = compare_baseline_vs_fusion(baseline_rows, fusion_rows, hw)

    selected_table_rows = _format_selected_rows(selected_rows, args.objective)
    summary_rows = [_format_summary(baseline_summary), _format_summary(fusion_summary)]
    comparison_row = _format_comparison_with_objective(
        comparison,
        args.objective,
        args.selection_policy,
        hw.name,
    )
    comparison_row["ema_model"] = args.ema_model
    comparison_row["baseline_tile_mode"] = (
        args.baseline_tile_mode if args.ema_model == "tile-trace" else "profile"
    )

    print(f"Hardware config: {hw.name}")
    print(f"Profile: {args.profile_json}")
    print(f"Stage 2 source: {stage2_source}")
    print(
        "Optimizer: "
        f"objective={args.objective}, selection_policy={args.selection_policy}, "
        f"linear_mode={args.linear_mode}, concat_mode={args.concat_mode}, "
        f"strategy_mode={args.strategy_mode}, fallback_policy={args.fallback_policy}, "
        f"ema_model={args.ema_model}"
    )
    if tile_ema is not None:
        print(
            "Tile-trace activation EMA: "
            f"{tile_ema['total_activation_ema_bytes']} B/image "
            f"across {tile_ema['total_tile_count']} tile events"
        )
        print(
            "Baseline tile-trace activation EMA: "
            f"{baseline_tile_ema['total_activation_ema_bytes']} B/image "
            f"across {baseline_tile_ema['total_tile_count']} tile events "
            f"({args.baseline_tile_mode})"
        )
    print()
    print("Optimized selected Stage 2 segments:")
    if selected_table_rows:
        print_aligned_table(
            selected_table_rows,
            [
                "rank",
                "segment_id",
                "topology",
                "execution_modules",
                "concat_mode",
                "selected_overlap_policy",
                "fallback_applied",
                "status",
                "objective_score",
                "objective_unit",
                "selected_peak_high_budget_ratio",
            ],
            headers={
                "rank": "#",
                "segment_id": "Segment",
                "topology": "Topology",
                "execution_modules": "Exec modules",
                "concat_mode": "Concat mode",
                "selected_overlap_policy": "Policy",
                "fallback_applied": "Fallback",
                "status": "Status",
                "objective_score": "Score",
                "objective_unit": "Unit",
                "selected_peak_high_budget_ratio": "Peak sel/B",
            },
        )
    else:
        print("(none)")

    print("\nExecution summary:")
    print_aligned_table(
        summary_rows,
        SUMMARY_FIELDS,
        headers={
            "case_type": "Case",
            "execution_units": "Units",
            "macs": "MACs",
            "dram_bytes": "DRAM B",
            "latency_ms": "Latency ms",
            "fps": "FPS",
            "target_fps": "Target FPS",
            "real_time_pass": "RT",
            "bottleneck": "Bottleneck",
            "compute_bound_units": "Compute-bound",
            "memory_bound_units": "Memory-bound",
        },
    )

    print("\nBaseline vs optimized fusion:")
    print_aligned_table(
        [comparison_row],
        [
            "baseline_latency_ms",
            "fusion_latency_ms",
            "speedup",
            "latency_reduction_ratio",
            "baseline_dram_bytes",
            "fusion_dram_bytes",
            "dram_reduction_ratio",
            "baseline_fps",
            "fusion_fps",
            "baseline_bottleneck",
            "fusion_bottleneck",
        ],
        headers={
            "baseline_latency_ms": "Base ms",
            "fusion_latency_ms": "Fusion ms",
            "speedup": "Speedup",
            "latency_reduction_ratio": "Latency red.",
            "baseline_dram_bytes": "Base DRAM B",
            "fusion_dram_bytes": "Fusion DRAM B",
            "dram_reduction_ratio": "DRAM red.",
            "baseline_fps": "Base FPS",
            "fusion_fps": "Fusion FPS",
            "baseline_bottleneck": "Base bottleneck",
            "fusion_bottleneck": "Fusion bottleneck",
        },
    )

    if args.candidate_csv:
        write_csv_rows(
            args.candidate_csv,
            _format_candidate_rows(stage2_rows, args.objective, args.selection_policy),
            CANDIDATE_FIELDS,
        )
        print(f"\nWrote candidate CSV: {args.candidate_csv}")
    if args.selected_csv:
        write_csv_rows(args.selected_csv, selected_table_rows, SELECTED_FIELDS)
        print(f"Wrote selected CSV: {args.selected_csv}")
    if args.plan_csv:
        write_csv_rows(
            args.plan_csv,
            [_format_plan_row(row) for row in fusion_rows],
            PLAN_FIELDS,
        )
        print(f"Wrote optimized plan CSV: {args.plan_csv}")
    if args.summary_csv:
        write_csv_rows(args.summary_csv, summary_rows, SUMMARY_FIELDS)
        print(f"Wrote summary CSV: {args.summary_csv}")
    if args.comparison_csv:
        write_csv_rows(args.comparison_csv, [comparison_row], COMPARISON_FIELDS)
        print(f"Wrote comparison CSV: {args.comparison_csv}")
    if args.tile_ema_json and tile_ema is not None:
        write_tile_ema_json(args.tile_ema_json, tile_ema)
        print(f"Wrote tile EMA JSON: {args.tile_ema_json}")
    if args.baseline_tile_ema_json and baseline_tile_ema is not None:
        write_tile_ema_json(args.baseline_tile_ema_json, baseline_tile_ema)
        print(f"Wrote baseline tile EMA JSON: {args.baseline_tile_ema_json}")


if __name__ == "__main__":
    main()
