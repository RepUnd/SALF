"""Compatibility orchestrator for the normalized YOLOv8n SALF flow.

The specialized YOLO Stage 1--3 analytical models remain the numerical source
of truth. This module connects them to the normalized profile and persisted
Stage-4 execution-plan interface. Candidates that require a registered cut
boundary are retained in Stage-2 reports but excluded from fused-unit
selection so their modules follow the complete-partition fallback path.
"""

from __future__ import annotations

import csv
import json
import math
import tempfile
from pathlib import Path
from typing import Any

from salf.stage4_partition_search import (
    ranked_ema_partitions, expanding_ema_partitions, execution_equivalence_key,
    stage4_objective_key,
)
from salf.yolo_cost_contract import hardware_contract, reconcile_units
from salf.run_state import tracked_run
from salf.detect_execution import (
    align_detect_rows, previous_detect_tile_changes, CONTRACT as DETECT_REGION_CONTRACT,
)
from salf.detect_reference import audited_detect_configurations


from common.cost_primitives import (
    compute_bound_bandwidth_gbps,
    required_bandwidth_gbps,
)
from common.boundary_tensor_policy import (
    BOUNDARY_POLICIES,
    DEFAULT_BOUNDARY_POLICY,
)
from model_adapters.yolo import build_yolov8n_salf_profile
from salf.cycle_model.yolo_partition_event_simulator import simulate_yolo_partition, BufferCapacityError
from salf.cycle_model.yolo_stage3_plan_adapter import (
    build_stage4_workloads_from_stage3,
    execution_plan_from_json,
    execution_plan_to_json,
    write_execution_plan,
)
from salf.profile import write_profile
from salf.stage1.module_screening import build_module_screening_report
from model_level.stage1.yolo_pair_structure_candidates import build_pair_structure_candidates
from segment_level.stage2.yolo_module_segment_candidates import build_module_segment_candidates
from salf.implementation_legality import (
    LEGALITY_MODES,
    annotate_yolov8n_candidates,
)
from salf.flat_op.module_lifetime_alignment import (
    align_module_salf_lifetimes,
)
from salf.yolo_behavior_validation import validate_yolov8n_salf_behavior
from segment_level.stage2.yolo_segment_resource_feasibility import (
    build_segment_resource_feasibility,
    enumerate_strategy_configurations,
)
from segment_level.stage3.core.performance_utils import (
    execution_module_ids_from_stage2_row,
    load_hardware_config,
    module_demands_by_id,
)
from segment_level.stage3.estimation.yolo_tile_ema_estimator import (
    estimate_configuration_tile_ema,
)
from segment_level.stage3.selection.yolo_segment_optimizer import (
    annotate_stage2_fps_costs,
    optimize_stage2_segments,
)


class Stage4BufferInfeasible(ValueError):
    """A valid execution plan has no buffer-feasible schedule."""


DEMAND_MODEL_DIR = Path(__file__).resolve().parents[1]
DEFAULT_HARDWARE_CONFIG = (
    DEMAND_MODEL_DIR
    / "segment_level"
    / "stage3"
    / "configs"
    / "yolov8n_impl_6x32x32_250mhz.json"
)
DEFAULT_TRACE_DIR = DEMAND_MODEL_DIR / "hardware_level" / "cycle_model" / "outputs"


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        if not fields:
            return
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def _compact_selected_row(
    row: dict[str, Any],
    *,
    objective: str,
    tile_h: int,
    tile_w: int,
    rank: int,
) -> dict[str, Any]:
    module_ids = execution_module_ids_from_stage2_row(row)
    return {
        "objective": objective,
        "tile_h": tile_h,
        "tile_w": tile_w,
        "rank": rank,
        "configuration_id": row.get("configuration_id", ""),
        "segment_id": row.get("segment_id", ""),
        "segment_type": row.get("segment_type", ""),
        "execution_modules": ",".join(f"M{module_id}" for module_id in module_ids),
        "selected_overlap_policy": row.get("selected_overlap_policy", ""),
        "overlap_pattern": row.get("overlap_pattern", ""),
        "d_ic": row.get("d_ic", ""),
        "policy_layer_count": row.get("policy_layer_count", ""),
        "status": row.get("status", ""),
        "legality_mode": row.get("legality_mode", ""),
        "legality_contract_id": row.get("legality_contract_id", ""),
        "legality_decision": row.get("legality_decision", ""),
        "legality_reason_code": row.get("legality_reason_code", ""),
        "boundary_policy": row.get("boundary_policy", ""),
        "boundary_contract_id": row.get("boundary_contract_id", ""),
        "estimated_dram_saving_B": row.get("estimated_dram_saving_B", ""),
        "estimated_cycle_saving": row.get("estimated_cycle_saving", ""),
        "required_fm_buffer_high_selected_kb": row.get(
            "required_fm_buffer_high_selected_kb", ""
        ),
        "selected_peak_high_B": row.get("selected_peak_high_B", ""),
        "lifetime_contract_id": row.get("lifetime_contract_id", ""),
        "cost_contract_id": row.get("cost_contract_id", ""),
        "strategy_buffer_model": row.get("strategy_buffer_model", ""),
        "trace_activation_ema_B": row.get("trace_activation_ema_B", ""),
        "trace_compute_cycles": row.get("trace_compute_cycles", ""),
        "fused_segment_read_write_B": row.get(
            "fused_segment_read_write_B", ""
        ),
        "fused_input_read_B_no_cache": row.get(
            "fused_input_read_B_no_cache", ""
        ),
        "fused_output_write_B": row.get("fused_output_write_B", ""),
        "baseline_layerwise_read_write_B": row.get(
            "baseline_layerwise_read_write_B", ""
        ),
        "base_macs": row.get("base_macs", ""),
        "recompute_extra_macs": row.get("recompute_extra_macs", ""),
        "effective_macs": row.get("effective_macs", ""),
        "terminal_region_model": row.get("terminal_region_model", ""),
        "raw_detect_execution_contract": row.get("raw_detect_execution_contract", ""),
        "terminal_region_tiles_json": row.get("terminal_region_tiles_json", ""),
    }


def _select_stage4_schedule(
    workloads: list[dict[str, Any]],
    *,
    schedule: str,
    clock_mhz: float,
    fm_buffer_kb: int,
    input_buffer_slots: int,
    output_buffer_slots: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if schedule not in {"auto", "prefetch", "serialized"}:
        raise ValueError(f"Unsupported Stage-4 schedule: {schedule}")
    modes = (True, False) if schedule == "auto" else (schedule == "prefetch",)
    candidates = []
    slot_options = [(input_buffer_slots, output_buffer_slots)]
    if schedule == 'auto' and slot_options[0] != (1, 1):
        slot_options.append((1, 1))
    for prefetch, slots in ((p, s) for p in modes for s in slot_options):
        try:
            item = simulate_yolo_partition(
                workloads,
                clock_mhz=clock_mhz,
                fm_buffer_kb=fm_buffer_kb,
                input_buffer_slots=slots[0],
                output_buffer_slots=slots[1],
                allow_boundary_prefetch=prefetch,
            )
        except BufferCapacityError:
            continue
        candidates.append(item)
    feasible = [item for item in candidates if item["buffer"]["buffer_feasible"]]
    if not feasible:
        raise Stage4BufferInfeasible("No buffer-feasible YOLOv8n Stage-4 schedule was found")
    return min(feasible, key=lambda item: item["total_cycles"]), candidates


@tracked_run
def run_yolov8n_pipeline(
    profile_json: str | Path,
    *,
    hardware_config: str | Path = DEFAULT_HARDWARE_CONFIG,
    trace_dir: str | Path = DEFAULT_TRACE_DIR,
    tile_h: int = 24,
    tile_w: int = 24,
    fm_buffer_kb: int = 1536,
    activation_bits: int = 8,
    weight_bits: int = 8,
    objective: str = "ema-opt",
    minimum_fps: float = 30.0,
    stage3_fps_model: str = "additive-unit-roofline",
    stage3_fps_admission_mode: str = "bandwidth-constrained",
    selection_policy: str = "recommended+conditional",
    schedule: str = "auto",
    stage4_timing_mode: str = "auto",
    legality_mode: str = "analytical",
    boundary_policy: str = DEFAULT_BOUNDARY_POLICY,
    n1_region_accounting: bool = False,
    neck_region_accounting: bool = False,
    require_stage4_minimum_fps: bool = True,
    stage4_partition_limit: int = 64,
    stage4_partition_raw_limit: int = 4096,
    stage4_partition_state_limit: int = 100000,
    input_buffer_slots: int = 2,
    output_buffer_slots: int = 2,
    out_dir: str | Path,
) -> dict[str, Any]:
    """Run the current YOLO module-level SALF stages through one interface."""

    if n1_region_accounting:
        from salf.cycle_model.n1_region_accounting import SUPPORTED_SQUARE_TILES
        if tile_h != tile_w or tile_h not in SUPPORTED_SQUARE_TILES:
            raise ValueError('N1 region accounting requires a validated square tile')
        if stage4_timing_mode != 'analytical':
            raise ValueError('N1 region accounting requires analytical timing mode')

    if neck_region_accounting:
        from salf.cycle_model.n1_region_accounting import SUPPORTED_SQUARE_TILES
        if tile_h != tile_w or tile_h not in SUPPORTED_SQUARE_TILES:
            raise ValueError('Neck region accounting requires a validated square tile')
        if stage4_timing_mode != 'analytical':
            raise ValueError('Neck region accounting requires analytical timing mode')
        if json.loads(Path(profile_json).read_text()).get('dummy_input_shape') != [1,3,640,640]:
            raise ValueError('Neck region accounting requires the 640 INT8 profile')

    if activation_bits != 8 or weight_bits != 8:
        raise ValueError("The current YOLO Stage-4 cost models support 8-bit data")
    if min(
        tile_h,
        tile_w,
        fm_buffer_kb,
        input_buffer_slots,
        output_buffer_slots,
    ) <= 0:
        raise ValueError("tile, buffer, and slot counts must be positive")
    if minimum_fps < 0:
        raise ValueError("minimum_fps must be nonnegative")
    if min(stage4_partition_limit, stage4_partition_raw_limit, stage4_partition_state_limit) < 1:
        raise ValueError('partition search limits must be positive')
    if objective not in {"ema-opt", "fps-opt"}:
        raise ValueError("objective must be 'ema-opt' or 'fps-opt'")
    if legality_mode not in LEGALITY_MODES:
        raise ValueError(f"unsupported SALF legality mode: {legality_mode}")
    if boundary_policy not in BOUNDARY_POLICIES:
        raise ValueError(f"unsupported SALF boundary policy: {boundary_policy}")
    if stage3_fps_model not in {
        "additive-unit-roofline",
        "aggregate-activation-roofline",
    }:
        raise ValueError("unsupported Stage-3 FPS model")
    if stage3_fps_admission_mode not in {"bandwidth-constrained", "compute-only"}:
        raise ValueError("unsupported Stage-3 FPS admission mode")
    if (
        stage3_fps_admission_mode == "compute-only"
        and stage3_fps_model != "aggregate-activation-roofline"
    ):
        raise ValueError("compute-only admission requires the aggregate FPS model")

    source_profile = Path(profile_json)
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    screening_report = build_module_screening_report(
        json.loads(source_profile.read_text()), source=str(source_profile.resolve()))
    unsupported = [row for row in screening_report['modules']
                   if row['structural_support'] != 'supported']
    screening_report['admission_policy'] = 'reject-unsupported-module-no-layer-fallback'
    screening_report['pipeline_admission'] = 'rejected' if unsupported else 'accepted'
    screening_report['rejected_module_ids'] = [row['module_id'] for row in unsupported]
    _write_json(output / "module_screening.json", screening_report)
    if unsupported:
        reasons = '; '.join(
            f"{row['module_id']} ({row['module_type']}): "
            + ','.join(row['reason_codes']) for row in unsupported)
        raise ValueError(
            "Intra-module structural screening rejected the network: " + reasons
            + f". Report: {output / 'module_screening.json'}. "
            "Stopped before candidate generation and resource analysis; "
            "automatic layer-level fallback is not supported. "
            "Any pre-existing downstream results in the output directory are not results of this run."
        )
    hw = load_hardware_config(hardware_config)
    cost_contract = hardware_contract(hw)
    _write_json(output/'cost_contract.json', cost_contract)
    module_support = {row['module_id']: row for row in screening_report['modules']}
    pair_rows = build_pair_structure_candidates(
        source_profile, include_same_type=True, include_boundaries=True,
        module_support=module_support)
    _write_json(output / "inter_module_screening.json", pair_rows)
    screening_rejections = []
    structural_candidates = build_module_segment_candidates(
        source_profile, linear_mode="all", module_support=module_support,
        screening_rejections=screening_rejections)
    _write_json(output / "structural_screening_candidates.json", {
        "candidates": structural_candidates,
        "rejections": screening_rejections,
        "note": "Linear boundaries are recorded in inter_module_screening.json; "
                "this is not a complete-network fallback admission decision.",
    })
    normalized_profile = build_yolov8n_salf_profile(
        source_profile,
        activation_bits=activation_bits,
        weight_bits=weight_bits,
    )
    write_profile(output / "profile.json", normalized_profile)

    base_candidates = build_segment_resource_feasibility(
        source_profile,
        tile_h=tile_h,
        tile_w=tile_w,
        bytes_act=activation_bits // 8,
        fm_buffer_kb=fm_buffer_kb,
        linear_mode="all",
        concat_mode="auto",
        fallback_policy="none",
        boundary_policy=boundary_policy,
        module_support=module_support,
        structural_candidates=structural_candidates,
    )
    base_candidates, legality_certificates = annotate_yolov8n_candidates(
        base_candidates,
        normalized_profile=normalized_profile,
        mode=legality_mode,
    )
    strategy_rows = enumerate_strategy_configurations(source_profile, base_candidates)
    strategy_rows, lifetime_report = align_module_salf_lifetimes(
        source_profile,
        strategy_rows,
        tile_h=tile_h,
        tile_w=tile_w,
        fm_buffer_kib=fm_buffer_kb,
        bytes_act=activation_bits // 8,
    )
    _write_json(output / "lifetime_alignment.json", lifetime_report)
    detect_configs, detect_reference, detect_audit = audited_detect_configurations(
        source_profile.read_text(), tile_h, tile_w, activation_bits // 8)
    _write_json(output / 'detect_region_reference.json', detect_reference)
    _write_json(output / 'detect_region_audit.json', detect_audit)
    if not detect_audit['passed']:
        raise ValueError('Independent raw Detect region audit failed')
    _write_csv(output / 'detect_region_tile_changes.csv', previous_detect_tile_changes(
        json.loads(source_profile.read_text()),strategy_rows,detect_configs,tile_h,tile_w,activation_bits//8))
    strategy_rows = align_detect_rows(strategy_rows, detect_configs)
    _write_csv(output / 'detect_region_changes.csv', [dict(
        configuration_id=row['configuration_id'], d_ic=row['d_ic'],
        old_ema_B=row['pre_region_trace_activation_ema_B'],new_ema_B=row['trace_activation_ema_B'],
        old_cycles=row['pre_region_trace_compute_cycles'],new_cycles=row['trace_compute_cycles'],
        old_recompute_macs=row['pre_region_recompute_extra_macs'],new_recompute_macs=row['recompute_extra_macs'],
        old_policy_assignment=row['pre_region_policy_assignment'],new_policy_assignment=row['policy_assignment'])
        for row in strategy_rows if row.get('segment_type')=='terminal-head'])
    global_peak_kb = math.ceil(
        int(lifetime_report["maximum_fallback_peak_B"]) / 1024
    )
    standalone_admitted = {int(row['module_id']): bool(row['admitted'])
                           for row in lifetime_report['module_fallbacks']}
    demands = module_demands_by_id(
        source_profile,
        bytes_act=activation_bits // 8,
        bytes_w=weight_bits // 8,
    )
    # A module fallback is one top-level execution unit, not a primitive-layer
    # schedule.  Derive its activation traffic with the same global tile and
    # registered module models used by analytical Stage-4 lowering.  This
    # keeps uncovered composite modules (for example SPPF) from inheriting a
    # primitive-layer materialization baseline in Stage 3.
    standalone_baseline = estimate_configuration_tile_ema(
        [],
        profile_json=source_profile,
        tile_h=tile_h,
        tile_w=tile_w,
        bytes_act=activation_bits // 8,
        cycle_output_dir=Path(trace_dir),
        allow_precomputed_cycle_traces=False,
        terminal_configurations=strategy_rows,
    )
    baseline_activation_by_module = {}
    baseline_configurations_by_module = {}
    for unit in standalone_baseline["units"]:
        execution_modules = execution_module_ids_from_stage2_row(unit)
        if len(execution_modules) != 1:
            raise RuntimeError("standalone activation baseline is not module-granular")
        baseline_activation_by_module[execution_modules[0]] = int(
            unit["activation_ema_bytes"]
        )
        if "terminal_configuration" in unit:
            baseline_configurations_by_module[execution_modules[0]] = unit["terminal_configuration"]
    strategy_rows = annotate_stage2_fps_costs(
        strategy_rows,
        demands,
        hw,
        baseline_activation_by_module=baseline_activation_by_module,
        baseline_configurations_by_module=baseline_configurations_by_module,
    )
    selectable_strategy_rows = [
        row
        for row in strategy_rows
        if str(row.get("concat_mode", "")) != "cut-boundary"
        and str(row.get("legality_decision", "accepted")) == "accepted"
    ]
    # Replay still checks buffer feasibility when the throughput threshold is zero.
    fps_gate_enabled = require_stage4_minimum_fps and minimum_fps > 0
    partition_search = {'enabled': False, 'attempts': []}
    if objective == 'fps-opt' or require_stage4_minimum_fps:
        search_path = output / 'stage4_partition_search.json'
        partitions = expanding_ema_partitions(
            selectable_strategy_rows, demands.keys(), selection_policy=selection_policy,
            initial_limit=stage4_partition_limit, raw_limit=stage4_partition_raw_limit,
            state_limit=stage4_partition_state_limit, standalone_admitted=standalone_admitted,
            metadata=partition_search, enumerate_fn=ranked_ema_partitions,
            ranking='estimated-cycle-saving' if objective=='fps-opt' else 'ema',
            seed_ema=objective=='fps-opt')
        partition_search.update(enabled=True, status='searching',
            candidate_limit=stage4_partition_limit,
            evaluation_limit=stage4_partition_limit, unique_evaluations=0,
            equivalent_cache_hits=0, raw_candidates_checked=0,
            equivalence_contract='lowered-workload-equivalence-v1')
        evaluation_cache = {}
        selected = None
        selected_key = None
        partition_search['objective'] = objective
        partition_search['minimum_fps_is_constraint'] = fps_gate_enabled
        partition_search['selection_rule'] = ('maximum-Stage4-FPS-then-minimum-EMA'
            if objective=='fps-opt' else 'first-passing-in-exact-EMA-order')
        with tempfile.TemporaryDirectory(prefix='salf-partition-') as directory:
            trial_path = Path(directory) / 'selected.csv'
            for candidate in partitions:
                compact = [_compact_selected_row(row, objective=objective, tile_h=tile_h,
                           tile_w=tile_w, rank=i) for i, row in enumerate(candidate, 1)]
                _write_csv(trial_path, compact)
                attempt = {'rank': len(partition_search['attempts'])+1,
                           'configuration_ids': [row['configuration_id'] for row in candidate],
                           'activation_ema_B': sum(baseline_activation_by_module.values()) - sum(
                               int(row['estimated_activation_ema_saving_B']) for row in candidate)}
                trial_workloads, _ = build_stage4_workloads_from_stage3(
                    trial_path, profile_json=source_profile, trace_dir=Path(trace_dir),
                    n1_region_accounting=n1_region_accounting,
                    neck_region_accounting=neck_region_accounting,
                    objective=objective, tile_h=tile_h, tile_w=tile_w,
                    fm_buffer_kb=fm_buffer_kb, timing_mode=stage4_timing_mode,
                    allow_empty_selection=True,
                    terminal_configurations=strategy_rows,
                    lifetime_report=lifetime_report,
                    compute_efficiency=hw.compute_efficiency,
                    dram_bytes_per_cycle=hw.memory_rate_Bps / hw.freq_hz)
                reconcile_units(candidate, standalone_baseline['units'], demands,
                                lifetime_report, trial_workloads)
                # Model/structural errors must propagate, never be mistaken for
                # an ordinary infeasible candidate.
                validate_yolov8n_salf_behavior(
                    profile_json=source_profile, stage2_rows=candidate,
                    workloads=trial_workloads, tile_h=tile_h, tile_w=tile_w,
                    fm_buffer_kb=fm_buffer_kb, bytes_act=activation_bits // 8)
                execution_key = execution_equivalence_key(trial_workloads,
                    schedule=schedule, clock_mhz=hw.freq_mhz, fm_buffer_kb=fm_buffer_kb,
                    input_buffer_slots=input_buffer_slots, output_buffer_slots=output_buffer_slots)
                attempt['execution_fingerprint'] = execution_key
                attempt['cache_hit'] = execution_key in evaluation_cache
                if attempt['cache_hit']:
                    cached_rank, outcome = evaluation_cache[execution_key]
                    attempt['equivalent_to_rank'] = cached_rank
                    partition_search['equivalent_cache_hits'] += 1
                else:
                    partition_search['unique_evaluations'] += 1
                    try:
                        replay, _ = _select_stage4_schedule(
                            trial_workloads, schedule=schedule, clock_mhz=hw.freq_mhz,
                            fm_buffer_kb=fm_buffer_kb, input_buffer_slots=input_buffer_slots,
                            output_buffer_slots=output_buffer_slots)
                    except Stage4BufferInfeasible:
                        outcome = dict(accepted=False, reason='buffer')
                    else:
                        accepted = (not fps_gate_enabled or replay['fps'] + 1e-12 >= minimum_fps)
                        outcome = dict(stage4_activation_ema_B=replay['activation_ema_bytes'],
                            accepted=accepted, reason='accepted' if accepted else 'fps',
                            fps=replay['fps'], cycles=replay['total_cycles'],
                            peak_buffer_B=replay['buffer']['peak_live_buffer_B'])
                    evaluation_cache[execution_key] = (attempt['rank'], outcome)
                attempt.update(outcome)
                if 'stage4_activation_ema_B' in attempt:
                    attempt['ranking_ema_matches_replay'] = (
                        attempt['stage4_activation_ema_B'] == attempt['activation_ema_B'])
                    if not attempt['ranking_ema_matches_replay']:
                        raise RuntimeError('Partition ranking EMA differs from Stage-4 replay')
                    key = stage4_objective_key(attempt,objective)
                    if attempt['accepted'] and (selected_key is None or key < selected_key):
                        selected = candidate
                        selected_key = key
                        partition_search['selected_rank'] = attempt['rank']
                        partition_search['selected_fps'] = attempt['fps']
                        partition_search['selected_activation_ema_B'] = attempt['stage4_activation_ema_B']
                partition_search['attempts'].append(attempt)
                partition_search['raw_candidates_checked'] = len(partition_search['attempts'])
                _write_json(search_path, partition_search)
                if selected is not None and objective=='ema-opt':
                    break
                if partition_search['unique_evaluations'] >= stage4_partition_limit:
                    partition_search['enumeration_truncated'] |= (
                        len(partition_search['attempts']) < partition_search['candidate_count'])
                    if partition_search['enumeration_truncated']:
                        partition_search['budget_reason'] = 'unique-evaluation-limit'
                    break
        partition_search['status'] = ('accepted' if selected is not None else
            'budget_exhausted_feasibility_unknown' if partition_search['enumeration_truncated']
            else 'no_feasible_partition_in_admitted_catalog')
        partition_search['feasibility'] = ('feasible' if selected is not None else
            'unknown' if partition_search['enumeration_truncated'] else 'infeasible-in-admitted-catalog')
        partition_search['search_complete'] = not partition_search['enumeration_truncated'] and (
            partition_search['raw_candidates_checked']==partition_search.get('candidate_count',0))
        if objective=='fps-opt' and selected is not None:
            partition_search['status'] = ('accepted-catalog-exhausted' if partition_search['search_complete']
                                         else 'accepted-budget-limited')
        partition_search['optimality_claim'] = ('maximum FPS among Stage-4-verified admissible candidates only'
            if objective=='fps-opt' else 'minimum EMA among Stage-4-verified candidates only')
        _write_json(search_path, partition_search)
        if selected is None:
            raise ValueError('Stage-4 partition search: ' + partition_search['status'])
    elif objective == 'ema-opt':
        partitions, search_metadata = ranked_ema_partitions(
            selectable_strategy_rows, demands.keys(), selection_policy=selection_policy,
            limit=1, state_limit=stage4_partition_state_limit,
            standalone_admitted=standalone_admitted)
        partition_search.update(search_metadata, status='validation-only-selection', enabled=False)
        if not partitions:
            partition_search['status'] = 'no_complete_cover_in_admitted_catalog'
            _write_json(output/'stage4_partition_search.json', partition_search)
            raise ValueError('No complete cover using admitted standalone/fused units')
        selected = partitions[0]
    covered = [module for row in selected for module in execution_module_ids_from_stage2_row(row)]
    if len(covered) != len(set(covered)) or not set(covered) <= set(demands):
        raise ValueError('Selected execution units overlap or have invalid module ownership')
    uncovered = set(demands) - set(covered)
    invalid_fallbacks = sorted(module for module in uncovered if not standalone_admitted[module])
    if invalid_fallbacks:
        raise ValueError(f'Selected partition uses unavailable standalone modules {invalid_fallbacks}; '
                         'this does not prove the admitted catalog infeasible')
    if stage3_fps_model == "aggregate-activation-roofline":
        baseline_activation_values = {
            int(row["complete_network_baseline_activation_ema_B"])
            for row in selectable_strategy_rows
        }
        baseline_mac_values = {
            int(row["complete_network_baseline_macs"])
            for row in selectable_strategy_rows
        }
        if len(baseline_activation_values) != 1 or len(baseline_mac_values) != 1:
            raise RuntimeError("Stage-3 rows disagree on aggregate roofline baselines")
        stage3_baseline_activation_ema_B = next(iter(baseline_activation_values))
        stage3_baseline_effective_macs = next(iter(baseline_mac_values))
        stage3_activation_ema_B = stage3_baseline_activation_ema_B - sum(
            int(row["estimated_activation_ema_saving_B"]) for row in selected
        )
        stage3_effective_macs = stage3_baseline_effective_macs - sum(
            int(row["estimated_effective_mac_saving"]) for row in selected
        )
        baseline_compute_s = (
            stage3_baseline_effective_macs / hw.compute_rate_macs_per_s
        )
        baseline_io_s = stage3_baseline_activation_ema_B / hw.memory_rate_Bps
        stage3_compute_s = stage3_effective_macs / hw.compute_rate_macs_per_s
        stage3_io_s = stage3_activation_ema_B / hw.memory_rate_Bps
        baseline_roofline_latency_s = max(baseline_compute_s, baseline_io_s)
        stage3_roofline_latency_s = max(stage3_compute_s, stage3_io_s)
        baseline_latency_s = (
            baseline_compute_s
            if stage3_fps_admission_mode == "compute-only"
            else baseline_roofline_latency_s
        )
        stage3_latency_s = (
            stage3_compute_s
            if stage3_fps_admission_mode == "compute-only"
            else stage3_roofline_latency_s
        )
        stage3_baseline_cycles = math.ceil(baseline_latency_s * hw.freq_hz)
        stage3_estimated_cycles = math.ceil(stage3_latency_s * hw.freq_hz)
        stage3_cycle_saving = stage3_baseline_cycles - stage3_estimated_cycles
        stage3_estimated_fps = 1.0 / stage3_latency_s
        stage3_compute_fps = 1.0 / stage3_compute_s
        stage3_roofline_fps = 1.0 / stage3_roofline_latency_s
        stage3_required_bandwidth_gbps = required_bandwidth_gbps(
            stage3_activation_ema_B,
            target_fps=minimum_fps,
        )
        stage3_compute_bound_bandwidth_gbps = compute_bound_bandwidth_gbps(
            stage3_activation_ema_B,
            compute_fps=stage3_compute_fps,
        )
    else:
        baseline_cycle_values = {
            int(row["complete_network_baseline_cycles"])
            for row in selectable_strategy_rows
        }
        if len(baseline_cycle_values) != 1:
            raise RuntimeError("Stage-3 rows disagree on complete-network baseline cycles")
        stage3_baseline_cycles = next(iter(baseline_cycle_values))
        stage3_cycle_saving = sum(int(row["estimated_cycle_saving"]) for row in selected)
        stage3_estimated_cycles = stage3_baseline_cycles - stage3_cycle_saving
        stage3_estimated_fps = hw.freq_hz / stage3_estimated_cycles
        stage3_baseline_activation_ema_B = sum(baseline_activation_by_module.values())
        stage3_baseline_effective_macs = sum(row['macs'] for row in demands.values())
        stage3_activation_ema_B = stage3_baseline_activation_ema_B - sum(
            int(row['estimated_activation_ema_saving_B']) for row in selected)
        stage3_effective_macs = stage3_baseline_effective_macs - sum(
            int(row['estimated_effective_mac_saving']) for row in selected)
        stage3_compute_fps = stage3_estimated_fps
        stage3_roofline_fps = stage3_estimated_fps
        stage3_required_bandwidth_gbps = None
        stage3_compute_bound_bandwidth_gbps = None
    compact_selected = [
        _compact_selected_row(
            row,
            objective=objective,
            tile_h=tile_h,
            tile_w=tile_w,
            rank=rank,
        )
        for rank, row in enumerate(selected, start=1)
    ]
    selected_path = output / "stage3_selected_segments.csv"
    _write_csv(output / "stage1_stage2_structural_candidates.csv", base_candidates)
    _write_csv(output / "stage2_strategy_configurations.csv", strategy_rows)
    _write_csv(selected_path, compact_selected)
    legality_report = {
        "schema_version": 1,
        "mode": legality_mode,
        "contract_id": (
            legality_certificates[0]["contract_id"]
            if legality_certificates
            else ""
        ),
        "proof_level": (
            "registered-analytical-model"
            if legality_mode == "analytical"
            else "provisional-pre-rtl-implementation-contract"
        ),
        "is_rtl_validated": False,
        "candidate_count": len(legality_certificates),
        "accepted_candidate_count": sum(
            item["decision"] == "accepted" for item in legality_certificates
        ),
        "rejected_candidate_count": sum(
            item["decision"] == "rejected" for item in legality_certificates
        ),
        "certificates": legality_certificates,
    }
    _write_json(output / "legality_certificates.json", legality_report)

    workloads, plan_metadata = build_stage4_workloads_from_stage3(
        selected_path,
        n1_region_accounting=n1_region_accounting,
        neck_region_accounting=neck_region_accounting,
        profile_json=source_profile,
        trace_dir=Path(trace_dir),
        objective=objective,
        tile_h=tile_h,
        tile_w=tile_w,
        fm_buffer_kb=fm_buffer_kb,
        timing_mode=stage4_timing_mode,
        allow_empty_selection=True,
        terminal_configurations=strategy_rows,
        dram_bytes_per_cycle=hw.memory_rate_Bps / hw.freq_hz,
        lifetime_report=lifetime_report,
        compute_efficiency=hw.compute_efficiency,
    )
    reconciliation = reconcile_units(selected, standalone_baseline['units'], demands,
                                    lifetime_report, workloads)
    plan_metadata['hardware_cost_contract'] = cost_contract
    plan_metadata['neck_region_accounting'] = neck_region_accounting
    behavior_validation = validate_yolov8n_salf_behavior(
        profile_json=source_profile,
        stage2_rows=selected,
        workloads=workloads,
        tile_h=tile_h,
        tile_w=tile_w,
        fm_buffer_kb=fm_buffer_kb,
        bytes_act=activation_bits // 8,
    )
    selected_schedule, schedule_candidates = _select_stage4_schedule(
        workloads,
        schedule=schedule,
        clock_mhz=hw.freq_mhz,
        fm_buffer_kb=fm_buffer_kb,
        input_buffer_slots=input_buffer_slots,
        output_buffer_slots=output_buffer_slots,
    )
    if objective=='fps-opt' and (
        selected_schedule['fps']!=partition_search['selected_fps'] or
        selected_schedule['activation_ema_bytes']!=partition_search['selected_activation_ema_B']):
        raise RuntimeError('Final FPS-opt replay differs from the selected search result')
    selected_schedule["schedule_search"] = {
        "requested": schedule,
        "selected": (
            "prefetch" if selected_schedule["boundary_prefetch_enabled"] else "serialized"
        ),
        "candidates": [
            {
                "schedule": (
                    "prefetch" if item["boundary_prefetch_enabled"] else "serialized"
                ),
                "total_cycles": item["total_cycles"],
                "input_buffer_slots": item['input_buffer_slots'],
                "output_buffer_slots": item['output_buffer_slots'],
                "fps": item["fps"],
                "buffer_feasible": item["buffer"]["buffer_feasible"],
                "peak_live_buffer_B": item["buffer"]["peak_live_buffer_B"],
            }
            for item in schedule_candidates
        ],
    }
    selected_schedule["execution_plan"] = plan_metadata
    if reconciliation['activation_ema_B'] != stage3_activation_ema_B or reconciliation['effective_macs'] != stage3_effective_macs:
        raise ValueError('Complete-network Stage-3/4 cost mismatch')
    reconciliation.update(stage3_estimated_fps=stage3_estimated_fps,
                          stage4_scheduled_fps=selected_schedule['fps'],
                          buffer_model=selected_schedule['buffer']['model'])
    for row, reserved in zip(reconciliation['units'], selected_schedule['buffer']['unit_reservation_B']):
        row['stage4_reserved_buffer_B'] = reserved
        row['extra_dma_slot_reservation_B'] = reserved - row['internal_live_peak_B']
    _write_json(output/'stage3_stage4_cost_reconciliation.json', reconciliation)
    _write_csv(output/'stage3_stage4_cost_reconciliation.csv', reconciliation['units'])

    roundtrip_workloads, roundtrip_metadata = execution_plan_from_json(
        execution_plan_to_json(workloads, plan_metadata)
    )
    roundtrip = simulate_yolo_partition(
        roundtrip_workloads,
        clock_mhz=hw.freq_mhz,
        fm_buffer_kb=fm_buffer_kb,
        input_buffer_slots=selected_schedule['input_buffer_slots'],
        output_buffer_slots=selected_schedule['output_buffer_slots'],
        allow_boundary_prefetch=selected_schedule["boundary_prefetch_enabled"],
    )
    integrated_core = {
        key: value
        for key, value in selected_schedule.items()
        if key not in {"schedule_search", "execution_plan"}
    }
    equivalent = integrated_core == roundtrip and roundtrip_metadata == plan_metadata
    if not equivalent:
        raise RuntimeError("Integrated YOLO lowering differs from standalone replay")
    selected_schedule["standalone_plan_equivalence"] = {
        "verified": True,
        "scope": "complete Stage-4 report and execution-plan metadata",
    }
    stage4_minimum_fps_pass = selected_schedule["fps"] + 1e-12 >= minimum_fps
    if fps_gate_enabled and not stage4_minimum_fps_pass:
        raise ValueError(
            "The Stage-3-admitted partition fails the minimum FPS constraint "
            "during Stage-4 event replay"
        )

    write_execution_plan(output / "stage4_execution_plan.json", workloads, plan_metadata)
    _write_json(output / "stage4_event_replay.json", selected_schedule)
    _write_json(output / "behavior_validation.json", behavior_validation)
    selected_configuration_ids = [row["configuration_id"] for row in compact_selected]
    summary = {
        "model_family": "yolov8n",
        "model_name": "YOLOv8n",
        "pipeline": "normalized-orchestrator-with-specialized-yolo-models",
        "profile_json": str(source_profile.resolve()),
        "hardware_config": str(Path(hardware_config).resolve()),
        "objective": objective,
        "selection_policy": selection_policy,
        "legality_mode": legality_mode,
        "boundary_policy": boundary_policy,
        "n1_region_accounting": n1_region_accounting,
        "n1_region_accounting_contract": plan_metadata.get('n1_region_accounting_contract', 'legacy'),
        "neck_region_accounting": neck_region_accounting,
        "neck_region_accounting_contract": plan_metadata.get('neck_region_accounting_contract', 'legacy'),
        "legality_contract_id": legality_report["contract_id"],
        "legality_proof_level": legality_report["proof_level"],
        "legality_rtl_validated": False,
        "module_screening_contract_id": screening_report['contract_id'],
        "structurally_supported_module_count": screening_report['supported_module_count'],
        "minimum_fps": minimum_fps,
        "stage3_fps_model": stage3_fps_model,
        "stage3_fps_admission_mode": stage3_fps_admission_mode,
        "tile_h": tile_h,
        "tile_w": tile_w,
        "fm_buffer_kb": fm_buffer_kb,
        "activation_bits": activation_bits,
        "weight_bits": weight_bits,
        "global_tile_peak_kb": global_peak_kb,
        "cost_contract_id": cost_contract['contract_id'],
        "stage3_stage4_cost_reconciliation_pass": reconciliation['passed'],
        "global_tile_peak_kb_role": "maximum standalone reference peak; not a global admission gate",
        "standalone_admission_policy": "only selected standalone units must be admitted",
        "disabled_standalone_modules": sorted(m for m, admitted in standalone_admitted.items() if not admitted),
        "selected_standalone_modules": sorted(uncovered),
        "selected_module_cover_verified": True,
        "lifetime_contract_id": lifetime_report["lifetime_contract_id"],
        "lifetime_catalog_key": lifetime_report["catalog"]["catalog_key"],
        "all_module_fallbacks_admitted": lifetime_report[
            "all_module_fallbacks_admitted"
        ],
        "stage1_stage2_candidate_count": len(base_candidates),
        "stage2_strategy_configuration_count": len(strategy_rows),
        "stage2_selectable_configuration_count": len(selectable_strategy_rows),
        "legality_accepted_candidate_count": legality_report[
            "accepted_candidate_count"
        ],
        "legality_rejected_candidate_count": legality_report[
            "rejected_candidate_count"
        ],
        "stage2_cut_boundary_configuration_count": (
            len(strategy_rows) - len(selectable_strategy_rows)
        ),
        "stage3_selected_configuration_count": len(compact_selected),
        "stage3_selected_configuration_ids": selected_configuration_ids,
        "stage3_baseline_cycles": stage3_baseline_cycles,
        "stage3_selected_cycle_saving": stage3_cycle_saving,
        "stage3_estimated_cycles": stage3_estimated_cycles,
        "stage3_estimated_fps": stage3_estimated_fps,
        "stage3_admission_fps": stage3_estimated_fps,
        "stage3_compute_fps": stage3_compute_fps,
        "stage3_roofline_fps": stage3_roofline_fps,
        "stage3_required_bandwidth_gbps_at_minimum_fps": (
            stage3_required_bandwidth_gbps
        ),
        "stage3_compute_bound_bandwidth_gbps": (
            stage3_compute_bound_bandwidth_gbps
        ),
        "stage3_baseline_activation_ema_B": stage3_baseline_activation_ema_B,
        "stage3_activation_ema_B": stage3_activation_ema_B,
        "stage3_baseline_effective_macs": stage3_baseline_effective_macs,
        "stage3_effective_macs": stage3_effective_macs,
        "stage3_minimum_fps_pass": stage3_estimated_fps + 1e-12 >= minimum_fps,
        "stage3_fps_role": "diagnostic-only",
        "stage4_partition_search": partition_search,
        "stage4_schedule": selected_schedule["schedule_search"]["selected"],
        "stage4_timing_mode": plan_metadata["timing_mode"],
        "stage4_total_cycles": selected_schedule["total_cycles"],
        "stage4_input_buffer_slots": selected_schedule['input_buffer_slots'],
        "stage4_output_buffer_slots": selected_schedule['output_buffer_slots'],
        "stage4_latency_ms": selected_schedule["latency_ms"],
        "stage4_fps": selected_schedule["fps"],
        "stage4_minimum_fps_policy": (
            "disabled" if minimum_fps == 0 else
            "admission" if fps_gate_enabled else "validation-only"
        ),
        "stage4_minimum_fps_pass": stage4_minimum_fps_pass,
        "stage4_activation_ema_B": selected_schedule["activation_ema_bytes"],
        "stage4_peak_live_buffer_B": selected_schedule["buffer"][
            "peak_live_buffer_B"
        ],
        "stage4_plan_roundtrip_identical": True,
        "detect_region_contract": DETECT_REGION_CONTRACT,
        "detect_independent_region_audit_pass": detect_audit['passed'],
        "behavior_validation_pass": behavior_validation["passed"],
    }
    _write_json(output / "summary.json", summary)
    return {
        "profile": normalized_profile,
        "stage1_stage2_candidates": base_candidates,
        "stage2_strategy_configurations": strategy_rows,
        "stage3_selected_segments": selected,
        "stage4_workloads": workloads,
        "stage4_report": selected_schedule,
        "behavior_validation": behavior_validation,
        "legality_report": legality_report,
        "lifetime_report": lifetime_report,
        "summary": summary,
    }
