"""Apply one exact FlatOp lifetime contract to module-level SALF.

The module search keeps its module-granular structural candidates, but buffer
admission is derived from the explicit operations contained in each execution
unit.  This prevents a composite module or multi-module segment from being
admitted by a looser sum-of-module buffer approximation.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

from segment_level.stage2.segment_resource_feasibility import BufferDecision, evaluate_segment_strategies
from common.sweep_cache import (
    file_sha256,
    implementation_fingerprint,
    load_json,
    manifest_matches,
    stable_key,
    write_json_atomic,
)
from common.boundary_tensor_policy import CONSERVATIVE_DRAM
from segment_level.stage3.core.performance_utils import (
    execution_module_ids_from_stage2_row,
)

from .profile import flat_op_profile_fingerprint
from .stage1 import (
    build_flat_op_singleton_fallbacks,
    enumerate_flat_op_structure_candidates,
)
from .stage2_adapter import (
    build_flat_op_fallback_stage2_descriptors,
    build_flat_op_stage2_descriptors,
)
from .stage2_demand import evaluate_flat_op_stage2
from .yolov8n import build_yolov8n_flat_op_profile


LIFETIME_CONTRACT_ID = "flat-op-exact-dag-persistent-stripe-lifetime-v2"
COST_CONTRACT_ID = "flat-op-exact-dag-tile-cost-v1"
DEMAND_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = Path(__file__).resolve().parents[5]
_IMPLEMENTATION_FILES = (
    Path(__file__),
    DEMAND_ROOT / "salf/flat_op/profile.py",
    DEMAND_ROOT / "salf/flat_op/yolov8n.py",
    DEMAND_ROOT / "salf/flat_op/attribute_contracts.py",
    DEMAND_ROOT / "salf/flat_op/mappings.py",
    DEMAND_ROOT / "salf/flat_op/stage1.py",
    DEMAND_ROOT / "salf/flat_op/stage2_adapter.py",
    DEMAND_ROOT / "salf/flat_op/stage2_demand.py",
    DEMAND_ROOT / "segment_level/stage2/segment_resource_feasibility.py",
    DEMAND_ROOT / "salf/common_overlap_adapter.py",
    DEMAND_ROOT / "common/cost_primitives.py",
    DEMAND_ROOT / "common/boundary_tensor_policy.py",
    DEMAND_ROOT / "common/spatial_regions.py",
    DEMAND_ROOT / "common/tile_traversal.py",
)


def _operation_ids_by_module(profile: dict[str, Any]) -> dict[int, list[str]]:
    result: dict[int, list[str]] = {}
    for operation in profile["operations"]:
        result.setdefault(int(operation["top_module_id"]), []).append(
            str(operation["id"])
        )
    return result


def _operation_span(
    profile: dict[str, Any], module_ids: list[int]
) -> tuple[str, ...]:
    selected = set(module_ids)
    return tuple(
        str(operation["id"])
        for operation in profile["operations"]
        if int(operation["top_module_id"]) in selected
    )


def _required_kib(value: int) -> int:
    return math.ceil(value / 1024)


def _ratio(value: int, budget_b: int) -> str:
    return f"{value / budget_b:.6f}"


def _aligned_status(
    row: dict[str, Any], *, decision: BufferDecision
) -> tuple[str, str]:
    original = str(row.get("status", ""))
    if original == "structural-boundary":
        return original, str(row.get("reason", "structural constraint failed"))
    if decision is not BufferDecision.FITS:
        return (
            "buffer-sensitive",
            f"{LIFETIME_CONTRACT_ID} B_peak exceeds feature-map buffer budget",
        )
    conditional = (
        "branch" in str(row.get("segment_type", ""))
        or str(row.get("segment_type", "")) == "terminal-head"
    )
    if conditional:
        return (
            "conditional-fusion-capable",
            f"{LIFETIME_CONTRACT_ID} B_peak fits; registered specialized model retained",
        )
    return (
        "fusion-capable",
        f"{LIFETIME_CONTRACT_ID} B_peak fits feature-map buffer budget",
    )


def load_or_build_lifetime_catalog(
    source: Path,
    flat_profile: dict[str, Any],
    *,
    required_spans: set[tuple[str, ...]],
    tile_h: int,
    tile_w: int,
    bytes_act: int,
    maximum_operations: int,
    cache_root: str | Path | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Cache only module spans required by the module-granularity search."""

    root = Path(
        cache_root
        if cache_root is not None
        else DEMAND_ROOT
        / "salf/flat_op/results/module_lifetime_catalog_cache"
    ).resolve()
    identity = {
        "schema_version": 1,
        "lifetime_contract_id": LIFETIME_CONTRACT_ID,
        "profile_sha256": file_sha256(source),
        "profile_fingerprint": flat_op_profile_fingerprint(flat_profile),
        "implementation": implementation_fingerprint(
            PROJECT_ROOT, _IMPLEMENTATION_FILES
        ),
        "maximum_operations": int(maximum_operations),
        "tile": [int(tile_h), int(tile_w)],
        "bytes_act": int(bytes_act),
        "required_spans": [list(span) for span in sorted(required_spans)],
    }
    key = stable_key(identity)
    directory = root / key
    catalog_path = directory / "catalog.json"
    manifest_path = directory / "catalog_manifest.json"
    expected = {"catalog_key": key, "identity": identity}
    if manifest_matches(
        manifest_path, expected, required_paths=[catalog_path]
    ):
        return load_json(catalog_path), {
            "catalog_key": key,
            "catalog_path": str(catalog_path),
            "cache_hit": True,
        }

    enumeration = enumerate_flat_op_structure_candidates(
        flat_profile, maximum_operations=maximum_operations
    )
    candidates_by_span = {
        tuple(str(value) for value in row["operation_ids"]): row
        for row in enumeration["candidates"]
    }
    missing = sorted(required_spans - set(candidates_by_span))
    if missing:
        raise ValueError(
            "module lifetime catalog lacks structural candidates for: "
            + ", ".join(";".join(span) for span in missing[:8])
        )
    candidates = [candidates_by_span[span] for span in sorted(required_spans)]
    fallbacks = build_flat_op_singleton_fallbacks(flat_profile)
    descriptors = build_flat_op_stage2_descriptors(
        flat_profile,
        candidates,
        tile_h=tile_h,
        tile_w=tile_w,
        fm_buffer_kb=1,
        bytes_act=bytes_act,
    )
    fallback_descriptors = build_flat_op_fallback_stage2_descriptors(
        flat_profile,
        fallbacks,
        tile_h=tile_h,
        tile_w=tile_w,
        fm_buffer_kb=1,
        bytes_act=bytes_act,
    )
    numerical = evaluate_flat_op_stage2(
        flat_profile, descriptors, fallback_descriptors
    )
    catalog = {
        "lifetime_contract_id": LIFETIME_CONTRACT_ID,
        "profile_fingerprint": flat_op_profile_fingerprint(flat_profile),
        "tile": [tile_h, tile_w],
        "bytes_act": bytes_act,
        "candidate_spans": [list(span) for span in sorted(required_spans)],
        "stage2_configurations": numerical["configurations"],
        "stage2_fallbacks": numerical["fallbacks"],
    }
    write_json_atomic(catalog_path, catalog)
    write_json_atomic(
        manifest_path,
        {
            **expected,
            "artifact_sha256": {"catalog.json": file_sha256(catalog_path)},
        },
    )
    return catalog, {
        "catalog_key": key,
        "catalog_path": str(catalog_path),
        "cache_hit": False,
    }


def align_module_salf_lifetimes(
    profile_json: str | Path,
    strategy_rows: list[dict[str, Any]],
    *,
    tile_h: int,
    tile_w: int,
    fm_buffer_kib: int,
    bytes_act: int = 1,
    maximum_operations: int = 20,
    catalog_cache_root: str | Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Replace module approximations with exact operation-level demand.

    The returned fallback report covers every top-level module. An infeasible
    fallback disables that standalone option; a feasible fused candidate may
    still cover the module. Reference costs remain available independently of
    execution eligibility. Under the conservative DRAM boundary
    policy, activation traffic and MAC/recomputation fields are also taken
    from the same FlatOp trace.  Legacy boundary semantics retain their legacy
    traffic values because they are not comparable to the conservative
    operation-level contract.
    """

    source = Path(profile_json).resolve()
    if min(tile_h, tile_w, fm_buffer_kib, bytes_act, maximum_operations) <= 0:
        raise ValueError("lifetime alignment parameters must be positive")
    with source.open("r", encoding="utf-8") as stream:
        flat_profile = build_yolov8n_flat_op_profile(
            json.load(stream), source_path=str(source)
        )
    operations_by_module = _operation_ids_by_module(flat_profile)
    required_spans = {
        _operation_span(
            flat_profile, execution_module_ids_from_stage2_row(row)
        )
        for row in strategy_rows
    }
    required_spans.update(
        tuple(operation_ids)
        for operation_ids in operations_by_module.values()
        if len(operation_ids) > 1
    )
    catalog, cache = load_or_build_lifetime_catalog(
        source,
        flat_profile,
        required_spans=required_spans,
        tile_h=tile_h,
        tile_w=tile_w,
        bytes_act=bytes_act,
        maximum_operations=maximum_operations,
        cache_root=catalog_cache_root,
    )
    budget_b = int(fm_buffer_kib) * 1024

    def assess_catalog(rows):
        return evaluate_segment_strategies(
            rows, capacity_bytes=budget_b, peak_field="B_peak_high_B",
            traffic_field="activation_ema_B",
        )

    configurations = {
        (tuple(map(str, item.strategy["operation_ids"])), int(item.strategy["d_ic"])): item
        for item in assess_catalog(catalog["stage2_configurations"])
    }
    singleton_fallbacks = {
        str(item.strategy["operation_id"]): item
        for item in assess_catalog(catalog["stage2_fallbacks"])
    }
    candidate_spans = {
        tuple(str(value) for value in row)
        for row in catalog["candidate_spans"]
    }
    aligned: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    for original in strategy_rows:
        row = copy.deepcopy(original)
        module_ids = execution_module_ids_from_stage2_row(row)
        operation_ids = _operation_span(flat_profile, module_ids)
        key = (operation_ids, int(row.get("d_ic", 0) or 0))
        assessment = configurations.get(key)
        if assessment is None:
            missing.append(
                {
                    "configuration_id": row.get("configuration_id"),
                    "module_ids": module_ids,
                    "operation_ids": list(operation_ids),
                    "d_ic": key[1],
                }
            )
            continue
        exact = assessment.strategy
        peak_b = assessment.peak_bytes
        status, reason = _aligned_status(row, decision=assessment.decision)
        updates = {
                "legacy_strategy_buffer_model": row.get("strategy_buffer_model", ""),
                "legacy_selected_peak_low_B": row.get("selected_peak_low_B", ""),
                "legacy_selected_peak_high_B": row.get("selected_peak_high_B", ""),
                "lifetime_contract_id": LIFETIME_CONTRACT_ID,
                "lifetime_analysis_granularity": "flat-operation-within-module-unit",
                "lifetime_flat_candidate_operation_ids": ";".join(operation_ids),
                "strategy_buffer_model": str(exact["resource_model"]),
                "trace_peak_live_B": peak_b,
                "peak_working_B": int(
                    exact.get("peak_working_B", exact["B_peak_high_B"])
                ),
                "peak_persistent_retained_B": int(
                    exact.get(
                        "peak_persistent_retained_B",
                        exact.get("peak_strategy_reuse_B", 0),
                    )
                ),
                "peak_across_track_stripe_B": int(
                    exact.get("peak_across_track_stripe_B", 0)
                ),
                "peak_along_track_window_B": int(
                    exact.get("peak_along_track_window_B", 0)
                ),
                "persistent_peak_grid_x": int(
                    exact.get("persistent_peak_grid_x", 0)
                ),
                "retention_lifetime_contract_id": str(
                    exact.get("retention_lifetime_contract_id", "")
                ),
                # The exact schedule has one deterministic peak rather than a
                # module-level low/high approximation interval.
                "selected_peak_low_B": peak_b,
                "selected_peak_high_B": peak_b,
                "required_fm_buffer_low_selected_kb": _required_kib(peak_b),
                "required_fm_buffer_high_selected_kb": _required_kib(peak_b),
                "selected_peak_low_budget_ratio": _ratio(peak_b, budget_b),
                "selected_peak_high_budget_ratio": _ratio(peak_b, budget_b),
                "status": status,
                "reason": reason,
            }
        if str(row.get("boundary_policy", "")) == CONSERVATIVE_DRAM:
            exact_ema_b = assessment.traffic_bytes
            exact_baseline_b = int(exact["baseline_singleton_activation_ema_B"])
            updates.update(
                {
                    "legacy_trace_activation_ema_B": row.get(
                        "trace_activation_ema_B", ""
                    ),
                    "legacy_fused_segment_read_write_B": row.get(
                        "fused_segment_read_write_B", ""
                    ),
                    "legacy_base_macs": row.get("base_macs", ""),
                    "legacy_recompute_extra_macs": row.get(
                        "recompute_extra_macs", ""
                    ),
                    "legacy_effective_macs": row.get("effective_macs", ""),
                    "cost_contract_id": COST_CONTRACT_ID,
                    "cost_analysis_granularity": (
                        "flat-operation-within-module-unit"
                    ),
                    "trace_activation_ema_B": exact_ema_b,
                    "fused_segment_read_write_B": exact_ema_b,
                    "fused_input_read_B_no_cache": int(
                        exact["boundary_input_read_B"]
                    ),
                    "fused_output_write_B": int(
                        exact["boundary_output_write_B"]
                    ),
                    "baseline_layerwise_read_write_B": exact_baseline_b,
                    "estimated_dram_saving_B": exact_baseline_b - exact_ema_b,
                    "estimated_dram_saving_ratio": (
                        (exact_baseline_b - exact_ema_b) / exact_baseline_b
                        if exact_baseline_b
                        else 0.0
                    ),
                    "base_macs": int(exact["base_macs"]),
                    "recompute_extra_macs": int(exact["recompute_extra_macs"]),
                    "effective_macs": int(exact["effective_macs"]),
                }
            )
        else:
            updates["cost_contract_id"] = "legacy-model-specific-cost"
        row.update(updates)
        aligned.append(row)
    if missing:
        raise ValueError(
            "module SALF lifetime alignment lacks exact FlatOp representations: "
            + ", ".join(str(item["configuration_id"]) for item in missing[:8])
        )

    fallback_rows = []
    for module_id in sorted(operations_by_module):
        operation_ids = tuple(operations_by_module[module_id])
        if len(operation_ids) == 1:
            assessment = singleton_fallbacks.get(operation_ids[0])
            representation = "flat-op-singleton-fallback"
        else:
            assessment = configurations.get((operation_ids, 0))
            representation = "flat-op-exact-module-candidate"
        if assessment is None:
            raise ValueError(
                f"top-level module M{module_id} has no exact lifetime representation"
            )
        exact = assessment.strategy
        peak_b = assessment.peak_bytes
        fallback_rows.append(
            {
                "module_id": module_id,
                "operation_ids": list(operation_ids),
                "operation_count": len(operation_ids),
                "representation": representation,
                "structurally_enumerated": (
                    len(operation_ids) == 1 or operation_ids in candidate_spans
                ),
                "B_peak_high_B": peak_b,
                "activation_ema_B": assessment.traffic_bytes,
                "base_macs": int(exact["base_macs"]),
                "recompute_extra_macs": int(exact["recompute_extra_macs"]),
                "effective_macs": int(exact["effective_macs"]),
                "required_fm_buffer_kib": _required_kib(peak_b),
                "buffer_utilization": peak_b / budget_b,
                "admitted": assessment.decision is BufferDecision.FITS,
            }
        )

    report = {
        "schema_version": 1,
        "lifetime_contract_id": LIFETIME_CONTRACT_ID,
        "profile_json": str(source),
        "tile": [int(tile_h), int(tile_w)],
        "fm_buffer_kib": int(fm_buffer_kib),
        "bytes_act": int(bytes_act),
        "catalog": cache,
        "configuration_count": len(aligned),
        "admitted_configuration_count": sum(
            str(row.get("status"))
            in {"fusion-capable", "conditional-fusion-capable"}
            for row in aligned
        ),
        "module_fallbacks": fallback_rows,
        "maximum_fallback_peak_B": max(
            (int(row["B_peak_high_B"]) for row in fallback_rows), default=0
        ),
        "all_module_fallbacks_admitted": all(
            bool(row["admitted"]) for row in fallback_rows
        ),
        "infeasible_module_fallback_ids": [
            int(row["module_id"]) for row in fallback_rows if not row["admitted"]
        ],
    }
    return aligned, report


__all__ = [
    "COST_CONTRACT_ID",
    "LIFETIME_CONTRACT_ID",
    "align_module_salf_lifetimes",
    "load_or_build_lifetime_catalog",
]
