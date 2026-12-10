"""Translate FlatOp Stage-1 rows into resource-model input descriptors."""

from __future__ import annotations

from typing import Any

from common.spatial_regions import Region, disjoint_union

from .mappings import backward_input_regions
from .mappings import SUPPORTED_FLAT_OP_TYPES
from .profile import FlatOpGraphView, flat_op_profile_fingerprint


def _shape_elements(shape: list[int]) -> int:
    result = 1
    for value in shape:
        result *= int(value)
    return result


def _lifetime_template(
    view: FlatOpGraphView, operation_ids: list[str]
) -> list[dict[str, Any]]:
    """Build topological producer/last-consumer intervals before tiling."""

    local_index = {operation_id: index for index, operation_id in enumerate(operation_ids)}
    selected = set(operation_ids)
    rows = []
    for source in operation_ids:
        operation = view.operation(source)
        for output_index, shape in enumerate(operation["output_shapes"]):
            consumers = [
                str(edge["target"])
                for edge in view.consumers[source]
                if int(edge.get("source_output", 0)) == output_index
                and str(edge["target"]) in selected
            ]
            external_consumers = [
                str(edge["target"])
                for edge in view.consumers[source]
                if int(edge.get("source_output", 0)) == output_index
                and str(edge["target"]) not in selected
            ]
            if not consumers and not external_consumers and not operation.get("terminal"):
                continue
            release = max((local_index[target] for target in consumers), default=local_index[source])
            if external_consumers or operation.get("terminal"):
                release = len(operation_ids)
            rows.append(
                {
                    "tensor": f"{source}:{output_index}",
                    "producer_step": local_index[source],
                    "release_step": release,
                    "shape": shape,
                    "full_tensor_elements": _shape_elements(shape),
                    "internal_consumers": consumers,
                    "external_consumers": external_consumers,
                    "retained_at_unit_output": bool(
                        external_consumers or operation.get("terminal")
                    ),
                }
            )
    return rows


def _entry_lifetimes(candidate: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    local_index = {
        operation_id: index
        for index, operation_id in enumerate(candidate["operation_ids"])
    }
    for index, entry in enumerate(candidate["entry_tensors"]):
        consumers = [
            str(consumer["operation"]) for consumer in entry.get("consumers", [])
        ]
        rows.append(
            {
                "tensor": (
                    f"{entry['source']}:{entry['source_output']}"
                    if entry.get("source") is not None
                    else f"MODEL_INPUT:{index}"
                ),
                "available_step": 0,
                "release_step": max(
                    (local_index[consumer] for consumer in consumers), default=0
                ),
                "consumers": consumers,
                "kind": entry["kind"],
                "shape": entry["shape"],
                "full_tensor_elements": _shape_elements(entry["shape"]),
            }
        )
    return rows


def _region_payload(regions: list[Region]) -> list[dict[str, int]]:
    return [
        {
            "x0": region.x0,
            "x1": region.x1,
            "y0": region.y0,
            "y1": region.y1,
        }
        for region in regions
    ]


def _first_tile_backward_trace(
    view: FlatOpGraphView,
    candidate: dict[str, Any],
    *,
    tile_h: int,
    tile_w: int,
    exit_tensor: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Prove that the first output tile maps through the entire candidate DAG."""

    operation_ids = [str(value) for value in candidate["operation_ids"]]
    selected = set(operation_ids)
    exit_tensor = exit_tensor or candidate["exit_tensors"][0]
    exit_shape = exit_tensor["shape"]
    exit_ref = (str(exit_tensor["source"]), int(exit_tensor["source_output"]))
    required: dict[tuple[str, int], list[Region]] = {
        exit_ref: [
            Region(
                0,
                min(tile_w, int(exit_shape[3])),
                0,
                min(tile_h, int(exit_shape[2])),
            )
        ]
    }
    boundary_inputs: dict[str, list[Region]] = {}
    mapped_operations = []
    for operation_id in reversed(operation_ids):
        operation = view.operation(operation_id)
        incoming_by_port = {
            int(edge.get("target_input", 0)): edge
            for edge in view.sources[operation_id]
        }
        mapped_this_operation = False
        input_regions: dict[int, list[Region]] = {
            index: [] for index in range(len(operation["input_shapes"]))
        }
        for output_port in range(len(operation["output_shapes"])):
            output_regions = required.get((operation_id, output_port), [])
            for output_region in output_regions:
                mapped = backward_input_regions(
                    operation, output_region, output_port=output_port
                )
                for input_port, region in enumerate(mapped):
                    input_regions[input_port].append(region)
                mapped_this_operation = True
        if not mapped_this_operation:
            continue
        for input_port, regions in input_regions.items():
            union = disjoint_union(regions)
            edge = incoming_by_port.get(input_port)
            if edge is not None and str(edge["source"]) in selected:
                ref = (str(edge["source"]), int(edge.get("source_output", 0)))
                required[ref] = disjoint_union([*required.get(ref, []), *union])
            else:
                key = (
                    f"{edge['source']}:{int(edge.get('source_output', 0))}"
                    if edge is not None
                    else f"MODEL_INPUT@{operation_id}:{input_port}"
                )
                boundary_inputs[key] = disjoint_union(
                    [*boundary_inputs.get(key, []), *union]
                )
        mapped_operations.append(operation_id)
    return {
        "coordinate_convention": "half-open-integer-rectangles",
        "seed_tensor": f"{exit_ref[0]}:{exit_ref[1]}",
        "required_output_regions": {
            f"{operation_id}:{output_port}": _region_payload(regions)
            for (operation_id, output_port), regions in sorted(required.items())
        },
        "required_boundary_input_regions": {
            key: _region_payload(regions) for key, regions in sorted(boundary_inputs.items())
        },
        "mapped_operations": mapped_operations,
        "mapping_complete": len(mapped_operations) == len(operation_ids),
    }


def build_flat_op_stage2_descriptors(
    profile: dict[str, Any],
    candidates: list[dict[str, Any]],
    *,
    tile_h: int,
    tile_w: int,
    fm_buffer_kb: int,
    bytes_act: int | None = None,
) -> list[dict[str, Any]]:
    """Validate and annotate candidates at the Stage-1/Stage-2 boundary.

    These rows intentionally stop before numerical buffer/EMA evaluation.
    They contain the output-tile seed, reverse mapping order, explicit tensor
    lifetimes, and strategy-bearing operation order needed by that evaluator.
    """

    if min(tile_h, tile_w, fm_buffer_kb) <= 0:
        raise ValueError("tile dimensions and feature-map budget must be positive")
    view = FlatOpGraphView(profile)
    actual_bytes_act = (
        int(bytes_act)
        if bytes_act is not None
        else int(profile.get("activation_precision_bits", 8)) // 8
    )
    if actual_bytes_act <= 0:
        raise ValueError("bytes_act must be positive")
    fingerprint = flat_op_profile_fingerprint(profile)
    rows = []
    for candidate in candidates:
        if candidate.get("analysis_granularity") != "flat-operation":
            raise ValueError("Stage-2 FlatOp adapter received a non-FlatOp candidate")
        if candidate.get("profile_fingerprint") != fingerprint:
            raise ValueError("candidate/profile fingerprint mismatch")
        operation_ids = [str(value) for value in candidate["operation_ids"]]
        operations = [view.operation(operation_id) for operation_id in operation_ids]
        unsupported = sorted(
            {
                str(operation["op_type"])
                for operation in operations
                if str(operation["op_type"]) not in SUPPORTED_FLAT_OP_TYPES
            }
        )
        exit_tensors = candidate["exit_tensors"]
        if unsupported:
            status = "unsupported-mapping"
            reason = f"unregistered FlatOp mappings: {','.join(unsupported)}"
        elif len(exit_tensors) != 1 and not bool(
            candidate.get("registered_execution_unit")
        ):
            status = "unsupported-output-contract"
            reason = "FlatOp fused candidate must expose exactly one output tensor"
        else:
            status = "ready-for-resource-model"
            reason = (
                "registered multi-output terminal contract is available"
                if len(exit_tensors) > 1
                else "structural, mapping, boundary, and lifetime templates are available"
            )
        seeds = [
            {
                "tensor": f"{tensor['source']}:{tensor['source_output']}",
                "nominal_tile_shape": [
                    int(tensor["shape"][0]),
                    int(tensor["shape"][1]),
                    min(tile_h, int(tensor["shape"][2])),
                    min(tile_w, int(tensor["shape"][3])),
                ],
                "boundary_tiles_may_be_smaller": True,
                "coordinate_convention": "half-open-integer-rectangles",
            }
            for tensor in exit_tensors
        ]
        first_tile_traces = (
            [
                _first_tile_backward_trace(
                    view,
                    candidate,
                    tile_h=tile_h,
                    tile_w=tile_w,
                    exit_tensor=tensor,
                )
                for tensor in exit_tensors
            ]
            if status == "ready-for-resource-model"
            else []
        )
        mapped = list(
            dict.fromkeys(
                operation_id
                for trace in first_tile_traces
                for operation_id in trace["mapped_operations"]
            )
        )
        first_tile_trace = None
        if first_tile_traces:
            first_tile_trace = (
                first_tile_traces[0]
                if len(first_tile_traces) == 1
                else {
                    "output_trace_count": len(first_tile_traces),
                    "output_traces": first_tile_traces,
                    "mapped_operations": mapped,
                    "mapping_complete": set(mapped) == set(operation_ids),
                }
            )
        rows.append(
            {
                **candidate,
                "stage2_descriptor_id": f"{candidate['candidate_id']}|T{tile_h}x{tile_w}",
                "tile_h": tile_h,
                "tile_w": tile_w,
                "fm_buffer_kb": fm_buffer_kb,
                "bytes_act": actual_bytes_act,
                "output_tile_seed": seeds[0] if len(seeds) == 1 else None,
                "output_tile_seeds": seeds,
                "first_tile_backward_trace": first_tile_trace,
                "reverse_mapping_order": list(reversed(operation_ids)),
                "entry_lifetime_template": _entry_lifetimes(candidate),
                "tensor_lifetime_template": _lifetime_template(view, operation_ids),
                "overlap_strategy_search": {
                    "policy_operation_ids": candidate["policy_operation_ids"],
                    "policy_operation_count": candidate["policy_operation_count"],
                    "supported_patterns": ["IC-prefix/II-tail"],
                    "d_ic_values": list(
                        range(int(candidate["policy_operation_count"]) + 1)
                    ),
                },
                "stage2_entry_status": status,
                "stage2_entry_reason": reason,
                "numerical_resource_evaluation": "pending",
            }
        )
    return rows


def build_flat_op_fallback_stage2_descriptors(
    profile: dict[str, Any],
    fallbacks: list[dict[str, Any]],
    *,
    tile_h: int,
    tile_w: int,
    fm_buffer_kb: int,
    bytes_act: int | None = None,
) -> list[dict[str, Any]]:
    """Prepare singleton FlatOp fallbacks for the numerical Stage-2 model."""

    if min(tile_h, tile_w, fm_buffer_kb) <= 0:
        raise ValueError("tile dimensions and feature-map budget must be positive")
    view = FlatOpGraphView(profile)
    fingerprint = flat_op_profile_fingerprint(profile)
    actual_bytes_act = (
        int(bytes_act)
        if bytes_act is not None
        else int(profile.get("activation_precision_bits", 8)) // 8
    )
    rows = []
    for fallback in fallbacks:
        if fallback.get("analysis_granularity") != "flat-operation":
            raise ValueError("Stage-2 FlatOp adapter received a non-FlatOp fallback")
        if fallback.get("profile_fingerprint") != fingerprint:
            raise ValueError("fallback/profile fingerprint mismatch")
        operation_ids = [str(value) for value in fallback["operation_ids"]]
        if len(operation_ids) != 1:
            raise ValueError("FlatOp fallback must contain exactly one operation")
        operation = view.operation(operation_ids[0])
        seeds = [
            {
                "tensor": f"{tensor['source']}:{tensor['source_output']}",
                "nominal_tile_shape": [
                    int(tensor["shape"][0]),
                    int(tensor["shape"][1]),
                    min(tile_h, int(tensor["shape"][2])),
                    min(tile_w, int(tensor["shape"][3])),
                ],
                "boundary_tiles_may_be_smaller": True,
                "coordinate_convention": "half-open-integer-rectangles",
            }
            for tensor in fallback["exit_tensors"]
        ]
        policy_count = len(fallback["policy_operation_ids"])
        rows.append(
            {
                **fallback,
                "stage2_descriptor_id": f"{fallback['fallback_id']}|T{tile_h}x{tile_w}",
                "tile_h": tile_h,
                "tile_w": tile_w,
                "fm_buffer_kb": fm_buffer_kb,
                "bytes_act": actual_bytes_act,
                "output_tile_seeds": seeds,
                "reverse_mapping_order": operation_ids,
                "entry_lifetime_template": _entry_lifetimes(fallback),
                "tensor_lifetime_template": _lifetime_template(view, operation_ids),
                "overlap_strategy_search": {
                    "policy_operation_ids": fallback["policy_operation_ids"],
                    "policy_operation_count": policy_count,
                    "supported_patterns": ["IC-prefix/II-tail"],
                    "d_ic_values": list(range(policy_count + 1)),
                },
                "stage2_entry_status": "ready-for-singleton-resource-model",
                "stage2_entry_reason": (
                    f"registered singleton {operation['op_type']} mapping and "
                    "boundary tensors are available"
                ),
                "numerical_resource_evaluation": "pending",
            }
        )
    return rows
