"""Bounded structural candidate generation over a FlatOp DAG."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any

from .mappings import SUPPORTED_FLAT_OP_TYPES
from .profile import FlatOpGraphView, flat_op_profile_fingerprint


TensorRef = tuple[str, int]


def _edge_ref(edge: dict[str, Any]) -> TensorRef:
    return str(edge["source"]), int(edge.get("source_output", 0))


def _boundary_inputs(
    view: FlatOpGraphView, selected: set[str]
) -> list[dict[str, Any]]:
    grouped: dict[TensorRef | tuple[str, int], dict[str, Any]] = {}
    model_inputs = {
        (str(endpoint["operation"]), int(endpoint.get("input", 0)))
        for endpoint in view.profile["model_inputs"]
    }
    for target in selected:
        driven_ports = set()
        for edge in view.sources[target]:
            target_input = int(edge.get("target_input", 0))
            driven_ports.add(target_input)
            source = str(edge["source"])
            if source in selected:
                continue
            ref = _edge_ref(edge)
            row = grouped.setdefault(
                ref,
                {
                    "kind": "operation-output",
                    "source": ref[0],
                    "source_output": ref[1],
                    "shape": view.operation(ref[0])["output_shapes"][ref[1]],
                    "consumers": [],
                },
            )
            row["consumers"].append(
                {"operation": target, "input": target_input}
            )
        operation = view.operation(target)
        for target_input in range(len(operation["input_shapes"])):
            endpoint = (target, target_input)
            if target_input in driven_ports or endpoint not in model_inputs:
                continue
            key = (f"MODEL_INPUT@{target}", target_input)
            grouped[key] = {
                "kind": "model-input",
                "source": None,
                "source_output": None,
                "consumers": [{"operation": target, "input": target_input}],
                "shape": operation["input_shapes"][target_input],
            }
    return sorted(
        grouped.values(),
        key=lambda row: (
            str(row.get("source") or ""),
            int(row.get("source_output") or 0),
        ),
    )


def _boundary_outputs(
    view: FlatOpGraphView, selected: set[str]
) -> list[dict[str, Any]]:
    model_outputs = {
        (str(endpoint["operation"]), int(endpoint.get("output", 0)))
        for endpoint in view.profile["model_outputs"]
    }
    grouped: dict[TensorRef, dict[str, Any]] = {}
    for source in selected:
        operation = view.operation(source)
        for output_index, shape in enumerate(operation["output_shapes"]):
            ref = (source, output_index)
            external_consumers = [
                {
                    "operation": str(edge["target"]),
                    "input": int(edge.get("target_input", 0)),
                }
                for edge in view.consumers[source]
                if int(edge.get("source_output", 0)) == output_index
                and str(edge["target"]) not in selected
            ]
            is_model_output = ref in model_outputs
            if external_consumers or is_model_output:
                grouped[ref] = {
                    "source": source,
                    "source_output": output_index,
                    "shape": shape,
                    "external_consumers": external_consumers,
                    "model_output": is_model_output,
                }
    return sorted(grouped.values(), key=lambda row: (row["source"], row["source_output"]))


def _internal_edges(
    view: FlatOpGraphView, selected: set[str]
) -> list[dict[str, Any]]:
    return [
        dict(edge)
        for source in selected
        for edge in view.consumers[source]
        if str(edge["target"]) in selected
    ]


def _weakly_connected(
    operation_ids: list[str], internal_edges: list[dict[str, Any]]
) -> bool:
    if not operation_ids:
        return False
    adjacency: dict[str, set[str]] = defaultdict(set)
    for edge in internal_edges:
        source = str(edge["source"])
        target = str(edge["target"])
        adjacency[source].add(target)
        adjacency[target].add(source)
    visited = {operation_ids[0]}
    queue = deque(visited)
    while queue:
        current = queue.popleft()
        for neighbor in adjacency[current]:
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)
    return len(visited) == len(operation_ids)


def _candidate_type(operations: list[dict[str, Any]]) -> str:
    types = {str(operation["op_type"]) for operation in operations}
    if any(operation.get("terminal") for operation in operations):
        return "terminal-branch"
    if "Concat" in types:
        return "concat-branch"
    if "Add" in types:
        return "residual-branch"
    if "ChannelSplit" in types:
        return "split-branch"
    if "UpsampleNearest" in types:
        return "scale-transition"
    if "MaxPool2d" in types:
        return "pooling-chain"
    return "linear-simple"


def _cut_contract(
    view: FlatOpGraphView,
    operation_ids: list[str],
    entries: list[dict[str, Any]],
    exits: list[dict[str, Any]],
) -> dict[str, Any]:
    selected = set(operation_ids)
    module_ids = [int(view.operation(operation_id)["top_module_id"]) for operation_id in operation_ids]
    internal_entry_edges = [
        entry
        for entry in entries
        if entry.get("source") is not None
        and int(view.operation(str(entry["source"]))["top_module_id"]) in set(module_ids)
    ]
    internal_exit_edges = [
        exit_tensor
        for exit_tensor in exits
        if any(
            int(view.operation(str(consumer["operation"]))["top_module_id"])
            in set(module_ids)
            for consumer in exit_tensor["external_consumers"]
        )
    ]
    crossing_fanout = [
        exit_tensor
        for exit_tensor in exits
        if any(
            str(edge["target"]) in selected
            and int(edge.get("source_output", 0)) == int(exit_tensor["source_output"])
            for edge in view.consumers[str(exit_tensor["source"])]
        )
        and exit_tensor["external_consumers"]
    ]
    requirements = []
    if internal_entry_edges or internal_exit_edges:
        requirements.append("internal-cut-materialization")
    if crossing_fanout:
        requirements.append("cross-boundary-fanout-lifetime")
    if any(view.operation(operation_id)["op_type"] == "Concat" for operation_id in operation_ids):
        requirements.append("channel-aware-concat-lifetime")
    if any(view.operation(operation_id)["op_type"] == "ChannelSplit" for operation_id in operation_ids):
        requirements.append("channel-view-aliasing")
    if any(view.operation(operation_id)["op_type"] == "Add" for operation_id in operation_ids):
        requirements.append("residual-synchronization")
    if any(view.operation(operation_id)["op_type"] == "UpsampleNearest" for operation_id in operation_ids):
        requirements.append("scale-conversion-mapping")
    return {
        "cuts_inside_module": bool(internal_entry_edges or internal_exit_edges),
        "internal_entry_cut_count": len(internal_entry_edges),
        "internal_exit_cut_count": len(internal_exit_edges),
        "cross_boundary_fanout_count": len(crossing_fanout),
        "stage2_requirements": requirements,
    }


def assess_operation_group(
    view: FlatOpGraphView,
    operation_ids: list[str],
    *,
    registered_outputs: set[TensorRef] | None = None,
) -> dict[str, Any]:
    """Check one explicit group without enumeration, tile sizes or SRAM limits.

    A registered multi-output terminal group may contain independent head
    branches. Its declared output contract replaces the ordinary single-output
    and connected-subgraph rule; every operation must still be registered.
    """
    selected = set(operation_ids)
    if not operation_ids or len(selected) != len(operation_ids):
        return {'supported': False, 'reason_code': 'invalid-operation-group'}
    if any(value not in view.operation_ids for value in selected):
        return {'supported': False, 'reason_code': 'unknown-operation'}
    operations = [view.operation(value) for value in operation_ids]
    if any(str(op['op_type']) not in SUPPORTED_FLAT_OP_TYPES for op in operations):
        return {'supported': False, 'reason_code': 'unsupported-operation'}
    entries = _boundary_inputs(view, selected)
    exits = _boundary_outputs(view, selected)
    internal_edges = _internal_edges(view, selected)
    if registered_outputs is None:
        if any(op.get('terminal') for op in operations[:-1]):
            return {'supported': False, 'reason_code': 'terminal-not-last'}
        if not _weakly_connected(operation_ids, internal_edges):
            return {'supported': False, 'reason_code': 'disconnected-induced-subgraph'}
        if len(exits) != 1:
            return {'supported': False, 'reason_code': 'non-single-output-tensor',
                    'output_tensor_count': len(exits)}
    elif {(row['source'], row['source_output']) for row in exits} != registered_outputs:
        return {'supported': False, 'reason_code': 'registered-output-contract-mismatch'}
    return {
        'supported': True, 'reason_code': 'supported',
        'entry_tensors': entries, 'exit_tensors': exits,
        'internal_edges': internal_edges,
        'cut_contract': _cut_contract(view, operation_ids, entries, exits),
    }


def enumerate_flat_op_structure_candidates(
    profile: dict[str, Any],
    *,
    maximum_operations: int = 20,
    minimum_operations: int = 2,
) -> dict[str, Any]:
    """Enumerate legal, contiguous topological FlatOp subspans.

    The enumeration is exhaustive within ``maximum_operations`` and the
    stored topological order.  A retained candidate must be weakly connected,
    contain only registered operations, expose exactly one output tensor, and
    place a terminal raw-head operation only at its final position.
    """

    if minimum_operations < 2 or maximum_operations < minimum_operations:
        raise ValueError("invalid FlatOp candidate length bounds")
    view = FlatOpGraphView(profile)
    operation_ids = view.operation_ids
    fingerprint = flat_op_profile_fingerprint(profile)
    candidates: list[dict[str, Any]] = []
    rejections: list[dict[str, Any]] = []
    considered = 0
    for start in range(len(operation_ids)):
        stop = min(len(operation_ids), start + maximum_operations)
        for end in range(start + minimum_operations, stop + 1):
            considered += 1
            selected_ids = operation_ids[start:end]
            selected = set(selected_ids)
            operations = [view.operation(operation_id) for operation_id in selected_ids]
            assessment = assess_operation_group(view, selected_ids)
            if not assessment['supported']:
                rejection = {'start': start, 'end': end - 1,
                             'operation_ids': selected_ids,
                             'reason_code': assessment['reason_code']}
                if 'output_tensor_count' in assessment:
                    rejection['output_tensor_count'] = assessment['output_tensor_count']
                rejections.append(rejection)
                continue
            entries = assessment['entry_tensors']
            exits = assessment['exit_tensors']
            internal_edges = assessment['internal_edges']
            cut = assessment['cut_contract']
            module_ids = []
            for operation in operations:
                module_id = int(operation["top_module_id"])
                if module_id not in module_ids:
                    module_ids.append(module_id)
            policy_operations = [
                operation["id"] for operation in operations if operation["policy_bearing"]
            ]
            candidates.append(
                {
                    "candidate_id": f"FSC{len(candidates):05d}",
                    "analysis_granularity": "flat-operation",
                    "profile_fingerprint": fingerprint,
                    "start": start,
                    "end": end - 1,
                    "operation_ids": selected_ids,
                    "operation_paths": [operation["path"] for operation in operations],
                    "operation_types": [operation["op_type"] for operation in operations],
                    "operation_count": len(operations),
                    "top_module_ids": module_ids,
                    "policy_operation_ids": policy_operations,
                    "policy_operation_count": len(policy_operations),
                    "candidate_type": _candidate_type(operations),
                    "entry_tensors": entries,
                    "exit_tensors": exits,
                    "internal_edges": internal_edges,
                    "cut_contract": cut,
                    "structural_status": "supported",
                    "next_stage": "flat-op-resource-feasibility",
                    "enumeration_contract": {
                        "order": "fixed-profile-topological-order",
                        "span": "contiguous-topological-subspan",
                        "maximum_operations": maximum_operations,
                        "single_output_tensor": True,
                    },
                }
            )
    registered_count = 0
    for registration in profile.get("registered_execution_units", []):
        selected_ids = [str(value) for value in registration["operation_ids"]]
        positions = [view.operation_ids.index(value) for value in selected_ids]
        if positions != list(range(min(positions), max(positions) + 1)):
            raise ValueError(
                f"registered execution unit {registration['registration_id']} "
                "must occupy one contiguous topological interval"
            )
        selected = set(selected_ids)
        operations = [view.operation(value) for value in selected_ids]
        entries = _boundary_inputs(view, selected)
        exits = _boundary_outputs(view, selected)
        declared_outputs = {
            (str(row["operation"]), int(row.get("output", 0)))
            for row in registration["output_tensors"]
        }
        actual_outputs = {
            (str(row["source"]), int(row.get("source_output", 0))) for row in exits
        }
        if actual_outputs != declared_outputs:
            raise ValueError(
                f"registered execution unit {registration['registration_id']} "
                "does not match its declared output contract"
            )
        internal_edges = _internal_edges(view, selected)
        policy_operations = [
            operation["id"] for operation in operations if operation["policy_bearing"]
        ]
        candidates.append(
            {
                "candidate_id": str(registration["registration_id"]),
                "analysis_granularity": "flat-operation",
                "profile_fingerprint": fingerprint,
                "start": positions[0],
                "end": positions[-1],
                "operation_ids": selected_ids,
                "operation_paths": [operation["path"] for operation in operations],
                "operation_types": [operation["op_type"] for operation in operations],
                "operation_count": len(operations),
                "top_module_ids": [int(value) for value in registration["top_module_ids"]],
                "policy_operation_ids": policy_operations,
                "policy_operation_count": len(policy_operations),
                "candidate_type": str(registration["unit_type"]),
                "entry_tensors": entries,
                "exit_tensors": exits,
                "internal_edges": internal_edges,
                "cut_contract": _cut_contract(view, selected_ids, entries, exits),
                "structural_status": "supported-registered-execution-unit",
                "registered_execution_unit": True,
                "registration_id": str(registration["registration_id"]),
                "registration_semantics": str(registration.get("semantics", "")),
                "next_stage": "flat-op-resource-feasibility",
                "enumeration_contract": {
                    "order": "fixed-profile-topological-order",
                    "span": "registered-terminal-execution-unit",
                    "maximum_operations": None,
                    "single_output_tensor": False,
                    "output_tensor_count": len(exits),
                    "exempt_from_general_span_bound": True,
                },
            }
        )
        registered_count += 1
    rejection_counts: dict[str, int] = defaultdict(int)
    for row in rejections:
        rejection_counts[str(row["reason_code"])] += 1
    return {
        "candidates": candidates,
        "rejections": rejections,
        "audit": {
            "considered_subspans": considered,
            "retained_candidates": len(candidates),
            "rejected_subspans": len(rejections),
            "rejection_reason_counts": dict(sorted(rejection_counts.items())),
            "minimum_operations": minimum_operations,
            "maximum_operations": maximum_operations,
            "registered_execution_units": registered_count,
            "enumeration_contract": "bounded-contiguous-topological-subspans",
        },
    }


def build_flat_op_structure_candidates(
    profile: dict[str, Any],
    *,
    maximum_operations: int = 20,
    minimum_operations: int = 2,
) -> list[dict[str, Any]]:
    """Compatibility wrapper returning only retained Stage-1 candidates."""

    return enumerate_flat_op_structure_candidates(
        profile,
        maximum_operations=maximum_operations,
        minimum_operations=minimum_operations,
    )["candidates"]


def build_flat_op_singleton_fallbacks(
    profile: dict[str, Any]
) -> list[dict[str, Any]]:
    """Return one explicit complete-coverage fallback per FlatOp."""

    view = FlatOpGraphView(profile)
    fingerprint = flat_op_profile_fingerprint(profile)
    rows = []
    for index, operation_id in enumerate(view.operation_ids):
        operation = view.operation(operation_id)
        selected = {operation_id}
        rows.append(
            {
                "fallback_id": f"FOU{index:03d}",
                "analysis_granularity": "flat-operation",
                "profile_fingerprint": fingerprint,
                "start": index,
                "end": index,
                "operation_ids": [operation_id],
                "operation_paths": [operation["path"]],
                "operation_types": [operation["op_type"]],
                "top_module_ids": [int(operation["top_module_id"])],
                "policy_operation_ids": (
                    [operation_id] if operation["policy_bearing"] else []
                ),
                "entry_tensors": _boundary_inputs(view, selected),
                "exit_tensors": _boundary_outputs(view, selected),
                "unit_type": "flat-operation-singleton",
                "structural_status": "supported",
                "next_stage": "flat-op-resource-feasibility",
            }
        )
    return rows
