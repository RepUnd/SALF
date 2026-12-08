"""Schema and validation for an explicitly connected FlatOp DAG.

This schema is intentionally separate from the existing top-level-module SALF
profile.  A FlatOp cache can therefore never be mistaken for a module-level
cache merely because both were derived from the same profiler dump.
"""

from __future__ import annotations

from collections import deque
import hashlib
import json
from typing import Any


SCHEMA_VERSION = 1
ANALYSIS_GRANULARITY = "flat-operation"


def _shape(shape: Any, *, context: str) -> tuple[int, ...]:
    if not isinstance(shape, list) or not shape:
        raise ValueError(f"{context} must be a non-empty integer shape")
    values = tuple(int(value) for value in shape)
    if any(value <= 0 for value in values):
        raise ValueError(f"{context} contains a non-positive extent: {shape}")
    return values


def validate_flat_op_profile(profile: dict[str, Any]) -> None:
    """Validate identity, dependency, port, and topological-order contracts."""

    required = {
        "schema_version",
        "analysis_granularity",
        "model_family",
        "operations",
        "dependencies",
        "model_inputs",
        "model_outputs",
    }
    missing = required.difference(profile)
    if missing:
        raise ValueError(f"missing FlatOp profile keys: {sorted(missing)}")
    if int(profile["schema_version"]) != SCHEMA_VERSION:
        raise ValueError("unsupported FlatOp profile schema version")
    if profile["analysis_granularity"] != ANALYSIS_GRANULARITY:
        raise ValueError("FlatOp profile must use analysis_granularity=flat-operation")

    operations = profile["operations"]
    if not isinstance(operations, list) or not operations:
        raise ValueError("FlatOp profile must contain operations")
    ids = [str(operation.get("id", "")) for operation in operations]
    if any(not operation_id for operation_id in ids):
        raise ValueError("every FlatOp requires a non-empty id")
    if len(ids) != len(set(ids)):
        raise ValueError("FlatOp ids must be unique")
    paths = [str(operation.get("path", "")) for operation in operations]
    if any(not path for path in paths) or len(paths) != len(set(paths)):
        raise ValueError("FlatOp paths must be non-empty and unique")

    by_id = {str(operation["id"]): operation for operation in operations}
    order = {operation_id: index for index, operation_id in enumerate(ids)}
    for operation in operations:
        if not str(operation.get("op_type", "")):
            raise ValueError(f"{operation['id']} has no op_type")
        if operation.get("top_module_id") is None:
            raise ValueError(f"{operation['id']} has no top_module_id")
        inputs = operation.get("input_shapes", [])
        outputs = operation.get("output_shapes", [])
        if not isinstance(inputs, list) or not isinstance(outputs, list) or not outputs:
            raise ValueError(f"{operation['id']} has invalid input/output shape lists")
        for index, shape in enumerate(inputs):
            _shape(shape, context=f"{operation['id']} input {index}")
        for index, shape in enumerate(outputs):
            _shape(shape, context=f"{operation['id']} output {index}")

    incoming_ports: set[tuple[str, int]] = set()
    adjacency = {operation_id: [] for operation_id in ids}
    indegree = {operation_id: 0 for operation_id in ids}
    for edge in profile["dependencies"]:
        source = str(edge.get("source", ""))
        target = str(edge.get("target", ""))
        if source not in by_id or target not in by_id:
            raise ValueError(f"dependency references an unknown FlatOp: {edge}")
        source_output = int(edge.get("source_output", 0))
        target_input = int(edge.get("target_input", 0))
        if not 0 <= source_output < len(by_id[source]["output_shapes"]):
            raise ValueError(f"dependency has invalid source port: {edge}")
        if not 0 <= target_input < len(by_id[target]["input_shapes"]):
            raise ValueError(f"dependency has invalid target port: {edge}")
        port = (target, target_input)
        if port in incoming_ports:
            raise ValueError(f"multiple producers drive one FlatOp input port: {edge}")
        incoming_ports.add(port)
        if order[source] >= order[target]:
            raise ValueError(f"dependency violates stored topological order: {edge}")
        source_shape = tuple(by_id[source]["output_shapes"][source_output])
        target_shape = tuple(by_id[target]["input_shapes"][target_input])
        if source_shape != target_shape:
            raise ValueError(
                "dependency tensor shapes disagree: "
                f"{source}[{source_output}]={source_shape} -> "
                f"{target}[{target_input}]={target_shape}"
            )
        adjacency[source].append(target)
        indegree[target] += 1

    queue = deque(operation_id for operation_id in ids if indegree[operation_id] == 0)
    visited = 0
    while queue:
        source = queue.popleft()
        visited += 1
        for target in adjacency[source]:
            indegree[target] -= 1
            if indegree[target] == 0:
                queue.append(target)
    if visited != len(ids):
        raise ValueError("FlatOp dependencies contain a cycle")

    for endpoint_name in ("model_inputs", "model_outputs"):
        endpoints = profile[endpoint_name]
        if not isinstance(endpoints, list) or not endpoints:
            raise ValueError(f"{endpoint_name} must be non-empty")
        for endpoint in endpoints:
            operation_id = str(endpoint.get("operation", ""))
            if operation_id not in by_id:
                raise ValueError(f"{endpoint_name} references unknown operation")
            port_name = "input" if endpoint_name == "model_inputs" else "output"
            port = int(endpoint.get(port_name, 0))
            shapes = by_id[operation_id][f"{port_name}_shapes"]
            if not 0 <= port < len(shapes):
                raise ValueError(f"{endpoint_name} references invalid port")

    for unit in profile.get("registered_execution_units", []):
        operation_ids = [str(value) for value in unit.get("operation_ids", [])]
        if not operation_ids or any(value not in by_id for value in operation_ids):
            raise ValueError("registered execution unit references unknown operations")
        if len(operation_ids) != len(set(operation_ids)):
            raise ValueError("registered execution unit repeats an operation")
        outputs = unit.get("output_tensors", [])
        if not outputs:
            raise ValueError("registered execution unit requires output tensors")
        for endpoint in outputs:
            operation_id = str(endpoint.get("operation", ""))
            output = int(endpoint.get("output", 0))
            if operation_id not in operation_ids:
                raise ValueError(
                    "registered execution-unit output must be produced by the unit"
                )
            if not 0 <= output < len(by_id[operation_id]["output_shapes"]):
                raise ValueError("registered execution unit references invalid output")


def flat_op_profile_fingerprint(profile: dict[str, Any]) -> str:
    """Return a stable cache identity for the executable FlatOp graph."""

    validate_flat_op_profile(profile)
    payload = {
        "schema_version": profile["schema_version"],
        "analysis_granularity": profile["analysis_granularity"],
        "model_family": profile["model_family"],
        "activation_precision_bits": profile.get("activation_precision_bits"),
        "operations": profile["operations"],
        "dependencies": profile["dependencies"],
        "model_inputs": profile["model_inputs"],
        "model_outputs": profile["model_outputs"],
        "registered_execution_units": profile.get("registered_execution_units", []),
        "execution_boundary": profile.get("execution_boundary"),
        "operator_contract": profile.get("operator_contract"),
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class FlatOpGraphView:
    """Indexed read-only view over a validated FlatOp profile."""

    def __init__(self, profile: dict[str, Any]):
        validate_flat_op_profile(profile)
        self.profile = profile
        self.operations = {
            str(operation["id"]): operation for operation in profile["operations"]
        }
        self.operation_ids = list(self.operations)
        self.sources = {operation_id: [] for operation_id in self.operation_ids}
        self.consumers = {operation_id: [] for operation_id in self.operation_ids}
        for edge in profile["dependencies"]:
            source = str(edge["source"])
            target = str(edge["target"])
            self.sources[target].append(edge)
            self.consumers[source].append(edge)

    def operation(self, operation_id: str) -> dict[str, Any]:
        return self.operations[str(operation_id)]

    def operations_in_module(self, module_id: int) -> list[dict[str, Any]]:
        return [
            operation
            for operation in self.operations.values()
            if int(operation["top_module_id"]) == int(module_id)
        ]
