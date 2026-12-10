"""Method-neutral contracts for tensors crossing execution-unit boundaries.

The conservative contract is deliberately fail-closed: every tensor produced
outside an execution unit is charged as a DRAM input, and every output leaving
the unit is charged as a DRAM output.  Cross-unit on-chip retention requires a
future explicit Stage-4 lifetime and allocation proof.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence


LEGACY_MODEL_SPECIFIC = "legacy-model-specific"
CONSERVATIVE_DRAM = "conservative-dram"
BOUNDARY_POLICIES = (LEGACY_MODEL_SPECIFIC, CONSERVATIVE_DRAM)
DEFAULT_BOUNDARY_POLICY = LEGACY_MODEL_SPECIFIC
CONSERVATIVE_CONTRACT_ID = "cross-unit-dram-materialization-v1"


def external_source_ids(
    execution_ids: Sequence[int],
    sources_by_consumer: Mapping[int, Sequence[int]],
) -> tuple[int, ...]:
    """Return the unique graph producers outside one execution unit."""

    selected = set(map(int, execution_ids))
    result: list[int] = []
    for consumer_id in execution_ids:
        for source_id in sources_by_consumer.get(int(consumer_id), ()):
            source_id = int(source_id)
            if source_id not in selected and source_id not in result:
                result.append(source_id)
    return tuple(result)


def conservative_boundary_input_bytes(
    execution_ids: Sequence[int],
    sources_by_consumer: Mapping[int, Sequence[int]],
    output_bytes_by_producer: Mapping[int, int],
) -> tuple[int, tuple[int, ...]]:
    """Charge each distinct external producer tensor once under II reuse."""

    producers = external_source_ids(execution_ids, sources_by_consumer)
    missing = [value for value in producers if value not in output_bytes_by_producer]
    if missing:
        raise ValueError(f"missing boundary tensor sizes for producers {missing}")
    return sum(int(output_bytes_by_producer[value]) for value in producers), producers


def boundary_policy_annotation(policy: str) -> dict[str, object]:
    if policy not in BOUNDARY_POLICIES:
        raise ValueError(f"unsupported execution-unit boundary policy: {policy}")
    if policy == CONSERVATIVE_DRAM:
        return {
            "boundary_policy": policy,
            "boundary_contract_id": CONSERVATIVE_CONTRACT_ID,
            "cross_unit_input_treatment": "dram-read",
            "cross_unit_output_treatment": "dram-write",
            "cross_unit_retention_assumed": False,
            "stage4_retention_proof_required": True,
        }
    return {
        "boundary_policy": policy,
        "boundary_contract_id": "model-specific-legacy",
        "cross_unit_input_treatment": "model-specific",
        "cross_unit_output_treatment": "dram-write",
        "cross_unit_retention_assumed": "model-specific",
        "stage4_retention_proof_required": False,
    }
