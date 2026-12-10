"""Pre-RTL implementation contracts for SALF candidate admission.

The analytical mode preserves the existing SALF search space.  The
implementation-constrained mode is deliberately fail-closed: it admits only
YOLOv8n segment patterns covered by the current provisional accelerator plan
and emits an auditable certificate for every structural candidate.  This is
not an RTL or native-code-generation proof.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from salf.profile import ProfileView
from segment_level.stage3.core.performance_utils import (
    execution_module_ids_from_stage2_row,
)


LEGALITY_MODES = ("analytical", "implementation-constrained")
CONTRACT_ID = "yolov8n-provisional-pre-rtl-v1"

_MODULE_CONTRACTS = {
    "Conv": (),
    "C2f": ("composite-module", "split-or-residual", "internal-merge"),
    "SPPF": ("composite-module", "multi-path-pooling", "internal-concat"),
    "Upsample": ("scale-conversion",),
    "Concat": ("multi-input", "concatenation"),
}


@dataclass(frozen=True)
class LegalityCertificate:
    segment_id: str
    mode: str
    contract_id: str
    decision: str
    reason_code: str
    reason: str
    execution_modules: tuple[str, ...]
    module_types: tuple[str, ...]
    resource_model: str
    concat_mode: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["execution_modules"] = list(self.execution_modules)
        payload["module_types"] = list(self.module_types)
        return payload


def _certificate(
    row: dict[str, Any],
    *,
    mode: str,
    decision: str,
    reason_code: str,
    reason: str,
) -> LegalityCertificate:
    execution_ids = execution_module_ids_from_stage2_row(row)
    module_types = tuple(
        token.strip()
        for token in str(row.get("module_types", "")).split("->")
        if token.strip()
    )
    return LegalityCertificate(
        segment_id=str(row.get("segment_id", "")),
        mode=mode,
        contract_id=CONTRACT_ID,
        decision=decision,
        reason_code=reason_code,
        reason=reason,
        execution_modules=tuple(f"M{value}" for value in execution_ids),
        module_types=module_types,
        resource_model=str(row.get("resource_model", "")),
        concat_mode=str(row.get("concat_mode", "")),
    )


def _module_contract_error(
    profile: ProfileView,
    execution_ids: list[int],
) -> tuple[str, str] | None:
    for module_id in execution_ids:
        module = profile.module(f"M{module_id}")
        module_type = str(module.get("module_type", ""))
        required = _MODULE_CONTRACTS.get(module_type)
        if required is None:
            return (
                "unsupported-module-type",
                f"M{module_id} uses unregistered module type {module_type!r}",
            )
        annotations = set(map(str, module.get("internal_dataflow_annotations", [])))
        missing = sorted(set(required) - annotations)
        if missing:
            return (
                "missing-module-contract-annotation",
                f"M{module_id} ({module_type}) lacks annotations {missing}",
            )
    return None


def _single_output_contract_error(
    profile: ProfileView,
    execution_ids: list[int],
) -> tuple[str, str] | None:
    selected = {f"M{value}" for value in execution_ids}
    boundary_producers = {
        module_id
        for module_id in selected
        if not profile.consumers[module_id]
        or any(consumer not in selected for consumer in profile.consumers[module_id])
    }
    if len(boundary_producers) != 1:
        return (
            "non-single-output-segment",
            "the provisional execution-unit contract requires exactly one output-producing module; "
            f"found {sorted(boundary_producers)}",
        )
    return None


def _concat_alignment_error(
    profile: ProfileView,
    execution_ids: list[int],
) -> tuple[str, str] | None:
    for module_id in execution_ids:
        label = f"M{module_id}"
        if str(profile.module(label).get("module_type", "")) != "Concat":
            continue
        sources = profile.sources[label]
        if len(sources) < 2:
            return (
                "invalid-concat-source-count",
                f"{label} does not have at least two explicit input sources",
            )
        spatial_shapes = set()
        for source in sources:
            outputs = profile.module(source).get("output_shapes", [])
            if len(outputs) != 1 or len(outputs[0]) < 4:
                return (
                    "unverifiable-concat-shape",
                    f"{source} does not expose one NCHW output for {label}",
                )
            spatial_shapes.add(tuple(map(int, outputs[0][-2:])))
        if len(spatial_shapes) != 1:
            return (
                "concat-spatial-misalignment",
                f"{label} sources have different spatial shapes {sorted(spatial_shapes)}",
            )
    return None


def assess_yolov8n_candidate(
    row: dict[str, Any],
    *,
    normalized_profile: dict[str, Any],
    mode: str,
) -> LegalityCertificate:
    """Return an auditable candidate-level legality decision."""

    if mode not in LEGALITY_MODES:
        raise ValueError(f"unsupported SALF legality mode: {mode}")
    if mode == "analytical":
        return _certificate(
            row,
            mode=mode,
            decision="accepted",
            reason_code="analytical-model-registered",
            reason="accepted by the registered analytical resource/dataflow model",
        )

    segment_type = str(row.get("segment_type", ""))
    resource_model = str(row.get("resource_model", ""))
    concat_mode = str(row.get("concat_mode", ""))
    execution_ids = execution_module_ids_from_stage2_row(row)
    profile = ProfileView(normalized_profile)

    if segment_type == "terminal-head":
        return _certificate(
            row,
            mode=mode,
            decision="rejected",
            reason_code="terminal-fusion-outside-contract",
            reason="Detect remains a registered module fallback before DFL/formatting/NMS",
        )
    module_error = _module_contract_error(profile, execution_ids)
    if module_error is not None:
        return _certificate(
            row,
            mode=mode,
            decision="rejected",
            reason_code=module_error[0],
            reason=module_error[1],
        )
    output_error = _single_output_contract_error(profile, execution_ids)
    if output_error is not None:
        return _certificate(
            row,
            mode=mode,
            decision="rejected",
            reason_code=output_error[0],
            reason=output_error[1],
        )
    alignment_error = _concat_alignment_error(profile, execution_ids)
    if alignment_error is not None:
        return _certificate(
            row,
            mode=mode,
            decision="rejected",
            reason_code=alignment_error[0],
            reason=alignment_error[1],
        )

    if segment_type.startswith("linear-simple"):
        if resource_model != "linear_sequential":
            return _certificate(
                row,
                mode=mode,
                decision="rejected",
                reason_code="unregistered-linear-resource-model",
                reason=f"linear segment uses resource model {resource_model!r}",
            )
        if len(execution_ids) > 5:
            return _certificate(
                row,
                mode=mode,
                decision="rejected",
                reason_code="undocumented-linear-span",
                reason="the provisional hardware mapping documents at most five top-level modules per linear segment",
            )
        types = [str(profile.module(f"M{value}")["module_type"]) for value in execution_ids]
        if "SPPF" in types and types[-1] != "SPPF":
            return _certificate(
                row,
                mode=mode,
                decision="rejected",
                reason_code="unsupported-post-sppf-fusion",
                reason="the provisional SPPF contract requires SPPF to terminate its linear segment",
            )
        return _certificate(
            row,
            mode=mode,
            decision="accepted",
            reason_code="provisional-linear-contract",
            reason="covered by the Conv/C2f/SPPF shared-buffer linear execution contract",
        )

    if segment_type in {"neck-branch-upsample", "neck-branch-downsample"}:
        conservative_dram = (
            str(row.get("boundary_policy", "")) == "conservative-dram"
            and concat_mode == "materialized-dram-backed"
            and resource_model == "branch_concat_consumer_conservative_dram"
        )
        if resource_model not in {
            "branch_concat_consumer_full_onchip",
            "branch_concat_consumer_conservative_dram",
        }:
            return _certificate(
                row,
                mode=mode,
                decision="rejected",
                reason_code="unregistered-branch-resource-model",
                reason=f"branch segment uses resource model {resource_model!r}",
            )
        if concat_mode != "full-on-chip" and not conservative_dram:
            return _certificate(
                row,
                mode=mode,
                decision="rejected",
                reason_code="concat-not-retained-on-chip",
                reason="the provisional branch contract requires full-on-chip Concat retention",
            )
        if not conservative_dram and str(row.get("lateral_lifetime_model", "")) != (
            "full-onchip-retained-until-concat-consumption"
        ):
            return _certificate(
                row,
                mode=mode,
                decision="rejected",
                reason_code="unregistered-lateral-lifetime",
                reason="the branch candidate lacks the registered lateral-tensor lifetime model",
            )
        if segment_type == "neck-branch-upsample" and not (
            str(row.get("upsample_scale", "")) == "2x2"
            and str(row.get("upsample_mapping", ""))
            == "nearest_scale_mapping_worstcase_halo0"
        ):
            return _certificate(
                row,
                mode=mode,
                decision="rejected",
                reason_code="unregistered-upsample-mapping",
                reason="only the registered nearest-neighbor 2x2 Upsample mapping is covered",
            )
        return _certificate(
            row,
            mode=mode,
            decision="accepted",
            reason_code=(
                "conservative-dram-branch-contract"
                if conservative_dram
                else "provisional-branch-concat-contract"
            ),
            reason=(
                "covered by explicit cross-unit DRAM materialization and the registered branch/Concat mapping"
                if conservative_dram
                else "covered by the registered branch lifetime, alignment, Concat, and shared-buffer model"
            ),
        )

    return _certificate(
        row,
        mode=mode,
        decision="rejected",
        reason_code="unregistered-segment-type",
        reason=f"segment type {segment_type!r} has no provisional implementation contract",
    )


def annotate_yolov8n_candidates(
    rows: list[dict[str, Any]],
    *,
    normalized_profile: dict[str, Any],
    mode: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Annotate rows and return one certificate per candidate segment."""

    annotated: list[dict[str, Any]] = []
    certificates: list[dict[str, Any]] = []
    for row in rows:
        certificate = assess_yolov8n_candidate(
            row,
            normalized_profile=normalized_profile,
            mode=mode,
        )
        payload = dict(row)
        payload.update(
            {
                "legality_mode": certificate.mode,
                "legality_contract_id": certificate.contract_id,
                "legality_decision": certificate.decision,
                "legality_reason_code": certificate.reason_code,
                "legality_reason": certificate.reason,
            }
        )
        annotated.append(payload)
        certificates.append(certificate.to_dict())
    return annotated, certificates


__all__ = [
    "CONTRACT_ID",
    "LEGALITY_MODES",
    "LegalityCertificate",
    "annotate_yolov8n_candidates",
    "assess_yolov8n_candidate",
]
