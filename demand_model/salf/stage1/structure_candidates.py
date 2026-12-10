"""Generate connected interval candidates from a normalized SALF graph."""

from __future__ import annotations

from typing import Any

from salf.profile import ProfileView


def _labels(values: list[str]) -> str:
    return ",".join(values) or "-"


def _entry_sources(view: ProfileView, module_ids: list[str]) -> list[str]:
    selected = set(module_ids)
    return sorted(
        {
            source
            for module_id in module_ids
            for source in view.sources[module_id]
            if source not in selected
        },
        key=view.module_index,
    )


def _exit_sources(view: ProfileView, module_ids: list[str]) -> list[str]:
    selected = set(module_ids)
    return [
        module_id
        for module_id in module_ids
        if any(consumer not in selected for consumer in view.consumers[module_id])
        or not view.consumers[module_id]
    ]


def _candidate_type(types: list[str]) -> tuple[str, str]:
    if "Add" in types:
        return "residual-branch", "contains multi-input residual Add"
    if "Upsampler" in types:
        return "scale-transition", "contains Conv+PixelShuffle scale conversion"
    if "ResBlock" in types:
        return "linear-composite", "contains one or more internal residual blocks"
    return "linear-simple", "connected local operator path"


def build_structure_candidates(profile: dict[str, Any]) -> list[dict[str, Any]]:
    """Enumerate all length>=2 candidates along connected module-order chains.

    EDSR has one canonical execution order plus an additional long residual
    dependency. Intervals that contain the Add are retained and annotated as
    branch candidates; their secondary input is handled by Stage 2.
    """
    view = ProfileView(profile)
    module_ids = view.module_ids
    consecutive_edges = {
        (source, target)
        for target, sources in view.sources.items()
        for source in sources
    }

    chains: list[list[str]] = []
    current = [module_ids[0]]
    for previous, module_id in zip(module_ids, module_ids[1:]):
        if (previous, module_id) in consecutive_edges:
            current.append(module_id)
        else:
            if len(current) >= 2:
                chains.append(current)
            current = [module_id]
    if len(current) >= 2:
        chains.append(current)

    rows: list[dict[str, Any]] = []
    candidate_index = 0
    for chain in chains:
        for start in range(len(chain) - 1):
            for end in range(start + 2, len(chain) + 1):
                selected = chain[start:end]
                types = [str(view.module(module_id)["module_type"]) for module_id in selected]
                segment_type, reason = _candidate_type(types)
                entries = _entry_sources(view, selected)
                exits = _exit_sources(view, selected)
                internal_edges = [
                    f"{source}->{target}"
                    for target in selected
                    for source in view.sources[target]
                    if source in selected
                ]
                rows.append(
                    {
                        "segment_id": f"C{candidate_index}",
                        "segment_type": segment_type,
                        "topology": "->".join(selected),
                        "modules": _labels(selected),
                        "execution_modules": _labels(selected),
                        "module_types": "->".join(types),
                        "module_count": len(selected),
                        "entry_sources": _labels(entries),
                        "exit_sources": _labels(exits),
                        "internal_edges": _labels(internal_edges),
                        "contains_residual_add": "yes" if "Add" in types else "no",
                        "contains_upsampler": "yes" if "Upsampler" in types else "no",
                        "next_stage": "resource-feasibility",
                        "reason": reason,
                    }
                )
                candidate_index += 1
    return rows
