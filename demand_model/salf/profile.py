"""Normalized SALF profile loading and graph helpers."""

from __future__ import annotations

import json
import re
from math import prod
from pathlib import Path
from typing import Any, Iterable


def module_sort_key(module_id: str) -> tuple[int, str]:
    text = str(module_id)
    match = re.fullmatch(r"M(\d+)", text)
    return (int(match.group(1)), text) if match else (10**9, text)


def shape_elements(shape: Iterable[int]) -> int:
    return int(prod(int(value) for value in shape))


def shapes_bytes(shapes: Iterable[Iterable[int]], bytes_act: int) -> int:
    return sum(shape_elements(shape) for shape in shapes) * bytes_act


def load_profile(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as stream:
        profile = json.load(stream)
    validate_profile(profile)
    return profile


def write_profile(path: str | Path, profile: dict[str, Any]) -> None:
    validate_profile(profile)
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        json.dump(profile, stream, indent=2)
        stream.write("\n")


def validate_profile(profile: dict[str, Any]) -> None:
    required = {
        "schema_version",
        "model_family",
        "modules",
        "dependencies",
        "input_shape",
        "output_shape",
    }
    missing = required.difference(profile)
    if missing:
        raise ValueError(f"Missing normalized SALF profile keys: {sorted(missing)}")
    ids = [str(module.get("id", "")) for module in profile["modules"]]
    if not ids or any(not module_id for module_id in ids):
        raise ValueError("Every SALF module requires a non-empty id")
    if len(ids) != len(set(ids)):
        raise ValueError("SALF module ids must be unique")
    known = set(ids)
    for edge in profile["dependencies"]:
        if str(edge.get("source")) not in known or str(edge.get("target")) not in known:
            raise ValueError(f"Dependency references an unknown module: {edge}")


class ProfileView:
    """Indexed view over the normalized graph and tensor metadata."""

    def __init__(self, profile: dict[str, Any]):
        validate_profile(profile)
        self.profile = profile
        self.modules = {
            str(module["id"]): module
            for module in sorted(profile["modules"], key=lambda item: module_sort_key(item["id"]))
        }
        self.module_ids = list(self.modules)
        self.sources = {module_id: [] for module_id in self.module_ids}
        self.consumers = {module_id: [] for module_id in self.module_ids}
        for edge in profile["dependencies"]:
            source = str(edge["source"])
            target = str(edge["target"])
            if source not in self.sources[target]:
                self.sources[target].append(source)
            if target not in self.consumers[source]:
                self.consumers[source].append(target)

    def module(self, module_id: str) -> dict[str, Any]:
        return self.modules[str(module_id)]

    def module_index(self, module_id: str) -> int:
        return self.module_ids.index(str(module_id))

    def activation_bytes(self) -> int:
        bits = int(self.profile.get("activation_precision_bits", 8))
        if bits <= 0 or bits % 8:
            raise ValueError("activation precision must be a positive multiple of 8")
        return bits // 8

    def module_output_bytes(self, module_id: str, bytes_act: int) -> int:
        return shapes_bytes(self.module(module_id)["output_shapes"], bytes_act)

    def module_input_bytes(self, module_id: str, bytes_act: int) -> int:
        return shapes_bytes(self.module(module_id)["input_shapes"], bytes_act)

    def boundary_input_bytes(self, module_ids: Iterable[str], bytes_act: int) -> int:
        selected = set(module_ids)
        external_sources: set[str] = set()
        model_input_bytes = 0
        for module_id in selected:
            sources = self.sources[module_id]
            if not sources:
                model_input_bytes += self.module_input_bytes(module_id, bytes_act)
            external_sources.update(source for source in sources if source not in selected)
        return model_input_bytes + sum(
            self.module_output_bytes(source, bytes_act) for source in external_sources
        )

    def boundary_output_bytes(self, module_ids: Iterable[str], bytes_act: int) -> int:
        selected = set(module_ids)
        boundary_sources = {
            module_id
            for module_id in selected
            if any(consumer not in selected for consumer in self.consumers[module_id])
            or not self.consumers[module_id]
        }
        return sum(
            self.module_output_bytes(module_id, bytes_act)
            for module_id in boundary_sources
        )
