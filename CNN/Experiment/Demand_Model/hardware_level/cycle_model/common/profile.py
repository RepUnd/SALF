from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from hardware_level.cycle_model.common.data_types import LayerTransform


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return data


def top_level_modules(profile: dict[str, Any]) -> dict[int, dict[str, Any]]:
    modules: dict[int, dict[str, Any]] = {}
    for layer in profile.get("layers", []):
        if not isinstance(layer, dict) or layer.get("depth") != 0:
            continue
        match = re.fullmatch(r"model\.(\d+)", str(layer.get("path", "")))
        if match:
            modules[int(match.group(1))] = layer
    return modules


def chw(shape: Any) -> tuple[int, int, int]:
    if not isinstance(shape, list) or len(shape) != 4:
        raise ValueError(f"Expected NCHW shape, got: {shape}")
    return int(shape[1]), int(shape[2]), int(shape[3])


def load_segment_spec(path: Path) -> dict[str, Any]:
    spec = load_json(path)
    if not isinstance(spec.get("modules"), list) or not spec["modules"]:
        raise ValueError(f"Segment spec has no modules: {path}")
    return spec


def build_layer_transforms(profile_path: Any, spec_path: Any) -> tuple[dict[str, Any], list[LayerTransform]]:
    profile = load_json(profile_path) if not isinstance(profile_path, dict) else profile_path
    spec = load_segment_spec(spec_path) if not isinstance(spec_path, dict) else spec_path
    modules = top_level_modules(profile)
    transforms: list[LayerTransform] = []

    for transform_spec in spec["modules"]:
        module_id = int(transform_spec["module_id"])
        module = modules[module_id]
        input_c, input_h, input_w = chw(module["input_shape"])
        output_c, output_h, output_w = chw(module["output_shape"])
        transforms.append(
            LayerTransform(
                module_id=module_id,
                module_type=str(module["module_type"]),
                input_c=input_c,
                input_h=input_h,
                input_w=input_w,
                output_c=output_c,
                output_h=output_h,
                output_w=output_w,
                kernel_h=int(transform_spec["effective_kernel"][0]),
                kernel_w=int(transform_spec["effective_kernel"][1]),
                stride_h=int(transform_spec["stride"][0]),
                stride_w=int(transform_spec["stride"][1]),
                padding_h=int(transform_spec["padding"][0]),
                padding_w=int(transform_spec["padding"][1]),
            )
        )
    return spec, transforms
