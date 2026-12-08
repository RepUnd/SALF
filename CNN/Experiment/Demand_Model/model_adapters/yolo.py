"""Normalize the recorded YOLOv8n profile for the SALF model interface.

The existing YOLO analysis consumes a detailed profiler dump because its
specialized C2f, SPPF, Concat, and Detect models need leaf-operation metadata.
This adapter does not discard that source.  It publishes the same top-level
module graph through the normalized SALF schema while retaining a pointer to
the detailed profile used by the compatibility pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from common.module_graph_utils import module_type
from common.yolo_profile_utils import (
    detect_raw_head_shapes,
    infer_sources,
    load_json,
    shape_items,
    top_level_modules,
)
from salf.profile import validate_profile
from segment_level.stage3.core.performance_utils import module_demands_by_id


DEMAND_MODEL_DIR = Path(__file__).resolve().parents[1]
DEFAULT_YOLO_PROFILE = (
    DEMAND_MODEL_DIR.parent
    / "Model_Layer_Profile"
    / "forward_ok"
    / "yolov8n_1920_1080_ceil_fused.json"
)


def _nchw_shapes(value: Any) -> list[list[int]]:
    return [[1, int(c), int(h), int(w)] for c, h, w in shape_items(value)]


def _annotations(kind: str, item: dict[str, Any]) -> list[str]:
    labels: list[str] = []
    if kind in {"C2f", "SPPF", "Detect"}:
        labels.append("composite-module")
    if kind in {"C2f", "Bottleneck"}:
        labels.extend(("split-or-residual", "internal-merge"))
    if kind == "SPPF":
        labels.extend(("multi-path-pooling", "internal-concat"))
    if kind == "Concat":
        labels.extend(("multi-input", "concatenation"))
    if kind == "Upsample":
        labels.append("scale-conversion")
    if kind == "Detect":
        labels.extend(("multi-input", "terminal-raw-head"))
    if len(item.get("source_module_ids", [])) > 1 and "multi-input" not in labels:
        labels.append("multi-input")
    return labels


def build_yolov8n_salf_profile(
    profile_json: str | Path = DEFAULT_YOLO_PROFILE,
    *,
    activation_bits: int = 8,
    weight_bits: int = 8,
) -> dict[str, Any]:
    """Return the explicit YOLOv8n top-level graph in SALF profile schema."""

    if activation_bits <= 0 or activation_bits % 8:
        raise ValueError("activation_bits must be a positive multiple of 8")
    if weight_bits <= 0 or weight_bits % 8:
        raise ValueError("weight_bits must be a positive multiple of 8")

    source_path = Path(profile_json).resolve()
    dump = load_json(source_path)
    top = top_level_modules(dump)
    if not top:
        raise ValueError(f"No top-level YOLO modules found in {source_path}")
    sources, _ = infer_sources(top)
    demands = module_demands_by_id(
        source_path,
        bytes_act=activation_bits // 8,
        bytes_w=weight_bits // 8,
    )

    modules: list[dict[str, Any]] = []
    dependencies: list[dict[str, Any]] = []
    for item in top:
        module_index = int(item["index"])
        module_id = f"M{module_index}"
        kind = module_type(item)
        input_shapes = _nchw_shapes(item.get("input_shape"))
        if kind == "Detect":
            output_shapes = detect_raw_head_shapes(dump, module_index)
        else:
            output_shapes = _nchw_shapes(item.get("output_shape"))
        if not input_shapes or not output_shapes:
            raise ValueError(f"M{module_index} has an unsupported tensor shape")

        demand = demands.get(module_index, {})
        annotations = _annotations(kind, item)
        modules.append(
            {
                "id": module_id,
                "name": str(item.get("path", module_id)),
                "module_type": kind,
                "input_shapes": input_shapes,
                "output_shapes": output_shapes,
                "mac_count": int(demand.get("macs", 0)),
                "layerwise_activation_traffic_bytes": int(
                    demand.get("act_bytes", 0)
                ),
                "is_composite": "composite-module" in annotations,
                "internal_dataflow_annotations": annotations,
                "attributes": {
                    "source_module_ids": [
                        int(value) for value in item.get("source_module_ids", [])
                    ],
                    "profiler_path": str(item.get("path", "")),
                    "profiler_module_type": str(item.get("module_type", "")),
                    "parameter_count": int(item.get("params", 0)),
                },
            }
        )
        for target_input_index, source_index in enumerate(sources[module_index]):
            dependencies.append(
                {
                    "source": f"M{source_index}",
                    "target": module_id,
                    "source_tensor": f"Y_{source_index}",
                    "source_output_index": 0,
                    "target_input_index": target_input_index,
                }
            )

    detect_modules = [module for module in modules if module["module_type"] == "Detect"]
    if len(detect_modules) != 1:
        raise ValueError("The current YOLOv8n adapter expects one Detect module")
    profile = {
        "schema_version": "salf-profile-v1",
        "model_family": "yolov8n",
        "model_name": "YOLOv8n",
        "dependency_source": "model-definition-explicit",
        "analysis_granularity": "top-level-module",
        "source": str(source_path),
        "source_profile_schema_version": dump.get("source_profile_schema_version", dump.get("schema_version")),
        "input_shape": modules[0]["input_shapes"][0],
        "output_shape": detect_modules[0]["output_shapes"],
        "activation_precision_bits": activation_bits,
        "weight_precision_bits": weight_bits,
        "execution_boundary": "raw-detect-head-tensors-before-dfl-decode-and-nms",
        "modules": modules,
        "dependencies": dependencies,
        "composite_module_annotations": [
            {
                "module_id": module["id"],
                "annotations": module["internal_dataflow_annotations"],
            }
            for module in modules
            if module["is_composite"]
        ],
    }
    validate_profile(profile)
    return profile

