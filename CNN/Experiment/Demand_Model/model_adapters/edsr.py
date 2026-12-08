"""Static SALF profile construction for the standard EDSR x2 topology.

The adapter describes EDSR at the same top-level analysis granularity used by
SALF. It intentionally does not import PyTorch: the graph is derived from the
published EDSR structure and can be generated in the analysis environment.
"""

from __future__ import annotations

from math import prod
from typing import Any, Dict, Iterable, List


Profile = Dict[str, Any]


def _shape(batch: int, channels: int, height: int, width: int) -> List[int]:
    return [batch, channels, height, width]


def _elements(shape: Iterable[int]) -> int:
    return int(prod(shape))


def _activation_traffic_bytes(
    input_shapes: List[List[int]], output_shapes: List[List[int]], activation_bits: int
) -> int:
    """Layer-wise read plus write traffic used as a transparent baseline proxy."""
    if activation_bits <= 0 or activation_bits % 8:
        raise ValueError("activation_bits must be a positive multiple of 8")
    bytes_per_activation = activation_bits // 8
    return bytes_per_activation * sum(
        _elements(shape) for shape in [*input_shapes, *output_shapes]
    )


def _module(
    module_id: str,
    name: str,
    module_type: str,
    input_shapes: List[List[int]],
    output_shapes: List[List[int]],
    mac_count: int,
    activation_bits: int,
    *,
    is_composite: bool = False,
    annotations: List[str] | None = None,
    attributes: Dict[str, Any] | None = None,
) -> Profile:
    return {
        "id": module_id,
        "name": name,
        "module_type": module_type,
        "input_shapes": input_shapes,
        "output_shapes": output_shapes,
        "mac_count": int(mac_count),
        "layerwise_activation_traffic_bytes": _activation_traffic_bytes(
            input_shapes, output_shapes, activation_bits
        ),
        "is_composite": is_composite,
        "internal_dataflow_annotations": annotations or [],
        "attributes": attributes or {},
    }


def build_edsr_x2_salf_profile(
    *,
    input_height: int = 540,
    input_width: int = 960,
    n_resblocks: int = 16,
    n_feats: int = 64,
    n_colors: int = 3,
    activation_bits: int = 8,
) -> Profile:
    """Build a normalized top-level graph/profile for a standard EDSR x2 model.

    ``input_height`` and ``input_width`` refer to the low-resolution EDSR
    input. The default 960x540 profile therefore produces a 1920x1080 output.
    The residual blocks and x2 upsampler follow ``EDSR-PyTorch/src/model/edsr.py``.
    """
    if min(input_height, input_width, n_resblocks, n_feats, n_colors) <= 0:
        raise ValueError("EDSR dimensions and block counts must be positive")

    batch = 1
    lr_rgb = _shape(batch, n_colors, input_height, input_width)
    lr_feat = _shape(batch, n_feats, input_height, input_width)
    hr_feat = _shape(batch, n_feats, input_height * 2, input_width * 2)
    hr_rgb = _shape(batch, n_colors, input_height * 2, input_width * 2)
    modules: List[Profile] = []
    dependencies: List[Profile] = []

    def add_dependency(source: str, target: str, target_input_index: int = 0) -> None:
        dependencies.append(
            {
                "source": source,
                "target": target,
                "source_tensor": f"Y_{source[1:]}",
                "source_output_index": 0,
                "target_input_index": target_input_index,
            }
        )

    modules.append(
        _module(
            "M0", "sub_mean", "MeanShift", [lr_rgb], [lr_rgb], 0, activation_bits,
            attributes={"role": "input_normalization"},
        )
    )
    modules.append(
        _module(
            "M1", "head_conv", "Conv2d", [lr_rgb], [lr_feat],
            input_height * input_width * n_colors * n_feats * 3 * 3,
            activation_bits,
            attributes={"kernel_size": 3, "stride": 1, "padding": 1},
        )
    )
    add_dependency("M0", "M1")

    previous = "M1"
    residual_ids: List[str] = []
    residual_macs = 2 * input_height * input_width * n_feats * n_feats * 3 * 3
    for block_index in range(n_resblocks):
        module_id = f"M{block_index + 2}"
        residual_ids.append(module_id)
        modules.append(
            _module(
                module_id,
                f"resblock_{block_index}",
                "ResBlock",
                [lr_feat],
                [lr_feat],
                residual_macs,
                activation_bits,
                is_composite=True,
                annotations=["internal-conv-relu-conv", "internal-residual-add"],
                attributes={"kernel_size": 3, "res_scale": 1.0},
            )
        )
        add_dependency(previous, module_id)
        previous = module_id

    body_tail_id = f"M{n_resblocks + 2}"
    modules.append(
        _module(
            body_tail_id,
            "body_tail_conv",
            "Conv2d",
            [lr_feat],
            [lr_feat],
            input_height * input_width * n_feats * n_feats * 3 * 3,
            activation_bits,
            attributes={"kernel_size": 3, "stride": 1, "padding": 1},
        )
    )
    add_dependency(previous, body_tail_id)

    residual_add_id = f"M{n_resblocks + 3}"
    modules.append(
        _module(
            residual_add_id,
            "global_residual_add",
            "Add",
            [lr_feat, lr_feat],
            [lr_feat],
            0,
            activation_bits,
            annotations=["multi-input", "residual-merge"],
            attributes={"role": "global_residual"},
        )
    )
    add_dependency("M1", residual_add_id, 0)
    add_dependency(body_tail_id, residual_add_id, 1)

    upsampler_id = f"M{n_resblocks + 4}"
    modules.append(
        _module(
            upsampler_id,
            "upsampler_x2",
            "Upsampler",
            [lr_feat],
            [hr_feat],
            input_height * input_width * n_feats * (n_feats * 4) * 3 * 3,
            activation_bits,
            is_composite=True,
            annotations=["internal-conv", "pixel-shuffle", "scale-conversion-x2"],
            attributes={"scale": 2, "kernel_size": 3},
        )
    )
    add_dependency(residual_add_id, upsampler_id)

    tail_id = f"M{n_resblocks + 5}"
    modules.append(
        _module(
            tail_id,
            "tail_conv",
            "Conv2d",
            [hr_feat],
            [hr_rgb],
            input_height * 2 * input_width * 2 * n_feats * n_colors * 3 * 3,
            activation_bits,
            attributes={"kernel_size": 3, "stride": 1, "padding": 1},
        )
    )
    add_dependency(upsampler_id, tail_id)

    output_id = f"M{n_resblocks + 6}"
    modules.append(
        _module(
            output_id,
            "add_mean",
            "MeanShift",
            [hr_rgb],
            [hr_rgb],
            0,
            activation_bits,
            attributes={"role": "output_denormalization"},
        )
    )
    add_dependency(tail_id, output_id)

    profile: Profile = {
        "schema_version": "salf-profile-v1",
        "model_family": "edsr",
        "model_name": "EDSR-x2",
        "dependency_source": "architecture-derived-explicit",
        "analysis_granularity": "top-level-module",
        "source": "https://github.com/sanghyun-son/EDSR-PyTorch/blob/8dba5581a7502b92de9641eb431130d6c8ca5d7f/src/model/edsr.py",
        "input_shape": lr_rgb,
        "output_shape": hr_rgb,
        "activation_precision_bits": activation_bits,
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
    validate_salf_profile(profile)
    return profile


def validate_salf_profile(profile: Profile) -> None:
    """Validate the minimum graph/profile invariants consumed by SALF adapters."""
    required = {"schema_version", "modules", "dependencies", "input_shape", "output_shape"}
    missing = required.difference(profile)
    if missing:
        raise ValueError(f"Missing profile keys: {sorted(missing)}")
    module_ids = [module["id"] for module in profile["modules"]]
    if len(module_ids) != len(set(module_ids)):
        raise ValueError("Module IDs must be unique")
    known_modules = set(module_ids)
    for module in profile["modules"]:
        for field in ("input_shapes", "output_shapes"):
            shapes = module.get(field, [])
            if not shapes or any(any(dimension <= 0 for dimension in shape) for shape in shapes):
                raise ValueError(f"Invalid {field} for {module['id']}")
    for dependency in profile["dependencies"]:
        if dependency["source"] not in known_modules or dependency["target"] not in known_modules:
            raise ValueError(f"Dependency references an unknown module: {dependency}")


def profile_summary(profile: Profile) -> Dict[str, int]:
    """Return small, serializable summary values for CLI and regression tests."""
    return {
        "module_count": len(profile["modules"]),
        "dependency_count": len(profile["dependencies"]),
        "composite_module_count": sum(
            module["is_composite"] for module in profile["modules"]
        ),
        "mac_count": sum(module["mac_count"] for module in profile["modules"]),
        "layerwise_activation_traffic_bytes": sum(
            module["layerwise_activation_traffic_bytes"] for module in profile["modules"]
        ),
    }
