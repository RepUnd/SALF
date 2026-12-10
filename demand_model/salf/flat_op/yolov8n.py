"""Expand the fused YOLOv8n profiler dump into an explicit FlatOp DAG."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

from common.yolo_profile_utils import infer_sources, top_level_modules

from .attribute_contracts import require, validate_spatial_leaf

from .profile import (
    ANALYSIS_GRANULARITY,
    SCHEMA_VERSION,
    flat_op_profile_fingerprint,
    validate_flat_op_profile,
)


Ref = tuple[str, int]


def _shape_list(value: Any) -> list[list[int]]:
    if isinstance(value, list) and value and all(isinstance(item, (int, float)) for item in value):
        return [[int(item) for item in value]]
    if isinstance(value, list):
        result: list[list[int]] = []
        for item in value:
            result.extend(_shape_list(item))
        return result
    if isinstance(value, dict):
        result = []
        for item in value.values():
            result.extend(_shape_list(item))
        return result
    return []


def _concat_shape(shapes: Iterable[list[int]]) -> list[int]:
    values = [list(shape) for shape in shapes]
    if not values or any(len(shape) != 4 for shape in values):
        raise ValueError(f"Concat requires NCHW inputs: {values}")
    n, _, h, w = values[0]
    if any((shape[0], shape[2], shape[3]) != (n, h, w) for shape in values):
        raise ValueError(f"Concat inputs are not spatially aligned: {values}")
    return [n, sum(shape[1] for shape in values), h, w]


class _Builder:
    def __init__(self, dump: dict[str, Any], *, source_path: str):
        self.dump = dump
        self.source_path = source_path
        self.raw = {
            str(item.get("path")): item
            for item in dump.get("layers", [])
            if isinstance(item, dict) and item.get("path")
        }
        self.operations: list[dict[str, Any]] = []
        self.dependencies: list[dict[str, Any]] = []
        self.module_outputs: dict[int, list[Ref]] = {}
        self.model_inputs: list[dict[str, Any]] = []
        self.consumed_paths: set[str] = set()

    def raw_layer(self, path: str) -> dict[str, Any]:
        try:
            self.consumed_paths.add(path)
            return self.raw[path]
        except KeyError as error:
            raise ValueError(f"required profiler record is missing: {path}") from error

    def add(
        self,
        *,
        op_type: str,
        path: str,
        module_id: int,
        input_shapes: list[list[int]],
        output_shapes: list[list[int]],
        sources: list[Ref],
        attributes: dict[str, Any] | None = None,
        policy_bearing: bool = False,
        terminal: bool = False,
    ) -> str:
        if len(sources) > len(input_shapes):
            raise ValueError(f"{path} has more sources than input ports")
        operation_id = f"O{len(self.operations):03d}"
        self.operations.append(
            {
                "id": operation_id,
                "path": path,
                "op_type": op_type,
                "top_module_id": int(module_id),
                "input_shapes": input_shapes,
                "output_shapes": output_shapes,
                "attributes": dict(attributes or {}),
                "policy_bearing": bool(policy_bearing),
                "terminal": bool(terminal),
            }
        )
        for target_input, (source, source_output) in enumerate(sources):
            self.dependencies.append(
                {
                    "source": source,
                    "source_output": int(source_output),
                    "target": operation_id,
                    "target_input": target_input,
                }
            )
        for target_input in range(len(sources), len(input_shapes)):
            self.model_inputs.append({"operation": operation_id, "input": target_input})
        return operation_id

    def conv(self, wrapper_path: str, module_id: int, sources: list[Ref]) -> Ref:
        conv_path = f"{wrapper_path}.conv"
        conv = self.raw_layer(conv_path)
        validate_spatial_leaf(conv, 'Conv2d')
        activation = self.raw.get(f"{wrapper_path}.act")
        if activation is not None:
            self.consumed_paths.add(f"{wrapper_path}.act")
            require(activation.get('module_type') == 'SiLU', 'unsupported-activation',
                    f'{wrapper_path}: only fused SiLU is registered')
            require(activation.get('input_shape') == conv.get('output_shape')
                    and activation.get('output_shape') == conv.get('output_shape'),
                    'activation-shape-mismatch', f'{wrapper_path}: activation must preserve shape')
        output = _shape_list(
            activation.get("output_shape") if activation is not None else conv.get("output_shape")
        )
        operation_id = self.add(
            op_type="ConvAct" if activation is not None else "Conv2d",
            path=conv_path,
            module_id=module_id,
            input_shapes=_shape_list(conv.get("input_shape")),
            output_shapes=output,
            sources=sources,
            attributes={
                **dict(conv.get("attributes") or {}),
                "activation": "SiLU" if activation is not None else None,
                "fused_activation": activation is not None,
            },
            policy_bearing=True,
        )
        return operation_id, 0

    def raw_conv(self, path: str, module_id: int, sources: list[Ref]) -> Ref:
        conv = self.raw_layer(path)
        validate_spatial_leaf(conv, 'Conv2d')
        operation_id = self.add(
            op_type="Conv2d",
            path=path,
            module_id=module_id,
            input_shapes=_shape_list(conv.get("input_shape")),
            output_shapes=_shape_list(conv.get("output_shape")),
            sources=sources,
            attributes=dict(conv.get("attributes") or {}),
            policy_bearing=True,
        )
        return operation_id, 0

    def split(self, path: str, module_id: int, source: Ref, input_shape: list[int]) -> tuple[Ref, Ref]:
        channels = int(input_shape[1])
        if channels % 2:
            raise ValueError(f"C2f split requires an even channel count: {input_shape}")
        output = list(input_shape)
        output[1] = channels // 2
        operation_id = self.add(
            op_type="ChannelSplit",
            path=path,
            module_id=module_id,
            input_shapes=[list(input_shape)],
            output_shapes=[list(output), list(output)],
            sources=[source],
            attributes={"axis": 1, "sections": [channels // 2, channels // 2], "view_only": True},
        )
        return (operation_id, 0), (operation_id, 1)

    def concat(self, path: str, module_id: int, sources: list[Ref], shapes: list[list[int]], *, terminal: bool = False) -> Ref:
        operation_id = self.add(
            op_type="Concat",
            path=path,
            module_id=module_id,
            input_shapes=[list(shape) for shape in shapes],
            output_shapes=[_concat_shape(shapes)],
            sources=sources,
            attributes={
                "axis": 1,
                "channel_offsets": [sum(shape[1] for shape in shapes[:index]) for index in range(len(shapes))],
                "requires_concurrent_inputs": True,
            },
            terminal=terminal,
        )
        return operation_id, 0

    def add_residual(self, path: str, module_id: int, left: Ref, right: Ref, shape: list[int]) -> Ref:
        operation_id = self.add(
            op_type="Add",
            path=path,
            module_id=module_id,
            input_shapes=[list(shape), list(shape)],
            output_shapes=[list(shape)],
            sources=[left, right],
            attributes={"aligned_elementwise": True, "requires_concurrent_inputs": True},
        )
        return operation_id, 0

    def expand_conv_module(self, module_id: int, inputs: list[Ref]) -> list[Ref]:
        return [self.conv(f"model.{module_id}", module_id, inputs)]

    def expand_c2f(self, module_id: int, inputs: list[Ref]) -> list[Ref]:
        prefix = f"model.{module_id}"
        cv1 = self.conv(f"{prefix}.cv1", module_id, inputs)
        cv1_shape = _shape_list(self.raw_layer(f"{prefix}.cv1.conv")["output_shape"])[0]
        first, current = self.split(f"{prefix}.split", module_id, cv1, cv1_shape)
        concat_refs = [first, current]
        concat_shapes = [
            list(self.operations[int(first[0][1:])]["output_shapes"][first[1]]),
            list(self.operations[int(current[0][1:])]["output_shapes"][current[1]]),
        ]

        bottleneck_pattern = re.compile(rf"{re.escape(prefix)}\.m\.(\d+)$")
        bottlenecks = sorted(
            (
                (int(match.group(1)), layer)
                for path, layer in self.raw.items()
                if (match := bottleneck_pattern.fullmatch(path)) is not None
            ),
            key=lambda item: item[0],
        )
        if not bottlenecks:
            raise ValueError(f"{prefix} contains no explicit Bottleneck records")
        for index, bottleneck in bottlenecks:
            bprefix = f"{prefix}.m.{index}"
            require(bottleneck.get('module_type') == 'Bottleneck'
                    and isinstance(bottleneck.get('residual'), bool),
                    'invalid-bottleneck-contract',
                    f'{bprefix}: expected Bottleneck with explicit boolean residual')
            shortcut = current
            cv1_ref = self.conv(f"{bprefix}.cv1", module_id, [current])
            cv2_ref = self.conv(f"{bprefix}.cv2", module_id, [cv1_ref])
            output_shape = _shape_list(self.raw_layer(f"{bprefix}.cv2.conv")["output_shape"])[0]
            if bool(bottleneck.get("residual")):
                current = self.add_residual(f"{bprefix}.add", module_id, shortcut, cv2_ref, output_shape)
            else:
                current = cv2_ref
            concat_refs.append(current)
            concat_shapes.append(list(output_shape))

        merged = self.concat(f"{prefix}.concat", module_id, concat_refs, concat_shapes)
        return [self.conv(f"{prefix}.cv2", module_id, [merged])]

    def expand_sppf(self, module_id: int, inputs: list[Ref]) -> list[Ref]:
        prefix = f"model.{module_id}"
        cv1 = self.conv(f"{prefix}.cv1", module_id, inputs)
        pool = self.raw_layer(f"{prefix}.m")
        validate_spatial_leaf(pool, 'MaxPool2d')
        require(pool.get('input_shape') == pool.get('output_shape'),
                'unsupported-sppf-pooling', f'{prefix}: repeated pooling must preserve shape')
        pool_shape = _shape_list(pool.get("output_shape"))[0]
        refs = [cv1]
        current = cv1
        for invocation in range(3):
            operation_id = self.add(
                op_type="MaxPool2d",
                path=f"{prefix}.m#{invocation}",
                module_id=module_id,
                input_shapes=[list(pool_shape)],
                output_shapes=[list(pool_shape)],
                sources=[current],
                attributes={**dict(pool.get("attributes") or {}), "invocation": invocation},
            )
            current = (operation_id, 0)
            refs.append(current)
        merged = self.concat(f"{prefix}.concat", module_id, refs, [list(pool_shape)] * 4)
        return [self.conv(f"{prefix}.cv2", module_id, [merged])]

    def expand_upsample(self, module_id: int, inputs: list[Ref]) -> list[Ref]:
        layer = self.raw_layer(f"model.{module_id}")
        attrs = layer.get('attributes') or {}
        require(attrs.get('mode') == 'nearest', 'unsupported-upsample-mode',
                f'M{module_id}: only nearest-neighbor Upsample is registered')
        input_shapes = _shape_list(layer.get("input_shape"))
        output_shapes = _shape_list(layer.get("output_shape"))
        if len(input_shapes) != 1 or len(output_shapes) != 1:
            raise ValueError("Upsample requires one input and one output")
        in_h, in_w = input_shapes[0][2:]
        out_h, out_w = output_shapes[0][2:]
        if out_h % in_h or out_w % in_w:
            raise ValueError("only integral nearest-neighbor Upsample is registered")
        require(input_shapes[0][:2] == output_shapes[0][:2]
                and out_h >= in_h and out_w >= in_w,
                'upsample-shape-mismatch', f'M{module_id}: invalid Upsample shape')
        scale = attrs.get('scale_factor')
        if scale is not None:
            values = list(scale) if isinstance(scale, (list, tuple)) else [scale, scale]
            require(values == [out_h / in_h, out_w / in_w],
                    'upsample-scale-mismatch', f'M{module_id}: scale_factor disagrees with shape')
        operation_id = self.add(
            op_type="UpsampleNearest",
            path=f"model.{module_id}",
            module_id=module_id,
            input_shapes=input_shapes,
            output_shapes=output_shapes,
            sources=inputs,
            attributes={"scale": [out_h // in_h, out_w // in_w], "mode": "nearest"},
        )
        return [(operation_id, 0)]

    def expand_top_concat(self, module_id: int, inputs: list[Ref]) -> list[Ref]:
        layer = self.raw_layer(f"model.{module_id}")
        attrs = layer.get('attributes') or {}
        require(all(attrs[key] in (1, -3) for key in ('axis', 'dim', 'd') if key in attrs),
                'unsupported-concat-axis', f'M{module_id}: only NCHW channel concat is registered')
        shapes = _shape_list(layer.get("input_shape"))
        if len(shapes) != len(inputs):
            raise ValueError(f"M{module_id} Concat source/shape count mismatch")
        return [self.concat(f"model.{module_id}", module_id, inputs, shapes)]

    def expand_detect(self, module_id: int, inputs: list[Ref]) -> list[Ref]:
        if len(inputs) != 3:
            raise ValueError("YOLOv8n Detect requires three scale inputs")
        outputs: list[Ref] = []
        for scale, scale_input in enumerate(inputs):
            branch_outputs: list[Ref] = []
            branch_shapes: list[list[int]] = []
            for branch in ("cv2", "cv3"):
                current = scale_input
                for stage in (0, 1):
                    current = self.conv(
                        f"model.{module_id}.{branch}.{scale}.{stage}", module_id, [current]
                    )
                current = self.raw_conv(
                    f"model.{module_id}.{branch}.{scale}.2", module_id, [current]
                )
                branch_outputs.append(current)
                branch_shapes.append(
                    list(self.operations[int(current[0][1:])]["output_shapes"][0])
                )
            outputs.append(
                self.concat(
                    f"model.{module_id}.raw_head.{scale}",
                    module_id,
                    branch_outputs,
                    branch_shapes,
                    terminal=True,
                )
            )
        return outputs

    def expand_module(self, module: dict[str, Any], inputs: list[Ref]) -> list[Ref]:
        """Expand one registered module, also usable by independent screening."""
        module_id = int(module['index'])
        kind = str(module.get('module_type'))
        expanders = {
            'Conv': self.expand_conv_module, 'C2f': self.expand_c2f,
            'SPPF': self.expand_sppf, 'Upsample': self.expand_upsample,
            'Concat': self.expand_top_concat, 'Detect': self.expand_detect,
        }
        require(kind in expanders, 'unsupported-module-type',
                f'M{module_id}: unregistered module type {kind}')
        require(module.get('path') == f'model.{module_id}', 'module-path-mismatch',
                f'M{module_id}: profiler path disagrees with module id')
        outputs = expanders[kind](module_id, inputs)
        if kind != 'Detect':
            actual = [self.operations[int(op[1:])]['output_shapes'][port] for op, port in outputs]
            require(actual == _shape_list(module.get('output_shape')), 'module-output-mismatch',
                    f'M{module_id}: expanded outputs disagree with module profile')
        prefix = f'model.{module_id}'
        paths = {path for path in self.raw if path.startswith(prefix + '.')}
        leaves = {path for path in paths if not any(p.startswith(path + '.') for p in paths)}
        excluded = {path for path in leaves if kind == 'Detect'
                    and (path == prefix + '.dfl' or path.startswith(prefix + '.dfl.'))}
        missing = sorted(leaves - self.consumed_paths - excluded)
        require(not missing, 'unmodeled-internal-operation',
                f'M{module_id}: unmodeled leaf records {missing}')
        return outputs

    def build(self) -> dict[str, Any]:
        top = top_level_modules(self.dump)
        sources, _ = infer_sources(top)
        for module in top:
            module_id = int(module["index"])
            input_refs = [
                ref
                for source_id in sources[module_id]
                for ref in self.module_outputs[source_id]
            ]
            outputs = self.expand_module(module, input_refs)
            self.module_outputs[module_id] = outputs

        terminal_module = int(top[-1]["index"])
        if len(self.model_inputs) != 1:
            raise ValueError(
                "registered YOLOv8n expansion must expose exactly one model input; "
                f"found {self.model_inputs}"
            )
        profile = {
            "schema_version": SCHEMA_VERSION,
            "analysis_granularity": ANALYSIS_GRANULARITY,
            "model_family": "yolov8n",
            "source_profile": self.source_path,
            "activation_precision_bits": int(self.dump.get("activation_precision_bits", 8)),
            "operations": self.operations,
            "dependencies": self.dependencies,
            "model_inputs": self.model_inputs,
            "model_outputs": [
                {"operation": operation, "output": output}
                for operation, output in self.module_outputs[terminal_module]
            ],
            "top_module_outputs": {
                f"M{module_id}": [
                    {"operation": operation, "output": output}
                    for operation, output in outputs
                ]
                for module_id, outputs in self.module_outputs.items()
            },
            "registered_execution_units": [
                {
                    "registration_id": f"RTU_M{terminal_module}_RAW_HEADS",
                    "unit_type": "registered-multi-output-terminal",
                    "top_module_ids": [terminal_module],
                    "operation_ids": [
                        str(operation["id"])
                        for operation in self.operations
                        if int(operation["top_module_id"]) == terminal_module
                    ],
                    "output_tensors": [
                        {"operation": operation, "output": output}
                        for operation, output in self.module_outputs[terminal_module]
                    ],
                    "semantics": (
                        "Atomic raw-head execution boundary with three spatial "
                        "model outputs; DFL, formatting, and NMS remain excluded."
                    ),
                }
            ],
            "execution_boundary": {
                "included": "YOLOv8n raw detection-head convolutions",
                "excluded": ["DFL", "bounding-box formatting", "NMS"],
            },
            "operator_contract": {
                "ConvAct": "Conv2d and SiLU form one hardware scheduling primitive",
                "ChannelSplit": "channel view with explicit output ports and no copy",
                "Concat": "channel-aware multi-input operation with concurrent lifetimes",
            },
        }
        validate_flat_op_profile(profile)
        return profile


def build_yolov8n_flat_op_profile(
    dump: dict[str, Any], *, source_path: str = "<memory>"
) -> dict[str, Any]:
    """Build and validate the operation-level YOLOv8n graph."""

    return _Builder(dump, source_path=source_path).build()


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path, help="hierarchical YOLO profiler JSON")
    parser.add_argument("output", type=Path, help="output FlatOp profile JSON")
    args = parser.parse_args()
    with args.profile.open("r", encoding="utf-8") as stream:
        dump = json.load(stream)
    profile = build_yolov8n_flat_op_profile(dump, source_path=str(args.profile.resolve()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        json.dump(profile, stream, indent=2)
        stream.write("\n")
    print(f"FlatOp profile: {args.output}")
    print(f"operations={len(profile['operations'])} dependencies={len(profile['dependencies'])}")
    print(f"fingerprint={flat_op_profile_fingerprint(profile)}")


if __name__ == "__main__":
    main()
