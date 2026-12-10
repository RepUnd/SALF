"""Attribute checks for the registered YOLO expansion, independent of tiles/SRAM."""

from __future__ import annotations


class ModuleContractError(ValueError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


def require(condition: bool, code: str, message: str) -> None:
    if not condition:
        raise ModuleContractError(code, message)


def pair(value, name: str, *, minimum: int = 1) -> tuple[int, int]:
    values = value if isinstance(value, (list, tuple)) else [value, value]
    require(len(values) == 2 and all(
        isinstance(x, (int, float)) and not isinstance(x, bool)
        and int(x) == x and x >= minimum for x in values
    ), 'invalid-operator-attribute', f'{name} requires two integers >= {minimum}')
    return tuple(int(x) for x in values)


def validate_spatial_leaf(layer: dict, expected_type: str) -> None:
    path = str(layer.get('path', '<unknown>'))
    require(layer.get('module_type') == expected_type, 'operator-type-mismatch',
            f'{path}: expected {expected_type}')
    attrs = layer.get('attributes') or {}
    for key in ('kernel_size', 'stride', 'padding', 'dilation'):
        require(key in attrs, 'missing-operator-attribute', f'{path}: missing {key}')
    kernel = pair(attrs['kernel_size'], 'kernel_size')
    stride = pair(attrs['stride'], 'stride')
    padding = pair(attrs['padding'], 'padding', minimum=0)
    dilation = pair(attrs['dilation'], 'dilation')
    source, target = layer.get('input_shape'), layer.get('output_shape')
    require(all(isinstance(s, list) and len(s) == 4
                and all(isinstance(v, int) and v > 0 for v in s)
                for s in (source, target)), 'invalid-tensor-shape',
            f'{path}: expected positive NCHW shapes')
    require(source[0] == target[0], 'operator-shape-mismatch', f'{path}: batch mismatch')
    if expected_type == 'Conv2d':
        require(attrs.get('padding_mode', 'zeros') == 'zeros',
                'unsupported-padding-mode', f'{path}: only zero padding is registered')
        # This contract is deliberately limited to the current YOLOv8n expansion.
        require(attrs.get('groups') == 1, 'unsupported-convolution-groups',
                f'{path}: the registered YOLOv8n model requires groups=1')
        require(attrs.get('in_channels') == source[1]
                and attrs.get('out_channels') == target[1],
                'operator-shape-mismatch', f'{path}: channel attributes disagree with shapes')
    else:
        require(not attrs.get('ceil_mode', False) and not attrs.get('return_indices', False),
                'unsupported-pooling-attributes', f'{path}: ceil_mode/return_indices unsupported')
        require(source[1] == target[1], 'operator-shape-mismatch', f'{path}: pool channel mismatch')
    expected = [(source[i + 2] + 2 * padding[i] - dilation[i] * (kernel[i] - 1) - 1)
                // stride[i] + 1 for i in range(2)]
    require(target[2:] == expected, 'operator-shape-mismatch',
            f'{path}: output spatial shape disagrees with attributes')
