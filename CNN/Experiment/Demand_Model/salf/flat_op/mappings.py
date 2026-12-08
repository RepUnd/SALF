"""Fail-closed spatial mappings for the FlatOp SALF graph."""

from __future__ import annotations

from typing import Any

from common.operator_mappings import (
    SpatialExtent,
    conv2d_input_region,
    identity_input_region,
    pooling_input_region,
    resize_input_region,
)
from common.spatial_regions import Region


SUPPORTED_FLAT_OP_TYPES = frozenset(
    {
        "Conv2d",
        "ConvAct",
        "Add",
        "ChannelSplit",
        "Concat",
        "MaxPool2d",
        "UpsampleNearest",
    }
)


def _extent(shape: list[int]) -> SpatialExtent:
    if len(shape) != 4:
        raise ValueError(f"FlatOp spatial mapping requires NCHW shape: {shape}")
    return SpatialExtent(width=int(shape[3]), height=int(shape[2]))


def backward_input_regions(
    operation: dict[str, Any], output_region: Region, *, output_port: int = 0
) -> tuple[Region, ...]:
    """Map one FlatOp output tile to every required spatial input region.

    ChannelSplit and Concat channel routing is carried by the profile's output
    ports, channel sections, and channel offsets.  SALF's tile variable is
    spatial, so this function returns only the corresponding XY rectangles.
    """

    op_type = str(operation.get("op_type", ""))
    if op_type not in SUPPORTED_FLAT_OP_TYPES:
        raise ValueError(f"unsupported FlatOp mapping: {op_type or '<missing>'}")
    output_shapes = operation.get("output_shapes", [])
    if not 0 <= int(output_port) < len(output_shapes):
        raise ValueError(f"invalid {op_type} output port: {output_port}")
    input_shapes = operation.get("input_shapes", [])
    attributes = operation.get("attributes") or {}

    if op_type in {"Conv2d", "ConvAct"}:
        if len(input_shapes) != 1:
            raise ValueError(f"{op_type} requires one input")
        return (
            conv2d_input_region(
                output_region,
                input_extent=_extent(input_shapes[0]),
                kernel_size=attributes.get("kernel_size", 1),
                stride=attributes.get("stride", 1),
                padding=attributes.get("padding", 0),
                dilation=attributes.get("dilation", 1),
            ),
        )
    if op_type == "MaxPool2d":
        if len(input_shapes) != 1:
            raise ValueError("MaxPool2d requires one input")
        return (
            pooling_input_region(
                output_region,
                input_extent=_extent(input_shapes[0]),
                kernel_size=attributes["kernel_size"],
                stride=attributes.get("stride"),
                padding=attributes.get("padding", 0),
                dilation=attributes.get("dilation", 1),
            ),
        )
    if op_type == "UpsampleNearest":
        if len(input_shapes) != 1 or attributes.get("mode") != "nearest":
            raise ValueError("only registered nearest-neighbor Upsample is supported")
        return (
            resize_input_region(
                output_region,
                input_extent=_extent(input_shapes[0]),
                scale=attributes["scale"],
            ),
        )

    # Add, Concat, and ChannelSplit preserve spatial coordinates.  Their
    # channel routing and concurrent-lifetime requirements are explicit in
    # the FlatOp profile and are consumed by the later buffer model.
    return tuple(
        identity_input_region(output_region, input_extent=_extent(shape))
        for shape in input_shapes
    )
