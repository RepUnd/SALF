"""Method-neutral backward spatial mappings for common CNN operators."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable

from .spatial_regions import Region, disjoint_union


Pair = tuple[int, int]
BackwardMapping = Callable[[Region], tuple[Region, ...]]


class UnsupportedMappingError(LookupError):
    """Raised when no explicit backward mapping is registered for an operator."""


class MappingRegistry:
    """Fail-closed registry of operator-specific backward mappings.

    Search methods may share one registry, but they remain responsible for
    deciding whether an operator is legal in their own candidate space.
    """

    def __init__(self) -> None:
        self._mappings: dict[str, BackwardMapping] = {}

    @staticmethod
    def _key(operator_type: str) -> str:
        key = operator_type.strip().lower()
        if not key:
            raise ValueError("operator_type must be nonempty")
        return key

    def register(
        self,
        operator_type: str,
        mapping: BackwardMapping,
        *,
        replace: bool = False,
    ) -> None:
        key = self._key(operator_type)
        if key in self._mappings and not replace:
            raise ValueError(f"mapping already registered: {operator_type}")
        self._mappings[key] = mapping

    def supports(self, operator_type: str) -> bool:
        return self._key(operator_type) in self._mappings

    def resolve(self, operator_type: str) -> BackwardMapping:
        key = self._key(operator_type)
        try:
            return self._mappings[key]
        except KeyError as error:
            raise UnsupportedMappingError(
                f"no backward mapping registered for {operator_type}"
            ) from error

    def map(self, operator_type: str, output: Region) -> tuple[Region, ...]:
        return self.resolve(operator_type)(output)

    @property
    def operator_types(self) -> tuple[str, ...]:
        return tuple(sorted(self._mappings))


def _pair(value: int | Iterable[int], name: str) -> Pair:
    if isinstance(value, int):
        pair = (value, value)
    else:
        items = tuple(int(item) for item in value)
        if len(items) != 2:
            raise ValueError(f"{name} must contain exactly two values")
        pair = items
    return pair


def _positive_pair(value: int | Iterable[int], name: str) -> Pair:
    pair = _pair(value, name)
    if min(pair) <= 0:
        raise ValueError(f"{name} values must be positive")
    return pair


def _nonnegative_pair(value: int | Iterable[int], name: str) -> Pair:
    pair = _pair(value, name)
    if min(pair) < 0:
        raise ValueError(f"{name} values must be nonnegative")
    return pair


@dataclass(frozen=True)
class SpatialExtent:
    width: int
    height: int

    def __post_init__(self) -> None:
        if self.width < 0 or self.height < 0:
            raise ValueError("spatial dimensions must be nonnegative")


def conv2d_input_region(
    output: Region,
    *,
    input_extent: SpatialExtent,
    kernel_size: int | Iterable[int],
    stride: int | Iterable[int] = 1,
    padding: int | Iterable[int] = 0,
    dilation: int | Iterable[int] = 1,
) -> Region:
    """Map a Conv2d output region to its required input region.

    The returned region is clipped to ``input_extent``.  Parameter pairs use
    the conventional ``(height, width)`` order.
    """

    kh, kw = _positive_pair(kernel_size, "kernel_size")
    sh, sw = _positive_pair(stride, "stride")
    ph, pw = _nonnegative_pair(padding, "padding")
    dh, dw = _positive_pair(dilation, "dilation")
    if output.empty:
        return Region(output.x0, output.x0, output.y0, output.y0).clip(
            input_extent.width, input_extent.height
        )
    mapped = Region(
        x0=output.x0 * sw - pw,
        x1=(output.x1 - 1) * sw - pw + dw * (kw - 1) + 1,
        y0=output.y0 * sh - ph,
        y1=(output.y1 - 1) * sh - ph + dh * (kh - 1) + 1,
    )
    return mapped.clip(input_extent.width, input_extent.height)


def pooling_input_region(
    output: Region,
    *,
    input_extent: SpatialExtent,
    kernel_size: int | Iterable[int],
    stride: int | Iterable[int] | None = None,
    padding: int | Iterable[int] = 0,
    dilation: int | Iterable[int] = 1,
) -> Region:
    """Map a local pooling output region to the required input region."""

    actual_stride = kernel_size if stride is None else stride
    return conv2d_input_region(
        output,
        input_extent=input_extent,
        kernel_size=kernel_size,
        stride=actual_stride,
        padding=padding,
        dilation=dilation,
    )


def identity_input_region(
    output: Region, *, input_extent: SpatialExtent
) -> Region:
    """Map a spatially aligned identity, activation, Add, or Concat edge."""

    return output.clip(input_extent.width, input_extent.height)


def resize_input_region(
    output: Region,
    *,
    input_extent: SpatialExtent,
    scale: int | Iterable[int],
) -> Region:
    """Map an integer nearest-neighbor/PixelShuffle spatial expansion.

    ``scale`` uses ``(height, width)`` order.  Channel remapping is outside
    this spatial-only function and must be accounted for by the caller.
    """

    scale_h, scale_w = _positive_pair(scale, "scale")
    mapped = Region(
        x0=output.x0 // scale_w,
        x1=math.ceil(output.x1 / scale_w),
        y0=output.y0 // scale_h,
        y1=math.ceil(output.y1 / scale_h),
    )
    return mapped.clip(input_extent.width, input_extent.height)


def aligned_multi_input_regions(
    output: Region, *, input_extents: Iterable[SpatialExtent]
) -> tuple[Region, ...]:
    """Map an Add or spatially aligned Concat output to all input branches."""

    return tuple(
        identity_input_region(output, input_extent=extent)
        for extent in input_extents
    )


def propagate_backward_chain(
    output_regions: Iterable[Region],
    mappings: Iterable,
) -> list[Region]:
    """Apply unary backward mappings in reverse execution order."""

    regions = disjoint_union(output_regions)
    for mapping in reversed(tuple(mappings)):
        regions = disjoint_union(mapping(region) for region in regions)
    return regions
