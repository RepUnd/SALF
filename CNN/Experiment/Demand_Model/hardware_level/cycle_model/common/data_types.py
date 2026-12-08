from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Region:
    """Half-open spatial region [y0, y1) x [x0, x1)."""

    y0: int
    x0: int
    y1: int
    x1: int

    def __post_init__(self) -> None:
        if self.y1 < self.y0 or self.x1 < self.x0:
            raise ValueError(f"Invalid region: {self}")

    @property
    def h(self) -> int:
        return self.y1 - self.y0

    @property
    def w(self) -> int:
        return self.x1 - self.x0

    @property
    def area(self) -> int:
        return self.h * self.w

    @property
    def empty(self) -> bool:
        return self.area == 0

    @property
    def coord_text(self) -> str:
        return f"[{self.y0}:{self.y1},{self.x0}:{self.x1}]"

    @property
    def size_text(self) -> str:
        return f"{self.h}x{self.w}"

    def clip(self, *, h: int, w: int) -> "Region":
        return Region(
            y0=min(max(self.y0, 0), h),
            x0=min(max(self.x0, 0), w),
            y1=min(max(self.y1, 0), h),
            x1=min(max(self.x1, 0), w),
        )

    def intersection(self, other: "Region") -> "Region | None":
        y0 = max(self.y0, other.y0)
        x0 = max(self.x0, other.x0)
        y1 = min(self.y1, other.y1)
        x1 = min(self.x1, other.x1)
        if y1 <= y0 or x1 <= x0:
            return None
        return Region(y0=y0, x0=x0, y1=y1, x1=x1)

    def subtract(self, other: "Region") -> list["Region"]:
        """Return non-overlapping rectangles covering self minus other."""

        cut = self.intersection(other)
        if cut is None:
            return [self]

        pieces = [
            Region(self.y0, self.x0, cut.y0, self.x1),
            Region(cut.y1, self.x0, self.y1, self.x1),
            Region(cut.y0, self.x0, cut.y1, cut.x0),
            Region(cut.y0, cut.x1, cut.y1, self.x1),
        ]
        return [piece for piece in pieces if not piece.empty]

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True)
class Padding:
    top: int = 0
    bottom: int = 0
    left: int = 0
    right: int = 0

    @property
    def any(self) -> bool:
        return any((self.top, self.bottom, self.left, self.right))

    @property
    def text(self) -> str:
        if not self.any:
            return "-"
        return f"t{self.top},b{self.bottom},l{self.left},r{self.right}"

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def padding_between(raw: Region, valid: Region) -> Padding:
    return Padding(
        top=max(valid.y0 - raw.y0, 0),
        bottom=max(raw.y1 - valid.y1, 0),
        left=max(valid.x0 - raw.x0, 0),
        right=max(raw.x1 - valid.x1, 0),
    )


@dataclass(frozen=True)
class LayerTransform:
    module_id: int
    module_type: str
    input_c: int
    input_h: int
    input_w: int
    output_c: int
    output_h: int
    output_w: int
    kernel_h: int
    kernel_w: int
    stride_h: int
    stride_w: int
    padding_h: int
    padding_w: int

    def backward_input(self, output_region: Region) -> Region:
        return Region(
            y0=output_region.y0 * self.stride_h - self.padding_h,
            x0=output_region.x0 * self.stride_w - self.padding_w,
            y1=(output_region.y1 - 1) * self.stride_h - self.padding_h + self.kernel_h,
            x1=(output_region.x1 - 1) * self.stride_w - self.padding_w + self.kernel_w,
        )


@dataclass(frozen=True)
class LayerRegionSchedule:
    module_id: int
    module_type: str
    output_required: Region
    input_raw: Region
    input_valid: Region
    input_padding: Padding
    input_channels: int
    output_channels: int
    bytes_per_element: int

    @property
    def input_valid_bytes(self) -> int:
        return self.input_valid.area * self.input_channels * self.bytes_per_element

    @property
    def output_required_bytes(self) -> int:
        return self.output_required.area * self.output_channels * self.bytes_per_element

    def to_dict(self) -> dict[str, Any]:
        return {
            "module_id": self.module_id,
            "module_type": self.module_type,
            "output_required": self.output_required.to_dict(),
            "input_raw": self.input_raw.to_dict(),
            "input_valid": self.input_valid.to_dict(),
            "input_padding": self.input_padding.to_dict(),
            "input_channels": self.input_channels,
            "output_channels": self.output_channels,
            "input_valid_bytes": self.input_valid_bytes,
            "output_required_bytes": self.output_required_bytes,
        }


@dataclass
class TileSchedule:
    tile_id: int
    grid_y: int
    grid_x: int
    category: str
    output_region: Region
    input_region: Region
    input_channels: int
    output_channels: int
    bytes_per_element: int
    layer_regions: list[LayerRegionSchedule]
    reuse_source_ids: list[int] = field(default_factory=list)
    reuse_regions: list[Region] = field(default_factory=list)
    new_input_regions: list[Region] = field(default_factory=list)

    @property
    def input_bytes(self) -> int:
        return self.input_region.area * self.input_channels * self.bytes_per_element

    @property
    def output_bytes(self) -> int:
        return self.output_region.area * self.output_channels * self.bytes_per_element

    @property
    def new_input_bytes(self) -> int:
        return sum(region.area for region in self.new_input_regions) * self.input_channels * self.bytes_per_element

    @property
    def reuse_bytes(self) -> int:
        return self.input_bytes - self.new_input_bytes

    def to_dict(self) -> dict[str, Any]:
        return {
            "tile_id": self.tile_id,
            "grid_y": self.grid_y,
            "grid_x": self.grid_x,
            "category": self.category,
            "output_region": self.output_region.to_dict(),
            "input_region": self.input_region.to_dict(),
            "input_channels": self.input_channels,
            "output_channels": self.output_channels,
            "input_bytes": self.input_bytes,
            "output_bytes": self.output_bytes,
            "reuse_source_ids": self.reuse_source_ids,
            "reuse_regions": [region.to_dict() for region in self.reuse_regions],
            "reuse_bytes": self.reuse_bytes,
            "new_input_regions": [region.to_dict() for region in self.new_input_regions],
            "new_input_bytes": self.new_input_bytes,
            "layer_regions": [layer.to_dict() for layer in self.layer_regions],
        }
