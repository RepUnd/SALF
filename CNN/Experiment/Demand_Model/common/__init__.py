"""Method-neutral analytical primitives shared by fusion methods."""

from .cost_primitives import (
    LiveAllocation,
    conv_macs,
    fps_from_macs,
    live_bytes_at,
    meets_constraints,
    newly_required_regions,
    peak_live_bytes,
    region_bytes,
    region_elements,
)
from .operator_mappings import (
    MappingRegistry,
    SpatialExtent,
    UnsupportedMappingError,
    aligned_multi_input_regions,
    conv2d_input_region,
    identity_input_region,
    pooling_input_region,
    propagate_backward_chain,
    resize_input_region,
)
from .spatial_regions import (
    Region,
    disjoint_union,
    intersections,
    region_area,
    subtract_regions,
)
from .tile_traversal import Tile, generate_tiles, tile_grid_shape

__all__ = [
    "LiveAllocation",
    "MappingRegistry",
    "Region",
    "SpatialExtent",
    "Tile",
    "UnsupportedMappingError",
    "aligned_multi_input_regions",
    "conv2d_input_region",
    "conv_macs",
    "disjoint_union",
    "fps_from_macs",
    "generate_tiles",
    "identity_input_region",
    "intersections",
    "live_bytes_at",
    "meets_constraints",
    "newly_required_regions",
    "peak_live_bytes",
    "pooling_input_region",
    "propagate_backward_chain",
    "region_area",
    "region_bytes",
    "region_elements",
    "resize_input_region",
    "subtract_regions",
    "tile_grid_shape",
]
