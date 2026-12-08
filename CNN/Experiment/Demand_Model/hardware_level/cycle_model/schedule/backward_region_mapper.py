from __future__ import annotations

from hardware_level.cycle_model.common.data_types import (
    LayerRegionSchedule,
    LayerTransform,
    Region,
    padding_between,
)


def backward_map_tile(
    output_region: Region,
    transforms: list[LayerTransform],
    *,
    bytes_per_element: int,
) -> list[LayerRegionSchedule]:
    """Map one segment output tile backward through a linear module chain."""

    current_output = output_region
    reversed_rows: list[LayerRegionSchedule] = []
    for transform in reversed(transforms):
        output_required = current_output.clip(h=transform.output_h, w=transform.output_w)
        input_raw = transform.backward_input(output_required)
        input_valid = input_raw.clip(h=transform.input_h, w=transform.input_w)
        reversed_rows.append(
            LayerRegionSchedule(
                module_id=transform.module_id,
                module_type=transform.module_type,
                output_required=output_required,
                input_raw=input_raw,
                input_valid=input_valid,
                input_padding=padding_between(input_raw, input_valid),
                input_channels=transform.input_c,
                output_channels=transform.output_c,
                bytes_per_element=bytes_per_element,
            )
        )
        current_output = input_valid
    return list(reversed(reversed_rows))
