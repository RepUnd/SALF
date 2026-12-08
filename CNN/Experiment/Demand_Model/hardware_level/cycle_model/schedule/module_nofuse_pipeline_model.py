from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from hardware_level.cycle_model.common.data_types import LayerRegionSchedule, LayerTransform, Region, TileSchedule, padding_between
from hardware_level.cycle_model.schedule.operation_schedule import Operation
from hardware_level.cycle_model.schedule.s0_pipeline_model import (
    C2fSpec,
    ConvPhase,
    GenericPhase,
    TileLatencyBreakdown,
    _c2f_event_operations,
    conv_phase,
    extract_c2f_spec,
)
from hardware_level.cycle_model.schedule.s3_pipeline_model import (
    SppfSpec,
    build_s3_tile_latency_pipelined,
    extract_sppf_spec,
)
from hardware_level.cycle_model.schedule.s8_pipeline_model import (
    S8Spec,
    S8TileSchedule,
    build_s8_tile_latency_pipelined,
    build_s8_tile_schedule,
)
from hardware_level.cycle_model.schedule.tile_schedule import build_linear_segment_tile_schedule, subtract_regions
from hardware_level.cycle_model.simulator.event_simulator import schedule_operations
from hardware_level.cycle_model.units.base import StreamUnitModel
from hardware_level.cycle_model.units.bypass_add_model import BypassAddModel
from hardware_level.cycle_model.units.channel_router_model import ChannelRouterModel
from hardware_level.cycle_model.units.conv_engine_model import ConvEngineModel
from hardware_level.cycle_model.units.sfmb_bbi_model import SfmbBbiModel


def _shape_items(shape: Any) -> list[tuple[int, int, int]]:
    if isinstance(shape, list):
        if len(shape) == 4 and all(isinstance(value, (int, float)) for value in shape):
            return [(int(shape[1]), int(shape[2]), int(shape[3]))]
        if len(shape) == 3 and all(isinstance(value, (int, float)) for value in shape):
            return [(int(shape[1]), 1, int(shape[2]))]
        out: list[tuple[int, int, int]] = []
        for item in shape:
            out.extend(_shape_items(item))
        return out
    if isinstance(shape, dict):
        out: list[tuple[int, int, int]] = []
        for item in shape.values():
            out.extend(_shape_items(item))
        return out
    return []


def first_shape(shape: Any) -> tuple[int, int, int] | None:
    items = _shape_items(shape)
    return items[0] if items else None


def sum_channels(shape: Any) -> int:
    return sum(c for c, _, _ in _shape_items(shape))


def parse_selected_tile(text: str) -> tuple[int, int]:
    left, right = str(text).lower().split("x", 1)
    return int(right), int(left)


def first_conv_row(rows: list[dict[str, Any]], suffix: str) -> dict[str, Any] | None:
    for row in rows:
        if str(row["idx"]).endswith(suffix) and str(row["type"]).lower() == "conv":
            return row
    return None


def effective_halo(rows: list[dict[str, Any]]) -> int:
    halo = 0
    for row in rows:
        row_type = str(row["type"]).lower()
        kernel = int(row["kernel"])
        if row_type in {"conv", "conv2d", "maxpool", "maxpool2d"}:
            halo += max((kernel - 1) // 2, 0)
    return halo


def effective_stride_from_item(item: dict[str, Any]) -> int:
    input_shapes = _shape_items(item.get("input_shape"))
    output_shapes = _shape_items(item.get("output_shape"))
    if not input_shapes or not output_shapes:
        return 1
    _, in_h, in_w = input_shapes[0]
    _, out_h, out_w = output_shapes[0]
    stride_h = max(1, round(in_h / out_h)) if out_h > 0 else 1
    stride_w = max(1, round(in_w / out_w)) if out_w > 0 else 1
    return max(stride_h, stride_w)


def _category(
    *,
    grid_y: int,
    grid_x: int,
    tiles_h: int,
    tiles_w: int,
    output_region: Region,
    tile_h: int,
    tile_w: int,
) -> str:
    labels: list[str] = []
    if grid_x == 0 and grid_y == 0:
        labels.append("first")
    elif grid_y == 0:
        labels.append("track-transition")
    else:
        labels.append("along-track")
    if output_region.h < tile_h or output_region.w < tile_w:
        labels.append("edge")
    if grid_x == tiles_w - 1 and grid_y == tiles_h - 1:
        labels.append("last")
    return "+".join(labels)


def _branch_reuse(
    region: Region,
    source_regions: list[tuple[int, Region]],
) -> tuple[list[int], list[Region], list[Region]]:
    reuse_source_ids: list[int] = []
    reuse_regions: list[Region] = []
    for source_id, source_region in source_regions:
        overlap = region.intersection(source_region)
        if overlap is not None:
            reuse_source_ids.append(source_id)
            reuse_regions.append(overlap)
    new_regions = subtract_regions(region, reuse_regions)
    return reuse_source_ids, reuse_regions, new_regions


@dataclass(frozen=True)
class StandaloneModuleSpec:
    module_id: int
    module_type: str
    tile_h: int
    tile_w: int
    input_c: int
    input_h: int
    input_w: int
    output_c: int
    output_h: int
    output_w: int
    bytes_per_element: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "module_id": self.module_id,
            "module_type": self.module_type,
            "tile_h": self.tile_h,
            "tile_w": self.tile_w,
            "input_c": self.input_c,
            "input_h": self.input_h,
            "input_w": self.input_w,
            "output_c": self.output_c,
            "output_h": self.output_h,
            "output_w": self.output_w,
            "bytes_per_element": self.bytes_per_element,
        }


@dataclass(frozen=True)
class StandaloneUpsampleSpec(StandaloneModuleSpec):
    scale_h: float
    scale_w: float

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data["scale_h"] = self.scale_h
        data["scale_w"] = self.scale_w
        return data


def build_standalone_linear_tile_schedule(
    *,
    item: dict[str, Any],
    rows: list[dict[str, Any]],
    tile_h: int,
    tile_w: int,
    bytes_per_element: int = 1,
) -> tuple[StandaloneModuleSpec, list[TileSchedule]]:
    input_shape = first_shape(item.get("input_shape"))
    output_shape = first_shape(item.get("output_shape"))
    if input_shape is None or output_shape is None:
        raise ValueError(f"Module M{item['index']} missing shape")

    input_c, input_h, input_w = input_shape
    output_c, output_h, output_w = output_shape
    module_type = str(item.get("module_type") or "Unknown")
    if module_type == "Concat":
        input_c = sum_channels(item.get("input_shape"))
        output_c = sum_channels(item.get("output_shape"))
        halo = 0
        stride = 1
    else:
        input_c = sum_channels(item.get("input_shape"))
        output_c = sum_channels(item.get("output_shape"))
        halo = effective_halo(rows)
        stride = effective_stride_from_item(item)

    transform = LayerTransform(
        module_id=int(item["index"]),
        module_type=module_type,
        input_c=input_c,
        input_h=input_h,
        input_w=input_w,
        output_c=output_c,
        output_h=output_h,
        output_w=output_w,
        kernel_h=1 + 2 * halo,
        kernel_w=1 + 2 * halo,
        stride_h=stride,
        stride_w=stride,
        padding_h=halo,
        padding_w=halo,
    )
    schedules = build_linear_segment_tile_schedule(
        [transform],
        tile_h=tile_h,
        tile_w=tile_w,
        bytes_per_element=bytes_per_element,
    )
    return (
        StandaloneModuleSpec(
            module_id=int(item["index"]),
            module_type=module_type,
            tile_h=tile_h,
            tile_w=tile_w,
            input_c=input_c,
            input_h=input_h,
            input_w=input_w,
            output_c=output_c,
            output_h=output_h,
            output_w=output_w,
            bytes_per_element=bytes_per_element,
        ),
        schedules,
    )


def build_standalone_upsample_tile_schedule(
    *,
    item: dict[str, Any],
    tile_h: int,
    tile_w: int,
    bytes_per_element: int = 1,
) -> tuple[StandaloneUpsampleSpec, list[TileSchedule]]:
    input_shape = first_shape(item.get("input_shape"))
    output_shape = first_shape(item.get("output_shape"))
    if input_shape is None or output_shape is None:
        raise ValueError(f"Upsample M{item['index']} missing shape")

    input_c, input_h, input_w = input_shape
    output_c, output_h, output_w = output_shape
    scale_h = output_h / input_h if input_h else 1.0
    scale_w = output_w / input_w if input_w else 1.0
    spec = StandaloneUpsampleSpec(
        module_id=int(item["index"]),
        module_type=str(item.get("module_type") or "Upsample"),
        tile_h=tile_h,
        tile_w=tile_w,
        input_c=input_c,
        input_h=input_h,
        input_w=input_w,
        output_c=output_c,
        output_h=output_h,
        output_w=output_w,
        bytes_per_element=bytes_per_element,
        scale_h=scale_h,
        scale_w=scale_w,
    )

    tiles_h = math.ceil(output_h / tile_h)
    tiles_w = math.ceil(output_w / tile_w)
    schedules: list[TileSchedule] = []
    by_grid: dict[tuple[int, int], TileSchedule] = {}

    for grid_x in range(tiles_w):
        for grid_y in range(tiles_h):
            output_region = Region(
                y0=grid_y * tile_h,
                x0=grid_x * tile_w,
                y1=min((grid_y + 1) * tile_h, output_h),
                x1=min((grid_x + 1) * tile_w, output_w),
            )
            input_region = Region(
                y0=math.floor(output_region.y0 / scale_h),
                x0=math.floor(output_region.x0 / scale_w),
                y1=math.ceil(output_region.y1 / scale_h),
                x1=math.ceil(output_region.x1 / scale_w),
            ).clip(h=input_h, w=input_w)

            sources: list[TileSchedule] = []
            if grid_y > 0:
                sources.append(by_grid[(grid_x, grid_y - 1)])
            if grid_x > 0:
                sources.append(by_grid[(grid_x - 1, grid_y)])

            reuse_source_ids: list[int] = []
            reuse_regions: list[Region] = []
            for source in sources:
                overlap = input_region.intersection(source.input_region)
                if overlap is not None:
                    reuse_source_ids.append(source.tile_id)
                    reuse_regions.append(overlap)
            new_regions = subtract_regions(input_region, reuse_regions)

            layer = LayerRegionSchedule(
                module_id=spec.module_id,
                module_type=spec.module_type,
                output_required=output_region,
                input_raw=input_region,
                input_valid=input_region,
                input_padding=padding_between(input_region, input_region),
                input_channels=spec.input_c,
                output_channels=spec.output_c,
                bytes_per_element=bytes_per_element,
            )
            schedule = TileSchedule(
                tile_id=len(schedules),
                grid_y=grid_y,
                grid_x=grid_x,
                category=_category(
                    grid_y=grid_y,
                    grid_x=grid_x,
                    tiles_h=tiles_h,
                    tiles_w=tiles_w,
                    output_region=output_region,
                    tile_h=tile_h,
                    tile_w=tile_w,
                ),
                output_region=output_region,
                input_region=input_region,
                input_channels=spec.input_c,
                output_channels=spec.output_c,
                bytes_per_element=bytes_per_element,
                layer_regions=[layer],
                reuse_source_ids=reuse_source_ids,
                reuse_regions=reuse_regions,
                new_input_regions=new_regions,
            )
            schedules.append(schedule)
            by_grid[(grid_x, grid_y)] = schedule
    return spec, schedules


def build_standalone_module_schedule(
    *,
    item: dict[str, Any],
    rows: list[dict[str, Any]],
    tile_h: int,
    tile_w: int,
    bytes_per_element: int = 1,
    detect_spec_path: Any | None = None,
    profile: dict[str, Any] | None = None,
) -> tuple[Any, list[Any]]:
    module_type = str(item.get("module_type") or "Unknown")
    if module_type == "Upsample":
        return build_standalone_upsample_tile_schedule(
            item=item,
            tile_h=tile_h,
            tile_w=tile_w,
            bytes_per_element=bytes_per_element,
        )
    if module_type == "Detect":
        if profile is None or detect_spec_path is None:
            raise ValueError("Detect schedule requires profile and detect spec path")
        return build_s8_tile_schedule(profile, detect_spec_path)
    return build_standalone_linear_tile_schedule(
        item=item,
        rows=rows,
        tile_h=tile_h,
        tile_w=tile_w,
        bytes_per_element=bytes_per_element,
    )


def build_standalone_conv_tile_latency(
    *,
    item: dict[str, Any],
    rows: list[dict[str, Any]],
    tile: dict[str, Any],
    conv: ConvEngineModel,
    bbi: SfmbBbiModel,
    k_align: int,
) -> TileLatencyBreakdown:
    layer = tile["layer_regions"][0]
    output_region = Region(**layer["output_required"])
    kernel = int(rows[0]["kernel"]) if rows else 3
    phase = conv_phase(
        name=f"M{int(item['index'])}.conv",
        input_bytes=int(layer["input_valid_bytes"]),
        output_bytes=int(layer["output_required_bytes"]),
        output_area=output_region.area,
        input_channels=int(layer["input_channels"]),
        output_channels=int(layer["output_channels"]),
        kernel_h=kernel,
        kernel_w=kernel,
        conv=conv,
        bbi=bbi,
        k_align=k_align,
    )
    return TileLatencyBreakdown(
        tile_id=int(tile["tile_id"]),
        grid_y=int(tile["grid_y"]),
        grid_x=int(tile["grid_x"]),
        category=str(tile["category"]),
        input_bytes=int(tile["input_bytes"]),
        new_input_bytes=int(tile["new_input_bytes"]),
        reuse_bytes=int(tile["reuse_bytes"]),
        segment_output_bytes=int(layer["output_required_bytes"]),
        internal_cycles=phase.total_cycles,
        phase_cycles={phase.name: phase.total_cycles},
        phases=[phase.to_dict()],
        scheduled_operations=[
            {
                "name": phase.name,
                "resource": "conv",
                "duration_cycles": phase.total_cycles,
                "dependencies": [],
                "start_cycle": 0,
                "end_cycle": phase.total_cycles,
            }
        ],
    )


def build_standalone_c2f_tile_latency(
    *,
    tile: dict[str, Any],
    spec: C2fSpec,
    conv: ConvEngineModel,
    bbi: SfmbBbiModel,
    router: ChannelRouterModel,
    bypass: BypassAddModel,
    k_align: int,
) -> TileLatencyBreakdown:
    operations: list[Operation] = [
        Operation(
            name="__start__",
            resource="misc",
            duration_cycles=0,
            dependencies=(),
            metadata={},
        )
    ]
    c2f_ops, _ = _c2f_event_operations(
        tile=tile,
        spec=spec,
        conv=conv,
        bbi=bbi,
        router=router,
        bypass=bypass,
        k_align=k_align,
        dependency="__start__",
    )
    operations.extend(c2f_ops)
    scheduled = schedule_operations(operations)
    phase_cycles = {
        item.operation.name: item.operation.duration_cycles
        for item in scheduled
        if item.operation.name != "__start__"
    }
    internal_cycles = max(
        (item.end_cycle for item in scheduled if item.operation.name != "__start__"),
        default=0,
    )
    phases = []
    for item in scheduled:
        if item.operation.name == "__start__":
            continue
        phase = dict(item.operation.metadata)
        phase.update(
            {
                "resource": item.operation.resource,
                "duration_cycles": item.operation.duration_cycles,
                "dependencies": list(item.operation.dependencies),
                "start_cycle": item.start_cycle,
                "end_cycle": item.end_cycle,
            }
        )
        phases.append(phase)
    layer = tile["layer_regions"][0]
    return TileLatencyBreakdown(
        tile_id=int(tile["tile_id"]),
        grid_y=int(tile["grid_y"]),
        grid_x=int(tile["grid_x"]),
        category=str(tile["category"]),
        input_bytes=int(tile["input_bytes"]),
        new_input_bytes=int(tile["new_input_bytes"]),
        reuse_bytes=int(tile["reuse_bytes"]),
        segment_output_bytes=int(layer["output_required_bytes"]),
        internal_cycles=internal_cycles,
        phase_cycles=phase_cycles,
        phases=phases,
        scheduled_operations=[
            {
                "name": item.operation.name,
                "resource": item.operation.resource,
                "duration_cycles": item.operation.duration_cycles,
                "dependencies": list(item.operation.dependencies),
                "start_cycle": item.start_cycle,
                "end_cycle": item.end_cycle,
            }
            for item in scheduled
            if item.operation.name != "__start__"
        ],
    )


def build_standalone_concat_tile_latency(
    *,
    item: dict[str, Any],
    tile: dict[str, Any],
    bbi: SfmbBbiModel,
    router: ChannelRouterModel,
) -> TileLatencyBreakdown:
    layer = tile["layer_regions"][0]
    output_region = Region(**layer["output_required"])
    branches = max(len(_shape_items(item.get("input_shape"))), 2)
    output_channels = int(layer["output_channels"])
    input_bytes = int(layer["input_valid_bytes"])
    output_bytes = int(layer["output_required_bytes"])
    elements = output_region.area * output_channels

    concat = GenericPhase(
        name=f"M{int(item['index'])}.concat",
        cycles=max(
            bbi.read_cycles(input_bytes),
            router.materialized_concat_cycles(elements, branches=branches),
        ),
        read_cycles=bbi.read_cycles(input_bytes),
        compute_cycles=router.materialized_concat_cycles(elements, branches=branches),
        elements=elements,
        bytes_moved=input_bytes,
    )
    write = GenericPhase(
        name=f"M{int(item['index'])}.write",
        cycles=bbi.write_cycles(output_bytes),
        write_cycles=bbi.write_cycles(output_bytes),
        bytes_moved=output_bytes,
    )
    return TileLatencyBreakdown(
        tile_id=int(tile["tile_id"]),
        grid_y=int(tile["grid_y"]),
        grid_x=int(tile["grid_x"]),
        category=str(tile["category"]),
        input_bytes=int(tile["input_bytes"]),
        new_input_bytes=int(tile["new_input_bytes"]),
        reuse_bytes=int(tile["reuse_bytes"]),
        segment_output_bytes=output_bytes,
        internal_cycles=concat.cycles + write.cycles,
        phase_cycles={
            concat.name: concat.cycles,
            write.name: write.cycles,
        },
        phases=[concat.to_dict(), write.to_dict()],
        scheduled_operations=[
            {
                "name": concat.name,
                "resource": "router",
                "duration_cycles": concat.cycles,
                "dependencies": [],
                "start_cycle": 0,
                "end_cycle": concat.cycles,
            },
            {
                "name": write.name,
                "resource": "bbi_write",
                "duration_cycles": write.cycles,
                "dependencies": [concat.name],
                "start_cycle": concat.cycles,
                "end_cycle": concat.cycles + write.cycles,
            },
        ],
    )


def build_standalone_upsample_tile_latency(
    *,
    item: dict[str, Any],
    tile: dict[str, Any],
    spec: StandaloneUpsampleSpec,
    upsample: StreamUnitModel,
    bbi: SfmbBbiModel,
) -> TileLatencyBreakdown:
    layer = tile["layer_regions"][0]
    output_region = Region(**layer["output_required"])
    output_bytes = int(layer["output_required_bytes"])
    input_bytes = int(layer["input_valid_bytes"])
    elements = output_region.area * int(layer["output_channels"])
    phase = GenericPhase(
        name=f"M{int(item['index'])}.upsample",
        cycles=max(
            bbi.read_cycles(input_bytes),
            upsample.cycles_for_elements(elements),
        ) + bbi.write_cycles(output_bytes),
        read_cycles=bbi.read_cycles(input_bytes),
        write_cycles=bbi.write_cycles(output_bytes),
        compute_cycles=upsample.cycles_for_elements(elements),
        elements=elements,
        bytes_moved=input_bytes + output_bytes,
    )
    return TileLatencyBreakdown(
        tile_id=int(tile["tile_id"]),
        grid_y=int(tile["grid_y"]),
        grid_x=int(tile["grid_x"]),
        category=str(tile["category"]),
        input_bytes=int(tile["input_bytes"]),
        new_input_bytes=int(tile["new_input_bytes"]),
        reuse_bytes=int(tile["reuse_bytes"]),
        segment_output_bytes=output_bytes,
        internal_cycles=phase.cycles,
        phase_cycles={phase.name: phase.cycles},
        phases=[phase.to_dict()],
        scheduled_operations=[
            {
                "name": phase.name,
                "resource": "upsample",
                "duration_cycles": phase.cycles,
                "dependencies": [],
                "start_cycle": 0,
                "end_cycle": phase.cycles,
            }
        ],
    )


def build_standalone_module_tile_latency(
    *,
    item: dict[str, Any],
    rows: list[dict[str, Any]],
    tile: Any,
    profile: dict[str, Any],
    conv: ConvEngineModel,
    bbi: SfmbBbiModel,
    router: ChannelRouterModel,
    bypass: BypassAddModel,
    upsample: StreamUnitModel,
    pool: StreamUnitModel,
    dfl: StreamUnitModel,
    formatter: StreamUnitModel,
    k_align: int,
) -> TileLatencyBreakdown:
    module_type = str(item.get("module_type") or "Unknown")
    if module_type == "Conv":
        return build_standalone_conv_tile_latency(
            item=item,
            rows=rows,
            tile=tile.to_dict() if hasattr(tile, "to_dict") else tile,
            conv=conv,
            bbi=bbi,
            k_align=k_align,
        )
    if module_type == "C2f":
        return build_standalone_c2f_tile_latency(
            tile=tile.to_dict() if hasattr(tile, "to_dict") else tile,
            spec=extract_c2f_spec(profile, int(item["index"])),
            conv=conv,
            bbi=bbi,
            router=router,
            bypass=bypass,
            k_align=k_align,
        )
    if module_type == "SPPF":
        return build_s3_tile_latency_pipelined(
            tile=tile.to_dict() if hasattr(tile, "to_dict") else tile,
            spec=extract_sppf_spec(profile, int(item["index"])),
            conv=conv,
            bbi=bbi,
            router=router,
            pool=pool,
            k_align=k_align,
        )
    if module_type == "Upsample":
        if not isinstance(tile, TileSchedule):
            raise TypeError("Upsample expects TileSchedule")
        input_shape = first_shape(item.get("input_shape"))
        output_shape = first_shape(item.get("output_shape"))
        if input_shape is None or output_shape is None:
            raise ValueError(f"Upsample M{item['index']} missing shape")
        spec = StandaloneUpsampleSpec(
            module_id=int(item["index"]),
            module_type=module_type,
            tile_h=tile.output_region.h,
            tile_w=tile.output_region.w,
            input_c=input_shape[0],
            input_h=input_shape[1],
            input_w=input_shape[2],
            output_c=output_shape[0],
            output_h=output_shape[1],
            output_w=output_shape[2],
            bytes_per_element=1,
            scale_h=output_shape[1] / input_shape[1] if input_shape[1] else 1.0,
            scale_w=output_shape[2] / input_shape[2] if input_shape[2] else 1.0,
        )
        return build_standalone_upsample_tile_latency(
            item=item,
            tile=tile.to_dict(),
            spec=spec,
            upsample=upsample,
            bbi=bbi,
        )
    if module_type == "Concat":
        return build_standalone_concat_tile_latency(
            item=item,
            tile=tile.to_dict() if hasattr(tile, "to_dict") else tile,
            bbi=bbi,
            router=router,
        )
    if module_type == "Detect":
        if not isinstance(tile, S8TileSchedule):
            raise TypeError("Detect expects S8TileSchedule")
        return build_s8_tile_latency_pipelined(
            tile=tile,
            conv=conv,
            bbi=bbi,
            dfl=dfl,
            formatter=formatter,
            k_align=k_align,
        )
    raise ValueError(f"Unsupported module type: {module_type}")
