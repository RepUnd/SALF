from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from hardware_level.cycle_model.common.data_types import LayerRegionSchedule, Region, padding_between
from hardware_level.cycle_model.common.profile import load_json, load_segment_spec, top_level_modules
from hardware_level.cycle_model.schedule.operation_schedule import Operation
from hardware_level.cycle_model.schedule.s0_pipeline_model import (
    ConvPhase,
    GenericPhase,
    TileLatencyBreakdown,
    conv_phase,
)
from hardware_level.cycle_model.simulator.event_simulator import schedule_operations
from hardware_level.cycle_model.units.base import StreamUnitModel, ceil_div
from hardware_level.cycle_model.units.conv_engine_model import ConvEngineModel
from hardware_level.cycle_model.units.sfmb_bbi_model import SfmbBbiModel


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
    new_regions = [region]
    for reuse_region in reuse_regions:
        next_regions: list[Region] = []
        for current in new_regions:
            next_regions.extend(current.subtract(reuse_region))
        new_regions = next_regions
    return reuse_source_ids, reuse_regions, new_regions


def _sum_regions_bytes(regions: list[Region], *, channels: int, bytes_per_element: int) -> int:
    return sum(region.area for region in regions) * channels * bytes_per_element


@dataclass(frozen=True)
class DetectScaleSpec:
    scale_index: int
    scale_name: str
    source_module_id: int
    input_c: int
    input_h: int
    input_w: int
    reg_hidden_c: int
    reg_out_c: int
    cls_hidden_c: int
    cls_out_c: int

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


@dataclass(frozen=True)
class S8Spec:
    segment_id: str
    topology: str
    output_tile_h: int
    output_tile_w: int
    bytes_per_element: int
    scan_order: str
    fm_buffer_kb: int
    detect_kernel_h: int
    detect_kernel_w: int
    detect_padding_h: int
    detect_padding_w: int
    dfl_out_c: int
    final_out_c: int
    scales: tuple[DetectScaleSpec, ...]
    module_id: int = 22

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "topology": self.topology,
            "output_tile_h": self.output_tile_h,
            "output_tile_w": self.output_tile_w,
            "bytes_per_element": self.bytes_per_element,
            "scan_order": self.scan_order,
            "fm_buffer_kb": self.fm_buffer_kb,
            "detect_kernel_h": self.detect_kernel_h,
            "detect_kernel_w": self.detect_kernel_w,
            "detect_padding_h": self.detect_padding_h,
            "detect_padding_w": self.detect_padding_w,
            "dfl_out_c": self.dfl_out_c,
            "final_out_c": self.final_out_c,
            "scales": [scale.to_dict() for scale in self.scales],
            "module_id": self.module_id,
        }


@dataclass
class S8TileSchedule:
    tile_id: int
    scale_index: int
    scale_name: str
    source_module_id: int
    grid_y: int
    grid_x: int
    category: str
    output_region: Region
    input_region: Region
    bytes_per_element: int
    input_channels: int
    reg_hidden_c: int
    reg_out_c: int
    cls_hidden_c: int
    cls_out_c: int
    dfl_out_c: int
    final_out_c: int
    layer_regions: list[LayerRegionSchedule]
    reuse_source_ids: list[int]
    reuse_regions: list[Region]
    new_input_regions: list[Region]

    @property
    def input_bytes(self) -> int:
        return self.input_region.area * self.input_channels * self.bytes_per_element

    @property
    def reg_output_bytes(self) -> int:
        return self.output_region.area * self.reg_out_c * self.bytes_per_element

    @property
    def cls_output_bytes(self) -> int:
        return self.output_region.area * self.cls_out_c * self.bytes_per_element

    @property
    def dfl_output_bytes(self) -> int:
        return self.output_region.area * self.dfl_out_c * self.bytes_per_element

    @property
    def output_bytes(self) -> int:
        return self.output_region.area * self.final_out_c * self.bytes_per_element

    @property
    def new_input_bytes(self) -> int:
        return _sum_regions_bytes(
            self.new_input_regions,
            channels=self.input_channels,
            bytes_per_element=self.bytes_per_element,
        )

    @property
    def reuse_bytes(self) -> int:
        return self.input_bytes - self.new_input_bytes

    @property
    def scale_tile_id(self) -> str:
        return f"{self.scale_name}[{self.grid_x},{self.grid_y}]"

    def to_dict(self) -> dict[str, Any]:
        return {
            "tile_id": self.tile_id,
            "scale_index": self.scale_index,
            "scale_name": self.scale_name,
            "source_module_id": self.source_module_id,
            "grid_y": self.grid_y,
            "grid_x": self.grid_x,
            "category": self.category,
            "output_region": self.output_region.to_dict(),
            "input_region": self.input_region.to_dict(),
            "input_channels": self.input_channels,
            "input_bytes": self.input_bytes,
            "reg_output_bytes": self.reg_output_bytes,
            "cls_output_bytes": self.cls_output_bytes,
            "dfl_output_bytes": self.dfl_output_bytes,
            "output_bytes": self.output_bytes,
            "reuse_source_ids": self.reuse_source_ids,
            "reuse_regions": [region.to_dict() for region in self.reuse_regions],
            "new_input_regions": [region.to_dict() for region in self.new_input_regions],
            "new_input_bytes": self.new_input_bytes,
            "reuse_bytes": self.reuse_bytes,
            "layer_regions": [layer.to_dict() for layer in self.layer_regions],
        }


def extract_s8_spec(profile_path: Any, spec_path: Any) -> S8Spec:
    profile = load_json(profile_path) if not isinstance(profile_path, dict) else profile_path
    spec = load_segment_spec(spec_path) if not isinstance(spec_path, dict) else spec_path
    modules = top_level_modules(profile)
    layers = profile.get("layers", [])

    detect_transform = spec["modules"][0]
    dfl_layer = next(layer for layer in layers if layer.get("path") == "model.22.dfl")
    scales: list[DetectScaleSpec] = []
    for scale_spec in spec["scales"]:
        scale_index = int(scale_spec["scale_index"])
        source_module_id = int(scale_spec["source_module_id"])
        reg0 = next(layer for layer in layers if layer.get("path") == f"model.22.cv2.{scale_index}.0.conv")
        reg2 = next(layer for layer in layers if layer.get("path") == f"model.22.cv2.{scale_index}.2")
        cls0 = next(layer for layer in layers if layer.get("path") == f"model.22.cv3.{scale_index}.0.conv")
        cls2 = next(layer for layer in layers if layer.get("path") == f"model.22.cv3.{scale_index}.2")
        source = modules[source_module_id]
        scales.append(
            DetectScaleSpec(
                scale_index=scale_index,
                scale_name=str(scale_spec["scale_name"]),
                source_module_id=source_module_id,
                input_c=int(source["output_shape"][1]),
                input_h=int(source["output_shape"][2]),
                input_w=int(source["output_shape"][3]),
                reg_hidden_c=int(reg0["output_shape"][1]),
                reg_out_c=int(reg2["output_shape"][1]),
                cls_hidden_c=int(cls0["output_shape"][1]),
                cls_out_c=int(cls2["output_shape"][1]),
            )
        )

    cls_out_c = scales[0].cls_out_c
    dfl_out_c = int(dfl_layer["output_shape"][1])
    return S8Spec(
        segment_id=str(spec["segment_id"]),
        topology=str(spec["topology"]),
        output_tile_h=int(spec["output_tile"][0]),
        output_tile_w=int(spec["output_tile"][1]),
        bytes_per_element=int(spec["bytes_per_element"]),
        scan_order=str(spec["scan_order"]),
        fm_buffer_kb=int(spec["fm_buffer_kb"]),
        detect_kernel_h=int(detect_transform["effective_kernel"][0]),
        detect_kernel_w=int(detect_transform["effective_kernel"][1]),
        detect_padding_h=int(detect_transform["padding"][0]),
        detect_padding_w=int(detect_transform["padding"][1]),
        dfl_out_c=dfl_out_c,
        final_out_c=dfl_out_c + cls_out_c,
        scales=tuple(scales),
    )


def _detect_input_region(spec: S8Spec, scale: DetectScaleSpec, output_region: Region) -> tuple[Region, Region]:
    raw = Region(
        y0=output_region.y0 - spec.detect_padding_h,
        x0=output_region.x0 - spec.detect_padding_w,
        y1=output_region.y1 + spec.detect_padding_h,
        x1=output_region.x1 + spec.detect_padding_w,
    )
    valid = raw.clip(h=scale.input_h, w=scale.input_w)
    return raw, valid


def build_s8_tile_schedule(profile_path: Any, spec_path: Any) -> tuple[S8Spec, list[S8TileSchedule]]:
    spec = extract_s8_spec(profile_path, spec_path)
    if spec.scan_order != "falcon_vertical_track_y_then_x":
        raise ValueError(f"Unsupported scan order: {spec.scan_order}")

    schedules: list[S8TileSchedule] = []
    tile_id = 0
    for scale in spec.scales:
        tiles_h = ceil_div(scale.input_h, spec.output_tile_h)
        tiles_w = ceil_div(scale.input_w, spec.output_tile_w)
        by_grid: dict[tuple[int, int], S8TileSchedule] = {}
        for grid_x in range(tiles_w):
            for grid_y in range(tiles_h):
                output_region = Region(
                    y0=grid_y * spec.output_tile_h,
                    x0=grid_x * spec.output_tile_w,
                    y1=min((grid_y + 1) * spec.output_tile_h, scale.input_h),
                    x1=min((grid_x + 1) * spec.output_tile_w, scale.input_w),
                )
                input_raw, input_valid = _detect_input_region(spec, scale, output_region)

                source_tiles: list[S8TileSchedule] = []
                if grid_y > 0:
                    source_tiles.append(by_grid[(grid_x, grid_y - 1)])
                if grid_x > 0:
                    source_tiles.append(by_grid[(grid_x - 1, grid_y)])
                source_regions = [(tile.tile_id, tile.input_region) for tile in source_tiles]
                reuse_source_ids, reuse_regions, new_input_regions = _branch_reuse(input_valid, source_regions)

                layer_schedule = LayerRegionSchedule(
                    module_id=spec.module_id,
                    module_type=f"Detect[{scale.scale_name}]",
                    output_required=output_region,
                    input_raw=input_raw,
                    input_valid=input_valid,
                    input_padding=padding_between(input_raw, input_valid),
                    input_channels=scale.input_c,
                    output_channels=spec.final_out_c,
                    bytes_per_element=spec.bytes_per_element,
                )
                category = _category(
                    grid_y=grid_y,
                    grid_x=grid_x,
                    tiles_h=tiles_h,
                    tiles_w=tiles_w,
                    output_region=output_region,
                    tile_h=spec.output_tile_h,
                    tile_w=spec.output_tile_w,
                )
                tile = S8TileSchedule(
                    tile_id=tile_id,
                    scale_index=scale.scale_index,
                    scale_name=scale.scale_name,
                    source_module_id=scale.source_module_id,
                    grid_y=grid_y,
                    grid_x=grid_x,
                    category=category,
                    output_region=output_region,
                    input_region=input_valid,
                    bytes_per_element=spec.bytes_per_element,
                    input_channels=scale.input_c,
                    reg_hidden_c=scale.reg_hidden_c,
                    reg_out_c=scale.reg_out_c,
                    cls_hidden_c=scale.cls_hidden_c,
                    cls_out_c=scale.cls_out_c,
                    dfl_out_c=spec.dfl_out_c,
                    final_out_c=spec.final_out_c,
                    layer_regions=[layer_schedule],
                    reuse_source_ids=reuse_source_ids,
                    reuse_regions=reuse_regions,
                    new_input_regions=new_input_regions,
                )
                schedules.append(tile)
                by_grid[(grid_x, grid_y)] = tile
                tile_id += 1
    return spec, schedules


def _stream_phase(
    *,
    name: str,
    input_bytes: int,
    output_bytes: int,
    elements: int,
    stream: StreamUnitModel,
    bbi: SfmbBbiModel,
    input_streamed: bool = True,
) -> GenericPhase:
    read_cycles = bbi.read_cycles(input_bytes) if input_streamed and input_bytes > 0 else 0
    compute_cycles = stream.cycles_for_elements(elements)
    write_cycles = bbi.write_cycles(output_bytes) if output_bytes > 0 else 0
    total_cycles = max(read_cycles, compute_cycles) + write_cycles
    return GenericPhase(
        name=name,
        cycles=total_cycles,
        read_cycles=read_cycles,
        write_cycles=write_cycles,
        compute_cycles=compute_cycles,
        elements=elements,
        bytes_moved=input_bytes + output_bytes,
    )


def detect_phases(
    *,
    tile: S8TileSchedule,
    conv: ConvEngineModel,
    bbi: SfmbBbiModel,
    dfl: StreamUnitModel,
    formatter: StreamUnitModel,
    k_align: int,
) -> list[ConvPhase | GenericPhase]:
    output_area = tile.output_region.area
    reg_hidden_bytes = output_area * tile.reg_hidden_c
    cls_hidden_bytes = output_area * tile.cls_hidden_c
    phases: list[ConvPhase | GenericPhase] = []

    phases.extend(
        [
            conv_phase(
                name=f"M22.{tile.scale_name}.reg.cv0",
                input_bytes=tile.input_bytes,
                output_bytes=reg_hidden_bytes,
                output_area=output_area,
                input_channels=tile.input_channels,
                output_channels=tile.reg_hidden_c,
                kernel_h=3,
                kernel_w=3,
                conv=conv,
                bbi=bbi,
                k_align=k_align,
            ),
            conv_phase(
                name=f"M22.{tile.scale_name}.reg.cv1",
                input_bytes=reg_hidden_bytes,
                output_bytes=reg_hidden_bytes,
                output_area=output_area,
                input_channels=tile.reg_hidden_c,
                output_channels=tile.reg_hidden_c,
                kernel_h=3,
                kernel_w=3,
                conv=conv,
                bbi=bbi,
                k_align=k_align,
            ),
            conv_phase(
                name=f"M22.{tile.scale_name}.reg.head",
                input_bytes=reg_hidden_bytes,
                output_bytes=tile.reg_output_bytes,
                output_area=output_area,
                input_channels=tile.reg_hidden_c,
                output_channels=tile.reg_out_c,
                kernel_h=1,
                kernel_w=1,
                conv=conv,
                bbi=bbi,
                k_align=k_align,
            ),
            conv_phase(
                name=f"M22.{tile.scale_name}.cls.cv0",
                input_bytes=tile.input_bytes,
                output_bytes=cls_hidden_bytes,
                output_area=output_area,
                input_channels=tile.input_channels,
                output_channels=tile.cls_hidden_c,
                kernel_h=3,
                kernel_w=3,
                conv=conv,
                bbi=bbi,
                k_align=k_align,
            ),
            conv_phase(
                name=f"M22.{tile.scale_name}.cls.cv1",
                input_bytes=cls_hidden_bytes,
                output_bytes=cls_hidden_bytes,
                output_area=output_area,
                input_channels=tile.cls_hidden_c,
                output_channels=tile.cls_hidden_c,
                kernel_h=3,
                kernel_w=3,
                conv=conv,
                bbi=bbi,
                k_align=k_align,
            ),
            conv_phase(
                name=f"M22.{tile.scale_name}.cls.head",
                input_bytes=cls_hidden_bytes,
                output_bytes=tile.cls_output_bytes,
                output_area=output_area,
                input_channels=tile.cls_hidden_c,
                output_channels=tile.cls_out_c,
                kernel_h=1,
                kernel_w=1,
                conv=conv,
                bbi=bbi,
                k_align=k_align,
            ),
        ]
    )

    phases.append(
        _stream_phase(
            name=f"M22.{tile.scale_name}.dfl",
            input_bytes=tile.reg_output_bytes,
            output_bytes=tile.dfl_output_bytes,
            elements=output_area * tile.reg_out_c,
            stream=dfl,
            bbi=bbi,
        )
    )
    phases.append(
        _stream_phase(
            name=f"M22.{tile.scale_name}.format",
            input_bytes=tile.cls_output_bytes + tile.dfl_output_bytes,
            output_bytes=tile.output_bytes,
            elements=output_area * tile.final_out_c,
            stream=formatter,
            bbi=bbi,
        )
    )
    return phases


def build_s8_tile_latency(
    *,
    tile: S8TileSchedule,
    conv: ConvEngineModel,
    bbi: SfmbBbiModel,
    dfl: StreamUnitModel,
    formatter: StreamUnitModel,
    k_align: int,
) -> TileLatencyBreakdown:
    phases = detect_phases(
        tile=tile,
        conv=conv,
        bbi=bbi,
        dfl=dfl,
        formatter=formatter,
        k_align=k_align,
    )
    phase_cycles = {phase.name: phase.total_cycles if isinstance(phase, ConvPhase) else phase.cycles for phase in phases}
    internal_cycles = sum(phase_cycles.values())
    return TileLatencyBreakdown(
        tile_id=tile.tile_id,
        grid_y=tile.grid_y,
        grid_x=tile.grid_x,
        category=f"{tile.scale_name}:{tile.category}",
        input_bytes=tile.input_bytes,
        new_input_bytes=tile.new_input_bytes,
        reuse_bytes=tile.reuse_bytes,
        segment_output_bytes=tile.output_bytes,
        internal_cycles=internal_cycles,
        phase_cycles=phase_cycles,
        phases=[phase.to_dict() for phase in phases],
    )


def build_s8_tile_latency_pipelined(
    *,
    tile: S8TileSchedule,
    conv: ConvEngineModel,
    bbi: SfmbBbiModel,
    dfl: StreamUnitModel,
    formatter: StreamUnitModel,
    k_align: int,
) -> TileLatencyBreakdown:
    phases = detect_phases(
        tile=tile,
        conv=conv,
        bbi=bbi,
        dfl=dfl,
        formatter=formatter,
        k_align=k_align,
    )
    phase_map = {phase.name: phase for phase in phases}
    prefix = f"M22.{tile.scale_name}"
    operations = [
        Operation(
            name=f"{prefix}.reg.cv0",
            resource="conv",
            duration_cycles=phase_map[f"{prefix}.reg.cv0"].total_cycles,
            metadata=phase_map[f"{prefix}.reg.cv0"].to_dict(),
        ),
        Operation(
            name=f"{prefix}.reg.cv1",
            resource="conv",
            duration_cycles=phase_map[f"{prefix}.reg.cv1"].total_cycles,
            dependencies=(f"{prefix}.reg.cv0",),
            metadata=phase_map[f"{prefix}.reg.cv1"].to_dict(),
        ),
        Operation(
            name=f"{prefix}.reg.head",
            resource="conv",
            duration_cycles=phase_map[f"{prefix}.reg.head"].total_cycles,
            dependencies=(f"{prefix}.reg.cv1",),
            metadata=phase_map[f"{prefix}.reg.head"].to_dict(),
        ),
        Operation(
            name=f"{prefix}.dfl",
            resource="detect",
            duration_cycles=phase_map[f"{prefix}.dfl"].cycles,
            dependencies=(f"{prefix}.reg.head",),
            metadata=phase_map[f"{prefix}.dfl"].to_dict(),
        ),
        Operation(
            name=f"{prefix}.cls.cv0",
            resource="conv",
            duration_cycles=phase_map[f"{prefix}.cls.cv0"].total_cycles,
            metadata=phase_map[f"{prefix}.cls.cv0"].to_dict(),
        ),
        Operation(
            name=f"{prefix}.cls.cv1",
            resource="conv",
            duration_cycles=phase_map[f"{prefix}.cls.cv1"].total_cycles,
            dependencies=(f"{prefix}.cls.cv0",),
            metadata=phase_map[f"{prefix}.cls.cv1"].to_dict(),
        ),
        Operation(
            name=f"{prefix}.cls.head",
            resource="conv",
            duration_cycles=phase_map[f"{prefix}.cls.head"].total_cycles,
            dependencies=(f"{prefix}.cls.cv1",),
            metadata=phase_map[f"{prefix}.cls.head"].to_dict(),
        ),
        Operation(
            name=f"{prefix}.format",
            resource="detect",
            duration_cycles=phase_map[f"{prefix}.format"].cycles,
            dependencies=(f"{prefix}.dfl", f"{prefix}.cls.head"),
            metadata=phase_map[f"{prefix}.format"].to_dict(),
        ),
    ]

    scheduled = schedule_operations(operations)
    phase_cycles = {entry.operation.name: entry.end_cycle - entry.start_cycle for entry in scheduled}
    internal_cycles = max((entry.end_cycle for entry in scheduled), default=0)
    return TileLatencyBreakdown(
        tile_id=tile.tile_id,
        grid_y=tile.grid_y,
        grid_x=tile.grid_x,
        category=f"{tile.scale_name}:{tile.category}",
        input_bytes=tile.input_bytes,
        new_input_bytes=tile.new_input_bytes,
        reuse_bytes=tile.reuse_bytes,
        segment_output_bytes=tile.output_bytes,
        internal_cycles=internal_cycles,
        phase_cycles=phase_cycles,
        phases=[phase.to_dict() for phase in phases],
        scheduled_operations=[
            {
                "name": entry.operation.name,
                "resource": entry.operation.resource,
                "start_cycle": entry.start_cycle,
                "end_cycle": entry.end_cycle,
                "duration_cycles": entry.end_cycle - entry.start_cycle,
                "dependencies": list(entry.operation.dependencies),
            }
            for entry in scheduled
        ],
    )
