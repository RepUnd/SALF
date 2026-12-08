from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from hardware_level.cycle_model.schedule.operation_schedule import Operation
from hardware_level.cycle_model.simulator.event_simulator import schedule_operations
from hardware_level.cycle_model.schedule.s0_pipeline_model import (
    ConvPhase,
    GenericPhase,
    TileLatencyBreakdown,
    _area,
    _find_layer,
    conv_phase,
)
from hardware_level.cycle_model.units.base import StreamUnitModel
from hardware_level.cycle_model.units.channel_router_model import ChannelRouterModel
from hardware_level.cycle_model.units.conv_engine_model import ConvEngineModel
from hardware_level.cycle_model.units.sfmb_bbi_model import SfmbBbiModel


@dataclass(frozen=True)
class SppfSpec:
    module_id: int
    cv1_in_c: int
    cv1_out_c: int
    pool_layers: int
    pool_kernel: int
    concat_in_c: int
    cv2_out_c: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "module_id": self.module_id,
            "cv1_in_c": self.cv1_in_c,
            "cv1_out_c": self.cv1_out_c,
            "pool_layers": self.pool_layers,
            "pool_kernel": self.pool_kernel,
            "concat_in_c": self.concat_in_c,
            "cv2_out_c": self.cv2_out_c,
        }


def extract_sppf_spec(profile: dict[str, Any], module_id: int = 9) -> SppfSpec:
    layers = profile.get("layers", [])
    prefix = f"model.{module_id}."
    cv1 = next(layer for layer in layers if layer.get("path") == f"{prefix}cv1.conv")
    cv2 = next(layer for layer in layers if layer.get("path") == f"{prefix}cv2.conv")
    maxpool = next(layer for layer in layers if layer.get("path") == f"{prefix}m")
    return SppfSpec(
        module_id=module_id,
        cv1_in_c=int(cv1["input_shape"][1]),
        cv1_out_c=int(cv1["output_shape"][1]),
        pool_layers=3,
        pool_kernel=int(maxpool.get("kernel_size", [5, 5])[0]) if isinstance(maxpool.get("kernel_size"), list) else 5,
        concat_in_c=int(cv2["input_shape"][1]),
        cv2_out_c=int(cv2["output_shape"][1]),
    )


def pool_phase(
    *,
    name: str,
    input_bytes: int,
    output_bytes: int,
    elements: int,
    pool: StreamUnitModel,
    bbi: SfmbBbiModel,
    input_streamed: bool = True,
) -> GenericPhase:
    read_cycles = bbi.read_cycles(input_bytes) if input_streamed and input_bytes > 0 else 0
    compute_cycles = pool.cycles_for_elements(elements)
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


def sppf_phases(
    *,
    tile: dict[str, Any],
    spec: SppfSpec,
    conv: ConvEngineModel,
    bbi: SfmbBbiModel,
    router: ChannelRouterModel,
    pool: StreamUnitModel,
    k_align: int,
) -> list[ConvPhase | GenericPhase]:
    layer = _find_layer(tile, spec.module_id)
    output_area = _area(layer["output_required"])
    output_bytes = int(layer["output_required_bytes"])
    input_bytes = int(layer["input_valid_bytes"])
    mid_bytes = output_area * spec.cv1_out_c
    phases: list[ConvPhase | GenericPhase] = []

    phases.append(
        conv_phase(
            name=f"M{spec.module_id}.cv1",
            input_bytes=input_bytes,
            output_bytes=mid_bytes,
            output_area=output_area,
            input_channels=spec.cv1_in_c,
            output_channels=spec.cv1_out_c,
            kernel_h=1,
            kernel_w=1,
            conv=conv,
            bbi=bbi,
            k_align=k_align,
        )
    )

    for pool_idx in range(spec.pool_layers):
        phases.append(
            pool_phase(
                name=f"M{spec.module_id}.pool{pool_idx + 1}",
                input_bytes=mid_bytes,
                output_bytes=mid_bytes,
                elements=output_area * spec.cv1_out_c,
                pool=pool,
                bbi=bbi,
            )
        )

    concat_elements = output_area * spec.concat_in_c
    concat_read_cycles = bbi.read_cycles(concat_elements)
    concat_router_cycles = router.materialized_concat_cycles(
        concat_elements,
        branches=spec.pool_layers + 1,
    )
    phases.append(
        GenericPhase(
            name=f"M{spec.module_id}.concat",
            cycles=max(concat_read_cycles, concat_router_cycles),
            read_cycles=concat_read_cycles,
            compute_cycles=concat_router_cycles,
            elements=concat_elements,
            bytes_moved=concat_elements,
        )
    )

    phases.append(
        conv_phase(
            name=f"M{spec.module_id}.cv2",
            input_bytes=0,
            output_bytes=output_bytes,
            output_area=output_area,
            input_channels=spec.concat_in_c,
            output_channels=spec.cv2_out_c,
            kernel_h=1,
            kernel_w=1,
            conv=conv,
            bbi=bbi,
            k_align=k_align,
            input_streamed=False,
        )
    )
    return phases


def build_s3_tile_latency(
    *,
    tile: dict[str, Any],
    spec: SppfSpec,
    conv: ConvEngineModel,
    bbi: SfmbBbiModel,
    router: ChannelRouterModel,
    pool: StreamUnitModel,
    k_align: int,
) -> TileLatencyBreakdown:
    phases = sppf_phases(
        tile=tile,
        spec=spec,
        conv=conv,
        bbi=bbi,
        router=router,
        pool=pool,
        k_align=k_align,
    )
    phase_cycles = {phase.name: phase.total_cycles if isinstance(phase, ConvPhase) else phase.cycles for phase in phases}
    internal_cycles = sum(phase_cycles.values())
    output_layer = _find_layer(tile, spec.module_id)
    return TileLatencyBreakdown(
        tile_id=int(tile["tile_id"]),
        grid_y=int(tile["grid_y"]),
        grid_x=int(tile["grid_x"]),
        category=str(tile["category"]),
        input_bytes=int(tile["input_bytes"]),
        new_input_bytes=int(tile["new_input_bytes"]),
        reuse_bytes=int(tile["reuse_bytes"]),
        segment_output_bytes=int(output_layer["output_required_bytes"]),
        internal_cycles=internal_cycles,
        phase_cycles=phase_cycles,
        phases=[phase.to_dict() for phase in phases],
    )


def build_s3_tile_latency_pipelined(
    *,
    tile: dict[str, Any],
    spec: SppfSpec,
    conv: ConvEngineModel,
    bbi: SfmbBbiModel,
    router: ChannelRouterModel,
    pool: StreamUnitModel,
    k_align: int,
) -> TileLatencyBreakdown:
    phases = sppf_phases(
        tile=tile,
        spec=spec,
        conv=conv,
        bbi=bbi,
        router=router,
        pool=pool,
        k_align=k_align,
    )
    operations: list[Operation] = []
    prev_name: str | None = None
    for phase in phases:
        if isinstance(phase, ConvPhase):
            resource = "conv"
            duration_cycles = phase.total_cycles
        else:
            if ".pool" in phase.name:
                resource = "maxpool"
            elif phase.name.endswith(".concat"):
                resource = "router"
            else:
                resource = "misc"
            duration_cycles = phase.cycles
        operations.append(
            Operation(
                name=phase.name,
                resource=resource,
                duration_cycles=duration_cycles,
                dependencies=(prev_name,) if prev_name else (),
                metadata=phase.to_dict(),
            )
        )
        prev_name = phase.name

    scheduled = schedule_operations(operations)
    phase_cycles = {entry.operation.name: entry.end_cycle - entry.start_cycle for entry in scheduled}
    internal_cycles = max((entry.end_cycle for entry in scheduled), default=0)
    output_layer = _find_layer(tile, spec.module_id)
    return TileLatencyBreakdown(
        tile_id=int(tile["tile_id"]),
        grid_y=int(tile["grid_y"]),
        grid_x=int(tile["grid_x"]),
        category=str(tile["category"]),
        input_bytes=int(tile["input_bytes"]),
        new_input_bytes=int(tile["new_input_bytes"]),
        reuse_bytes=int(tile["reuse_bytes"]),
        segment_output_bytes=int(output_layer["output_required_bytes"]),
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
