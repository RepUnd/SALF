from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from hardware_level.cycle_model.schedule.operation_schedule import Operation
from hardware_level.cycle_model.simulator.event_simulator import schedule_operations
from hardware_level.cycle_model.units.base import ceil_div
from hardware_level.cycle_model.units.bypass_add_model import BypassAddModel
from hardware_level.cycle_model.units.channel_router_model import ChannelRouterModel
from hardware_level.cycle_model.units.conv_engine_model import ConvEngineModel
from hardware_level.cycle_model.units.sfmb_bbi_model import SfmbBbiModel


def _area(region: dict[str, int]) -> int:
    return (int(region["y1"]) - int(region["y0"])) * (int(region["x1"]) - int(region["x0"]))


def _find_layer(tile: dict[str, Any], module_id: int) -> dict[str, Any]:
    for layer in tile["layer_regions"]:
        if int(layer["module_id"]) == module_id:
            return layer
    raise ValueError(f"Tile {tile['tile_id']} missing layer region for M{module_id}")


@dataclass(frozen=True)
class ConvPhase:
    name: str
    input_bytes: int
    output_bytes: int
    output_area: int
    input_channels: int
    output_channels: int
    kernel_h: int
    kernel_w: int
    k_raw: int
    k_eff: int
    channel_blocks: int
    spatial_blocks: int
    waves: int
    compute_cycles: int
    read_cycles: int
    write_cycles: int
    total_cycles: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["useful_macs"] = self.output_area * self.output_channels * self.k_raw
        return data


@dataclass(frozen=True)
class GenericPhase:
    name: str
    cycles: int
    read_cycles: int = 0
    write_cycles: int = 0
    compute_cycles: int = 0
    elements: int = 0
    bytes_moved: int = 0
    useful_macs: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class C2fSpec:
    module_id: int
    cv1_in_c: int
    cv1_out_c: int
    split_views: int
    bottleneck_count: int
    bottleneck_c: int
    shortcut: bool
    concat_in_c: int
    cv2_out_c: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TileLatencyBreakdown:
    tile_id: int
    grid_y: int
    grid_x: int
    category: str
    input_bytes: int
    new_input_bytes: int
    reuse_bytes: int
    segment_output_bytes: int
    internal_cycles: int
    phase_cycles: dict[str, int]
    phases: list[dict[str, Any]]
    scheduled_operations: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        conv_phases = [
            phase
            for phase in self.phases
            if all(key in phase for key in ("output_area", "output_channels", "k_raw"))
        ]
        data["useful_macs"] = sum(
            int(phase["output_area"])
            * int(phase["output_channels"])
            * int(phase["k_raw"])
            for phase in conv_phases
        )
        data["conv_phase_count"] = len(conv_phases)
        return data


def extract_c2f_spec(profile: dict[str, Any], module_id: int) -> C2fSpec:
    layers = profile.get("layers", [])
    prefix = f"model.{module_id}."
    cv1 = next(layer for layer in layers if layer.get("path") == f"{prefix}cv1.conv")
    cv2 = next(layer for layer in layers if layer.get("path") == f"{prefix}cv2.conv")
    bottlenecks = [
        layer
        for layer in layers
        if str(layer.get("path", "")).startswith(f"{prefix}m.")
        and layer.get("module_type") == "Bottleneck"
    ]
    if not bottlenecks:
        raise ValueError(f"No Bottleneck found inside C2f M{module_id}")
    bottleneck_c = int(bottlenecks[0]["input_shape"][1])
    return C2fSpec(
        module_id=module_id,
        cv1_in_c=int(cv1["input_shape"][1]),
        cv1_out_c=int(cv1["output_shape"][1]),
        split_views=2,
        bottleneck_count=len(bottlenecks),
        bottleneck_c=bottleneck_c,
        shortcut=all(bool(layer.get("residual", False)) for layer in bottlenecks),
        concat_in_c=int(cv2["input_shape"][1]),
        cv2_out_c=int(cv2["output_shape"][1]),
    )


def extract_s0_c2f_specs(profile: dict[str, Any]) -> dict[int, C2fSpec]:
    return {module_id: extract_c2f_spec(profile, module_id) for module_id in (2, 4)}


def conv_phase(
    *,
    name: str,
    input_bytes: int,
    output_bytes: int,
    output_area: int,
    input_channels: int,
    output_channels: int,
    kernel_h: int,
    kernel_w: int,
    conv: ConvEngineModel,
    bbi: SfmbBbiModel,
    k_align: int,
    input_streamed: bool = True,
) -> ConvPhase:
    k_raw = kernel_h * kernel_w * input_channels
    k_eff = ceil_div(k_raw, k_align) * k_align if k_align > 0 else k_raw
    channel_blocks = ceil_div(output_channels, conv.sa_rows)
    spatial_blocks = ceil_div(output_area, conv.sa_cols)
    waves = ceil_div(channel_blocks * spatial_blocks, conv.clusters)
    compute_cycles = waves * conv.cycles_per_wave(k_eff)
    read_cycles = bbi.read_cycles(input_bytes) if input_streamed and input_bytes > 0 else 0
    write_cycles = bbi.write_cycles(output_bytes) if output_bytes > 0 else 0
    total_cycles = max(read_cycles, compute_cycles) + write_cycles
    return ConvPhase(
        name=name,
        input_bytes=input_bytes,
        output_bytes=output_bytes,
        output_area=output_area,
        input_channels=input_channels,
        output_channels=output_channels,
        kernel_h=kernel_h,
        kernel_w=kernel_w,
        k_raw=k_raw,
        k_eff=k_eff,
        channel_blocks=channel_blocks,
        spatial_blocks=spatial_blocks,
        waves=waves,
        compute_cycles=compute_cycles,
        read_cycles=read_cycles,
        write_cycles=write_cycles,
        total_cycles=total_cycles,
    )


def c2f_phases(
    *,
    tile: dict[str, Any],
    spec: C2fSpec,
    conv: ConvEngineModel,
    bbi: SfmbBbiModel,
    router: ChannelRouterModel,
    bypass: BypassAddModel,
    k_align: int,
) -> list[ConvPhase | GenericPhase]:
    layer = _find_layer(tile, spec.module_id)
    output_area = _area(layer["output_required"])
    output_bytes = int(layer["output_required_bytes"])
    input_bytes = int(layer["input_valid_bytes"])
    mid_bytes = output_area * spec.bottleneck_c
    phases: list[ConvPhase | GenericPhase] = []

    phases.append(
        conv_phase(
            name=f"M{spec.module_id}.cv1",
            input_bytes=input_bytes,
            output_bytes=output_area * spec.cv1_out_c,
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
    phases.append(
        GenericPhase(
            name=f"M{spec.module_id}.split",
            cycles=router.split_view_cycles(spec.split_views),
            compute_cycles=router.split_view_cycles(spec.split_views),
        )
    )

    for bottleneck_idx in range(spec.bottleneck_count):
        bn1 = conv_phase(
            name=f"M{spec.module_id}.bn{bottleneck_idx}.cv1",
            input_bytes=mid_bytes if bottleneck_idx == 0 else 0,
            output_bytes=0,
            output_area=output_area,
            input_channels=spec.bottleneck_c,
            output_channels=spec.bottleneck_c,
            kernel_h=3,
            kernel_w=3,
            conv=conv,
            bbi=bbi,
            k_align=k_align,
            input_streamed=bottleneck_idx == 0,
        )
        bn2 = conv_phase(
            name=f"M{spec.module_id}.bn{bottleneck_idx}.cv2",
            input_bytes=0,
            output_bytes=0,
            output_area=output_area,
            input_channels=spec.bottleneck_c,
            output_channels=spec.bottleneck_c,
            kernel_h=3,
            kernel_w=3,
            conv=conv,
            bbi=bbi,
            k_align=k_align,
            input_streamed=False,
        )
        bn_total = bn1.total_cycles + bn2.compute_cycles
        phases.append(
            GenericPhase(
                name=f"M{spec.module_id}.bn{bottleneck_idx}.path",
                cycles=bn_total,
                read_cycles=bn1.read_cycles,
                compute_cycles=bn1.compute_cycles + bn2.compute_cycles,
                bytes_moved=mid_bytes if bottleneck_idx == 0 else 0,
                useful_macs=(
                    bn1.output_area * bn1.output_channels * bn1.k_raw
                    + bn2.output_area * bn2.output_channels * bn2.k_raw
                ),
            )
        )
        if spec.shortcut:
            add_cycles = bypass.add_cycles(output_area * spec.bottleneck_c)
            phases.append(
                GenericPhase(
                    name=f"M{spec.module_id}.bn{bottleneck_idx}.add",
                    cycles=add_cycles,
                    compute_cycles=add_cycles,
                    elements=output_area * spec.bottleneck_c,
                )
            )
        branch_write = bbi.write_cycles(mid_bytes)
        phases.append(
            GenericPhase(
                name=f"M{spec.module_id}.bn{bottleneck_idx}.write",
                cycles=branch_write,
                write_cycles=branch_write,
                bytes_moved=mid_bytes,
            )
        )

    concat_elements = output_area * spec.concat_in_c
    concat_read_cycles = bbi.read_cycles(concat_elements)
    concat_router_cycles = router.materialized_concat_cycles(
        concat_elements,
        branches=spec.split_views + spec.bottleneck_count,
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


def top_level_conv_phases(
    *,
    tile: dict[str, Any],
    module_id: int,
    conv: ConvEngineModel,
    bbi: SfmbBbiModel,
    k_align: int,
) -> list[ConvPhase]:
    layer = _find_layer(tile, module_id)
    output_area = _area(layer["output_required"])
    return [
        conv_phase(
            name=f"M{module_id}.conv",
            input_bytes=int(layer["input_valid_bytes"]),
            output_bytes=int(layer["output_required_bytes"]),
            output_area=output_area,
            input_channels=int(layer["input_channels"]),
            output_channels=int(layer["output_channels"]),
            kernel_h=3,
            kernel_w=3,
            conv=conv,
            bbi=bbi,
            k_align=k_align,
        )
    ]


def build_s0_tile_latency(
    *,
    tile: dict[str, Any],
    c2f_specs: dict[int, C2fSpec],
    conv: ConvEngineModel,
    bbi: SfmbBbiModel,
    router: ChannelRouterModel,
    bypass: BypassAddModel,
    k_align: int,
) -> TileLatencyBreakdown:
    phases: list[ConvPhase | GenericPhase] = []
    phases.extend(top_level_conv_phases(tile=tile, module_id=0, conv=conv, bbi=bbi, k_align=k_align))
    phases.extend(top_level_conv_phases(tile=tile, module_id=1, conv=conv, bbi=bbi, k_align=k_align))
    phases.extend(c2f_phases(tile=tile, spec=c2f_specs[2], conv=conv, bbi=bbi, router=router, bypass=bypass, k_align=k_align))
    phases.extend(top_level_conv_phases(tile=tile, module_id=3, conv=conv, bbi=bbi, k_align=k_align))
    phases.extend(c2f_phases(tile=tile, spec=c2f_specs[4], conv=conv, bbi=bbi, router=router, bypass=bypass, k_align=k_align))

    phase_cycles = {phase.name: phase.total_cycles if isinstance(phase, ConvPhase) else phase.cycles for phase in phases}
    internal_cycles = sum(phase_cycles.values())
    output_layer = _find_layer(tile, 4)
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


def _phase_duration(phase: ConvPhase | GenericPhase) -> int:
    return phase.total_cycles if isinstance(phase, ConvPhase) else phase.cycles


def _top_level_conv_event_operation(
    *,
    tile: dict[str, Any],
    module_id: int,
    conv: ConvEngineModel,
    bbi: SfmbBbiModel,
    k_align: int,
    dependency: str | None,
) -> tuple[list[Operation], str]:
    phase = top_level_conv_phases(tile=tile, module_id=module_id, conv=conv, bbi=bbi, k_align=k_align)[0]
    return (
        [
            Operation(
                name=phase.name,
                resource="conv",
                duration_cycles=phase.total_cycles,
                dependencies=(dependency,) if dependency else (),
                metadata=phase.to_dict(),
            )
        ],
        phase.name,
    )


def _c2f_event_operations(
    *,
    tile: dict[str, Any],
    spec: C2fSpec,
    conv: ConvEngineModel,
    bbi: SfmbBbiModel,
    router: ChannelRouterModel,
    bypass: BypassAddModel,
    k_align: int,
    dependency: str,
) -> tuple[list[Operation], str]:
    layer = _find_layer(tile, spec.module_id)
    output_area = _area(layer["output_required"])
    output_bytes = int(layer["output_required_bytes"])
    input_bytes = int(layer["input_valid_bytes"])
    mid_bytes = output_area * spec.bottleneck_c
    operations: list[Operation] = []

    cv1 = conv_phase(
        name=f"M{spec.module_id}.cv1",
        input_bytes=input_bytes,
        output_bytes=output_area * spec.cv1_out_c,
        output_area=output_area,
        input_channels=spec.cv1_in_c,
        output_channels=spec.cv1_out_c,
        kernel_h=1,
        kernel_w=1,
        conv=conv,
        bbi=bbi,
        k_align=k_align,
    )
    operations.append(
        Operation(
            name=cv1.name,
            resource="conv",
            duration_cycles=cv1.total_cycles,
            dependencies=(dependency,),
            metadata=cv1.to_dict(),
        )
    )

    split = GenericPhase(
        name=f"M{spec.module_id}.split",
        cycles=router.split_view_cycles(spec.split_views),
        compute_cycles=router.split_view_cycles(spec.split_views),
    )
    operations.append(
        Operation(
            name=split.name,
            resource="router",
            duration_cycles=split.cycles,
            dependencies=(cv1.name,),
            metadata=split.to_dict(),
        )
    )

    branch_write_names: list[str] = []
    prev_tensor_name = split.name
    for bottleneck_idx in range(spec.bottleneck_count):
        bn1 = conv_phase(
            name=f"M{spec.module_id}.bn{bottleneck_idx}.cv1",
            input_bytes=mid_bytes if bottleneck_idx == 0 else 0,
            output_bytes=0,
            output_area=output_area,
            input_channels=spec.bottleneck_c,
            output_channels=spec.bottleneck_c,
            kernel_h=3,
            kernel_w=3,
            conv=conv,
            bbi=bbi,
            k_align=k_align,
            input_streamed=bottleneck_idx == 0,
        )
        bn2 = conv_phase(
            name=f"M{spec.module_id}.bn{bottleneck_idx}.cv2",
            input_bytes=0,
            output_bytes=0,
            output_area=output_area,
            input_channels=spec.bottleneck_c,
            output_channels=spec.bottleneck_c,
            kernel_h=3,
            kernel_w=3,
            conv=conv,
            bbi=bbi,
            k_align=k_align,
            input_streamed=False,
        )
        bn_path = GenericPhase(
            name=f"M{spec.module_id}.bn{bottleneck_idx}.path",
            cycles=bn1.total_cycles + bn2.compute_cycles,
            read_cycles=bn1.read_cycles,
            compute_cycles=bn1.compute_cycles + bn2.compute_cycles,
            bytes_moved=mid_bytes if bottleneck_idx == 0 else 0,
            useful_macs=(
                bn1.output_area * bn1.output_channels * bn1.k_raw
                + bn2.output_area * bn2.output_channels * bn2.k_raw
            ),
        )
        operations.append(
            Operation(
                name=bn_path.name,
                resource="conv",
                duration_cycles=bn_path.cycles,
                dependencies=(prev_tensor_name,),
                metadata=bn_path.to_dict(),
            )
        )

        branch_tensor_name = bn_path.name
        if spec.shortcut:
            bn_add = GenericPhase(
                name=f"M{spec.module_id}.bn{bottleneck_idx}.add",
                cycles=bypass.add_cycles(output_area * spec.bottleneck_c),
                compute_cycles=bypass.add_cycles(output_area * spec.bottleneck_c),
                elements=output_area * spec.bottleneck_c,
            )
            operations.append(
                Operation(
                    name=bn_add.name,
                    resource="bypass",
                    duration_cycles=bn_add.cycles,
                    dependencies=(bn_path.name,),
                    metadata=bn_add.to_dict(),
                )
            )
            branch_tensor_name = bn_add.name

        branch_write = GenericPhase(
            name=f"M{spec.module_id}.bn{bottleneck_idx}.write",
            cycles=bbi.write_cycles(mid_bytes),
            write_cycles=bbi.write_cycles(mid_bytes),
            bytes_moved=mid_bytes,
        )
        operations.append(
            Operation(
                name=branch_write.name,
                resource="bbi_write",
                duration_cycles=branch_write.cycles,
                dependencies=(branch_tensor_name,),
                metadata=branch_write.to_dict(),
            )
        )
        branch_write_names.append(branch_write.name)
        prev_tensor_name = branch_tensor_name

    concat_elements = output_area * spec.concat_in_c
    concat = GenericPhase(
        name=f"M{spec.module_id}.concat",
        cycles=max(
            bbi.read_cycles(concat_elements),
            router.materialized_concat_cycles(
                concat_elements,
                branches=spec.split_views + spec.bottleneck_count,
            ),
        ),
        read_cycles=bbi.read_cycles(concat_elements),
        compute_cycles=router.materialized_concat_cycles(
            concat_elements,
            branches=spec.split_views + spec.bottleneck_count,
        ),
        elements=concat_elements,
        bytes_moved=concat_elements,
    )
    operations.append(
        Operation(
            name=concat.name,
            resource="router",
            duration_cycles=concat.cycles,
            dependencies=(split.name, *branch_write_names),
            metadata=concat.to_dict(),
        )
    )

    cv2 = conv_phase(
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
    operations.append(
        Operation(
            name=cv2.name,
            resource="conv",
            duration_cycles=cv2.total_cycles,
            dependencies=(concat.name,),
            metadata=cv2.to_dict(),
        )
    )
    return operations, cv2.name


def build_s0_tile_latency_pipelined(
    *,
    tile: dict[str, Any],
    c2f_specs: dict[int, C2fSpec],
    conv: ConvEngineModel,
    bbi: SfmbBbiModel,
    router: ChannelRouterModel,
    bypass: BypassAddModel,
    k_align: int,
) -> TileLatencyBreakdown:
    operations: list[Operation] = []

    m0_ops, m0_last = _top_level_conv_event_operation(
        tile=tile,
        module_id=0,
        conv=conv,
        bbi=bbi,
        k_align=k_align,
        dependency=None,
    )
    operations.extend(m0_ops)
    m1_ops, m1_last = _top_level_conv_event_operation(
        tile=tile,
        module_id=1,
        conv=conv,
        bbi=bbi,
        k_align=k_align,
        dependency=m0_last,
    )
    operations.extend(m1_ops)
    m2_ops, m2_last = _c2f_event_operations(
        tile=tile,
        spec=c2f_specs[2],
        conv=conv,
        bbi=bbi,
        router=router,
        bypass=bypass,
        k_align=k_align,
        dependency=m1_last,
    )
    operations.extend(m2_ops)
    m3_ops, m3_last = _top_level_conv_event_operation(
        tile=tile,
        module_id=3,
        conv=conv,
        bbi=bbi,
        k_align=k_align,
        dependency=m2_last,
    )
    operations.extend(m3_ops)
    m4_ops, m4_last = _c2f_event_operations(
        tile=tile,
        spec=c2f_specs[4],
        conv=conv,
        bbi=bbi,
        router=router,
        bypass=bypass,
        k_align=k_align,
        dependency=m3_last,
    )
    operations.extend(m4_ops)

    scheduled = schedule_operations(operations)
    phase_cycles = {item.operation.name: item.operation.duration_cycles for item in scheduled}
    internal_cycles = max((item.end_cycle for item in scheduled), default=0)
    output_layer = _find_layer(tile, 4)
    phases = []
    for item in scheduled:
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
        ],
    )
