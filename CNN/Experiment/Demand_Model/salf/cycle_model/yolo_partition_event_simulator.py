"""Complete-partition tile-event replay for a YOLOv8n SALF execution plan.

The simulator consumes already-lowered execution units with per-tile DMA,
compute timing, spatial output regions, and cross-unit dependencies. It then
schedules all reads, computes, and writes on one shared DMA engine and one
shared compute pipeline. Cross-unit reads are released only after producer
tiles covering the required spatial region have been written. The legacy
S0--S8 trace loader remains available as one plan source.

This is a Stage-4 validation model. It does not re-run Stage-3 selection and it
does not claim RTL-accurate SFMB bank-conflict timing.
"""

from __future__ import annotations

import heapq
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


_PARENTS: dict[str, tuple[tuple[str, str], ...]] = {
    "S0": (),
    "S1": (("input", "S0"),),
    "S2": (("input", "S1"),),
    "S3": (("input", "S2"),),
    "S4": (("deep", "S3"), ("lateral", "S1")),
    "S5": (("deep", "S4"), ("lateral", "S0")),
    "S6": (("main", "S5"), ("lateral", "S4")),
    "S7": (("main", "S6"), ("lateral", "S3")),
    "S8": (("P3", "S5"), ("P4", "S6"), ("P5", "S7")),
}

# Selected-segment analytical peaks in the 1536-KB / T24 hardware note.
# Singleton S3 and terminal S8 use maximum traced input-plus-output tile size.
_T24_PEAK_KB = {
    "S0": 689,
    "S1": 823,
    "S2": 1329,
    "S4": 1037,
    "S5": 519,
    "S6": 647,
    "S7": 1294,
}


@dataclass(frozen=True)
class _Region:
    y0: int
    x0: int
    y1: int
    x1: int

    def intersects(self, other: "_Region") -> bool:
        return (
            self.y0 < other.y1
            and other.y0 < self.y1
            and self.x0 < other.x1
            and other.x0 < self.x1
        )


@dataclass(frozen=True)
class _Task:
    name: str
    kind: str
    segment_index: int
    tile_index: int
    duration_cycles: int
    dependencies: tuple[str, ...]
    buffer_B: int = 0
    first_compute: bool = False
    last_compute: bool = False

    @property
    def resource(self) -> str:
        return "compute" if self.kind == "compute" else "dma"


def _region(payload: dict[str, Any]) -> _Region:
    return _Region(*(int(payload[key]) for key in ("y0", "x0", "y1", "x1")))


def _rows(trace: dict[str, Any]) -> list[dict[str, Any]]:
    if "refined_rows" in trace:
        return list(trace["refined_rows"])
    return [dict(tile["refined"]) for tile in trace["tiles"]]


def _timing_vector(trace: dict[str, Any], key: str, tile_key: str) -> list[int]:
    if key in trace:
        return [int(value) for value in trace[key]]
    return [int(tile[tile_key]) for tile in trace["tiles"]]


def _raw_detect_output_channels(trace: dict[str, Any]) -> int:
    channels = {
        int(scale["reg_out_c"]) + int(scale["cls_out_c"])
        for scale in trace.get("spec", {}).get("scales", [])
    }
    if len(channels) != 1:
        raise ValueError("Detect trace does not define one raw-head channel count")
    return next(iter(channels))


def _raw_detect_compute_cycles(row: dict[str, Any]) -> int:
    """End the Detect tile when its convolutional raw heads are complete."""
    operations = list(row.get("scheduled_operations", []))
    convolutional = [
        operation
        for operation in operations
        if not str(operation.get("name", "")).endswith((".dfl", ".format"))
    ]
    if not convolutional:
        raise ValueError("Detect trace has no convolutional raw-head operations")
    return max(int(operation["end_cycle"]) for operation in convolutional)


def _infer_output_regions(trace: dict[str, Any]) -> list[_Region]:
    tiles = trace["tiles"]
    if tiles and "output_region" in tiles[0]:
        return [_region(tile["output_region"]) for tile in tiles]

    rows = _rows(trace)
    tile_h, tile_w = (int(value) for value in trace["spec"]["output_tile"])
    channels = int(rows[0]["segment_output_bytes"]) // (tile_h * tile_w)
    if channels <= 0:
        raise ValueError("Cannot infer output channels from the first full tile")
    max_y = max(int(row["grid_y"]) for row in rows)
    max_x = max(int(row["grid_x"]) for row in rows)
    boundary_h, boundary_w = tile_h, tile_w
    for row in rows:
        area = int(row["segment_output_bytes"]) // channels
        gy, gx = int(row["grid_y"]), int(row["grid_x"])
        if gy == max_y and gx == 0:
            boundary_h = area // tile_w
        if gx == max_x and gy == 0:
            boundary_w = area // tile_h
    full_h = max_y * tile_h + boundary_h
    full_w = max_x * tile_w + boundary_w
    return [
        _Region(
            int(row["grid_y"]) * tile_h,
            int(row["grid_x"]) * tile_w,
            min((int(row["grid_y"]) + 1) * tile_h, full_h),
            min((int(row["grid_x"]) + 1) * tile_w, full_w),
        )
        for row in rows
    ]


def _expanded_s3_input_region(output: _Region, producer_regions: list[_Region]) -> _Region:
    full_h = max(region.y1 for region in producer_regions)
    full_w = max(region.x1 for region in producer_regions)
    return _Region(
        max(0, output.y0 - 6),
        max(0, output.x0 - 6),
        min(full_h, output.y1 + 6),
        min(full_w, output.x1 + 6),
    )


def _consumer_regions(
    segment_id: str,
    tile: dict[str, Any],
    output_region: _Region,
    producer_regions: dict[str, list[_Region]],
) -> list[tuple[str, _Region]]:
    if segment_id == "S0":
        return []
    if segment_id == "S3":
        return [("input", _expanded_s3_input_region(output_region, producer_regions["S2"]))]
    if segment_id == "S8":
        return [(str(tile["scale_name"]), _region(tile["input_region"]))]
    region_keys = {
        "input": "input_region",
        "deep": "deep_input_region",
        "main": "main_input_region",
        "lateral": "lateral_input_region",
    }
    return [
        (input_name, _region(tile[region_keys[input_name]]))
        for input_name, _ in _PARENTS[segment_id]
    ]


def load_yolo_partition_traces(trace_dir: Path, *, tile_size: int = 24) -> list[dict[str, Any]]:
    """Load the fixed S0--S8 hardware latency traces."""
    if tile_size != 24:
        raise ValueError(
            "Complete-partition Stage-4 replay is currently calibrated only for the selected T24 plan"
        )
    traces: list[dict[str, Any]] = []
    for index in range(9):
        path = trace_dir / f"yolov8n_s{index}_{tile_size}x{tile_size}_latency.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing YOLO latency trace: {path}")
        with path.open("r", encoding="utf-8") as handle:
            trace = json.load(handle)
        segment_id = str(trace["spec"]["segment_id"])
        if segment_id != f"S{index}":
            raise ValueError(f"Unexpected segment id in {path}: {segment_id}")
        traces.append(trace)
    return traces


def build_yolo_partition_workloads(traces: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert latency traces into complete-plan tile workloads."""
    actual = list(traces)
    if len(actual) != 9:
        raise ValueError("The representative YOLO partition requires S0 through S8")
    output_regions = {
        f"S{index}": _infer_output_regions(trace) for index, trace in enumerate(actual)
    }
    workloads: list[dict[str, Any]] = []
    for segment_index, trace in enumerate(actual):
        segment_id = f"S{segment_index}"
        rows = _rows(trace)
        preloads = _timing_vector(trace, "refined_preload_cycles", "preload_cycles")
        writes = _timing_vector(trace, "writeback_cycles", "writeback_cycles")
        raw_detect_channels = (
            _raw_detect_output_channels(trace) if segment_id == "S8" else None
        )
        tiles = []
        for tile_index, (raw_tile, row, read_cycles, write_cycles) in enumerate(
            zip(trace["tiles"], rows, preloads, writes)
        ):
            output_region = output_regions[segment_id][tile_index]
            write_bytes = int(row["segment_output_bytes"])
            compute_cycles = int(row["internal_cycles"])
            effective_write_cycles = int(write_cycles)
            if raw_detect_channels is not None:
                output_area = (
                    (output_region.y1 - output_region.y0)
                    * (output_region.x1 - output_region.x0)
                )
                write_bytes = output_area * raw_detect_channels
                compute_cycles = _raw_detect_compute_cycles(row)
                old_write_bytes = int(row["segment_output_bytes"])
                bytes_per_cycle = max(
                    1,
                    (old_write_bytes + int(write_cycles) - 1)
                    // int(write_cycles),
                )
                effective_write_cycles = (
                    write_bytes + bytes_per_cycle - 1
                ) // bytes_per_cycle
            tiles.append(
                {
                    "tile_id": int(row["tile_id"]),
                    "grid_y": int(row["grid_y"]),
                    "grid_x": int(row["grid_x"]),
                    "read_bytes": int(row["input_bytes"] if tile_index == 0 else row["new_input_bytes"]),
                    "write_bytes": write_bytes,
                    "read_cycles": int(read_cycles),
                    "compute_cycles": compute_cycles,
                    "write_cycles": effective_write_cycles,
                    "required_regions": [
                        (dict(_PARENTS[segment_id])[input_name], required)
                        for input_name, required in _consumer_regions(
                            segment_id,
                            raw_tile,
                            output_regions[segment_id][tile_index],
                            output_regions,
                        )
                    ],
                }
            )
        traced_peak = max(
            (tile["read_bytes"] + tile["write_bytes"] for tile in tiles), default=0
        )
        peak_b = _T24_PEAK_KB.get(segment_id, (traced_peak + 1023) // 1024) * 1024
        workload = {
                "segment_id": segment_id,
                "unit_id": segment_id,
                "execution_modules": [],
                "topology": trace["spec"].get("topology", ""),
                "standalone_total_cycles": int(
                    trace["refined_total_cycles"]
                    if "refined_total_cycles" in trace
                    else trace["summary"]["refined"]["total_cycles"]
                ),
                "peak_fm_buffer_B": int(peak_b),
                "peak_source": "selected-segment-analytic" if segment_id in _T24_PEAK_KB else "traced-tile-input-plus-output",
                "output_regions": output_regions[segment_id],
                "tiles": tiles,
            }
        if raw_detect_channels is not None:
            workload.update(
                {
                    "execution_boundary": (
                        "raw-head-tensors-before-dfl-decode-formatting-and-nms"
                    ),
                    "raw_head_channels": raw_detect_channels,
                    "excluded_postprocessing": ["DFL", "formatting", "NMS"],
                    "standalone_total_cycles": sum(
                        int(tile["read_cycles"])
                        + int(tile["compute_cycles"])
                        + int(tile["write_cycles"])
                        for tile in tiles
                    ),
                }
            )
        workloads.append(workload)
    return workloads


def _producer_dependencies(
    producer: dict[str, Any], required: _Region, *, prefix: str
) -> list[str]:
    dependencies = [
        f"{prefix}:write:{index}"
        for index, region in enumerate(producer["output_regions"])
        if region.intersects(required)
    ]
    if not dependencies:
        dependencies.append(f"{prefix}:write:{len(producer['tiles']) - 1}")
    return dependencies


def _build_tasks(
    workloads: list[dict[str, Any]],
    *,
    input_buffer_slots: int,
    output_buffer_slots: int,
    allow_boundary_prefetch: bool,
) -> dict[str, _Task]:
    tasks: dict[str, _Task] = {}
    by_id = {
        str(workload.get("unit_id", workload["segment_id"])): workload
        for workload in workloads
    }
    index_by_id = {
        str(workload.get("unit_id", workload["segment_id"])): index
        for index, workload in enumerate(workloads)
    }
    for segment_index, workload in enumerate(workloads):
        segment_id = workload["segment_id"]
        prefix = f"u{segment_index}"
        previous = workloads[segment_index - 1] if segment_index else None
        for tile_index, tile in enumerate(workload["tiles"]):
            read_name = f"{prefix}:read:{tile_index}"
            compute_name = f"{prefix}:compute:{tile_index}"
            write_name = f"{prefix}:write:{tile_index}"
            read_dependencies: list[str] = []
            if tile_index >= input_buffer_slots:
                read_dependencies.append(f"{prefix}:compute:{tile_index - input_buffer_slots}")
            if tile_index and bool(tile.get("defer_input_until_previous_compute", False)):
                read_dependencies.append(f"{prefix}:compute:{tile_index - 1}")
            for producer_id, required in tile["required_regions"]:
                producer = by_id[producer_id]
                producer_prefix = f"u{index_by_id[producer_id]}"
                if allow_boundary_prefetch:
                    read_dependencies.extend(
                        _producer_dependencies(producer, required, prefix=producer_prefix)
                    )
                else:
                    read_dependencies.extend(
                        f"{producer_prefix}:write:{index}" for index in range(len(producer["tiles"]))
                    )
            if not allow_boundary_prefetch and previous is not None:
                previous_prefix = f"u{segment_index - 1}"
                read_dependencies.extend(
                    f"{previous_prefix}:write:{index}"
                    for index in range(len(previous["tiles"]))
                )
            compute_dependencies = [read_name]
            if tile_index:
                compute_dependencies.append(f"{prefix}:compute:{tile_index - 1}")
            elif previous is not None:
                compute_dependencies.append(
                    f"u{segment_index - 1}:compute:{len(previous['tiles']) - 1}"
                )
            if tile_index >= output_buffer_slots:
                compute_dependencies.append(f"{prefix}:write:{tile_index - output_buffer_slots}")
            tasks[read_name] = _Task(
                read_name, "read", segment_index, tile_index,
                int(tile["read_cycles"]), tuple(dict.fromkeys(read_dependencies)),
                buffer_B=int(tile["read_bytes"]),
            )
            tasks[compute_name] = _Task(
                compute_name, "compute", segment_index, tile_index,
                int(tile["compute_cycles"]), tuple(dict.fromkeys(compute_dependencies)),
                first_compute=tile_index == 0,
                last_compute=tile_index == len(workload["tiles"]) - 1,
            )
            tasks[write_name] = _Task(
                write_name, "write", segment_index, tile_index,
                int(tile["write_cycles"]), (compute_name,),
            )
    return tasks


class BufferCapacityError(RuntimeError):
    """The conservative live-allocation reservation cannot fit the budget."""


def _schedule(
    tasks: dict[str, _Task], workloads: list[dict[str, Any]], *, fm_buffer_B: int,
    input_buffer_slots: int = 1, output_buffer_slots: int = 1,
) -> tuple[int, list[dict[str, Any]], dict[str, Any]]:
    dependents = {name: [] for name in tasks}
    remaining = {name: len(task.dependencies) for name, task in tasks.items()}
    for task in tasks.values():
        for dependency in task.dependencies:
            if dependency not in tasks:
                raise ValueError(f"{task.name} has unknown dependency {dependency}")
            dependents[dependency].append(task.name)
    ready: dict[str, list[tuple[int, int, str]]] = {kind: [] for kind in ("read", "compute", "write")}
    for task in tasks.values():
        if remaining[task.name] == 0:
            heapq.heappush(ready[task.kind], (task.segment_index, task.tile_index, task.name))
    resources: dict[str, str | None] = {"dma": None, "compute": None}
    completions: list[tuple[int, int, str]] = []
    sequence = 0
    current = 0
    completed: dict[str, int] = {}
    starts: dict[str, int] = {}
    events: list[dict[str, Any]] = []
    peak_committed_B = 0
    peak_cycle = 0
    timeline = [{"cycle": 0, "live_buffer_B": 0, "change": "initial"}]
    reservations = {}
    reservation_sizes = []
    remaining_writes = []
    for workload in workloads:
        tiles = workload['tiles']
        peak = int(workload['peak_fm_buffer_B'])
        certificate = workload.get('buffer_lifetime_certificate')
        if certificate is not None and (not certificate.get('contract_id') or
                                       int(certificate['peak_B']) != peak):
            raise ValueError('Live-tensor peak disagrees with lifetime certificate')
        if peak < 0:
            raise ValueError('Negative live-tensor peak')
        # The registered peak covers one working tile plus retained regions.
        # Additional DMA slots are distinct staging allocations. Reserving
        # their maxima over the unit lifetime is a conservative upper bound,
        # not a claim of exact per-cycle tensor allocation.
        extra_input = (min(input_buffer_slots, len(tiles))-1) * max(t['read_bytes'] for t in tiles)
        extra_output = (min(output_buffer_slots, len(tiles))-1) * max(t['write_bytes'] for t in tiles)
        reservation_sizes.append(peak + extra_input + extra_output)
        remaining_writes.append(len(tiles))

    def record(change: str) -> None:
        nonlocal peak_committed_B, peak_cycle
        live = sum(reservations.values())
        if live > peak_committed_B:
            peak_committed_B = live
            peak_cycle = current
        timeline.append({"cycle": current, "live_buffer_B": live, "change": change})

    def dispatch(kind: str) -> bool:
        nonlocal sequence
        resource = "compute" if kind == "compute" else "dma"
        if resources[resource] is not None or not ready[kind]:
            return False
        _, _, name = ready[kind][0]
        task = tasks[name]
        if task.segment_index not in reservations:
            required = reservation_sizes[task.segment_index]
            if sum(reservations.values()) + required > fm_buffer_B:
                return False
            reservations[task.segment_index] = required
            record(f"allocate unit {task.segment_index}")
        heapq.heappop(ready[kind])
        starts[name] = current
        resources[resource] = name
        sequence += 1
        heapq.heappush(completions, (current + task.duration_cycles, sequence, name))
        return True

    while len(completed) < len(tasks):
        dispatch("read") or dispatch("write")
        dispatch("compute")
        if not completions:
            blocked = [name for queue in ready.values() for _, _, name in queue]
            if blocked:
                raise BufferCapacityError(f'Live-tensor reservation exceeds buffer; ready={blocked[:8]}')
            raise RuntimeError(f"YOLO partition event graph is deadlocked; ready={blocked[:8]}")
        current = completions[0][0]
        finishing: list[str] = []
        while completions and completions[0][0] == current:
            _, _, name = heapq.heappop(completions)
            finishing.append(name)
        for name in finishing:
            task = tasks[name]
            completed[name] = current
            resources[task.resource] = None
            if task.kind == 'write':
                remaining_writes[task.segment_index] -= 1
                if remaining_writes[task.segment_index] == 0:
                    reservations.pop(task.segment_index)
                    record(f"release unit {task.segment_index} after final write")
            events.append(
                {
                    "name": name,
                    "kind": task.kind,
                    "segment_id": str(
                        workloads[task.segment_index].get(
                            "unit_id", workloads[task.segment_index]["segment_id"]
                        )
                    ),
                    "tile_index": task.tile_index,
                    "start_cycle": starts[name],
                    "end_cycle": current,
                    "duration_cycles": task.duration_cycles,
                }
            )
            for dependent in dependents[name]:
                remaining[dependent] -= 1
                if remaining[dependent] == 0:
                    item = tasks[dependent]
                    heapq.heappush(ready[item.kind], (item.segment_index, item.tile_index, item.name))
    return current, events, {
        "model": "registered-live-region-peak-plus-dma-slots-reservation-v2",
        "bound_kind": "conservative-upper-bound-not-exact-cycle-live-tensor-sum",
        "unit_reservation_B": reservation_sizes,
        "fm_buffer_budget_B": fm_buffer_B,
        "peak_live_buffer_B": peak_committed_B,
        "peak_live_buffer_cycle": peak_cycle,
        "buffer_feasible": peak_committed_B <= fm_buffer_B,
        "headroom_B": fm_buffer_B - peak_committed_B,
        "timeline": timeline,
    }


def simulate_yolo_partition(
    workloads: Iterable[dict[str, Any]],
    *,
    clock_mhz: float = 250.0,
    fm_buffer_kb: int = 1536,
    input_buffer_slots: int = 2,
    output_buffer_slots: int = 2,
    allow_boundary_prefetch: bool = True,
    include_events: bool = False,
    include_buffer_timeline: bool = False,
) -> dict[str, Any]:
    """Replay a complete Stage-3 execution plan on shared DMA/compute resources."""
    actual = list(workloads)
    if not actual:
        raise ValueError("The complete execution plan must contain at least one unit")
    if min(clock_mhz, fm_buffer_kb, input_buffer_slots, output_buffer_slots) <= 0:
        raise ValueError("Clock, capacity, and slot counts must be positive")
    tasks = _build_tasks(
        actual,
        input_buffer_slots=input_buffer_slots,
        output_buffer_slots=output_buffer_slots,
        allow_boundary_prefetch=allow_boundary_prefetch,
    )
    total_cycles, events, buffer = _schedule(tasks, actual, fm_buffer_B=fm_buffer_kb * 1024,
        input_buffer_slots=input_buffer_slots, output_buffer_slots=output_buffer_slots)
    event_by_name = {event["name"]: event for event in events}
    segment_rows = []
    for unit_index, workload in enumerate(actual):
        segment_id = workload["segment_id"]
        unit_id = str(workload.get("unit_id", segment_id))
        prefix = f"u{unit_index}"
        tile_count = len(workload["tiles"])
        first = min(event_by_name[f"{prefix}:read:{index}"]["start_cycle"] for index in range(tile_count))
        last = max(event_by_name[f"{prefix}:write:{index}"]["end_cycle"] for index in range(tile_count))
        segment_rows.append(
            {
                "segment_id": segment_id,
                "unit_id": unit_id,
                "execution_modules": workload.get("execution_modules", []),
                "topology": workload["topology"],
                "tile_count": tile_count,
                "start_cycle": first,
                "finish_cycle": last,
                "elapsed_cycles": last - first,
                "read_bytes": sum(tile["read_bytes"] for tile in workload["tiles"]),
                "write_bytes": sum(tile["write_bytes"] for tile in workload["tiles"]),
                "compute_cycles": sum(tile["compute_cycles"] for tile in workload["tiles"]),
                "peak_fm_buffer_B": workload["peak_fm_buffer_B"],
                "peak_source": workload["peak_source"],
            }
        )
    read_cycles = sum(task.duration_cycles for task in tasks.values() if task.kind == "read")
    write_cycles = sum(task.duration_cycles for task in tasks.values() if task.kind == "write")
    compute_cycles = sum(task.duration_cycles for task in tasks.values() if task.kind == "compute")
    standalone_sum_cycles = sum(
        int(
            workload.get(
                "standalone_total_cycles",
                sum(
                    int(tile["read_cycles"])
                    + int(tile["compute_cycles"])
                    + int(tile["write_cycles"])
                    for tile in workload["tiles"]
                ),
            )
        )
        for workload in actual
    )
    prefetch_events = 0
    prefetch_bytes = 0
    for segment_index in range(1, len(actual)):
        previous = actual[segment_index - 1]
        previous_last_compute = event_by_name[
            f"u{segment_index - 1}:compute:{len(previous['tiles']) - 1}"
        ]["end_cycle"]
        for tile_index, tile in enumerate(actual[segment_index]["tiles"]):
            event = event_by_name[f"u{segment_index}:read:{tile_index}"]
            if event["start_cycle"] < previous_last_compute:
                prefetch_events += 1
                prefetch_bytes += tile["read_bytes"]
    result = {
        "timing_model": "yolov8n-salf-complete-partition-tile-event-v1",
        "selection_scope": "complete Stage-3 execution plan; no Stage-4 reselection",
        "boundary_prefetch_enabled": allow_boundary_prefetch,
        "input_buffer_slots": input_buffer_slots,
        "output_buffer_slots": output_buffer_slots,
        "clock_mhz": clock_mhz,
        "total_cycles": total_cycles,
        "latency_ms": total_cycles / (clock_mhz * 1000.0),
        "fps": clock_mhz * 1e6 / total_cycles,
        "tile_count": sum(len(workload["tiles"]) for workload in actual),
        "event_count": len(tasks),
        "read_cycles": read_cycles,
        "write_cycles": write_cycles,
        "compute_cycles": compute_cycles,
        "standalone_segment_sum_cycles": standalone_sum_cycles,
        "cross_boundary_overlap_savings_cycles": standalone_sum_cycles - total_cycles,
        "activation_read_bytes": sum(row["read_bytes"] for row in segment_rows),
        "activation_write_bytes": sum(row["write_bytes"] for row in segment_rows),
        "activation_ema_bytes": sum(row["read_bytes"] + row["write_bytes"] for row in segment_rows),
        "boundary_prefetch_read_events": prefetch_events,
        "boundary_prefetch_read_bytes": prefetch_bytes,
        "segments": segment_rows,
        "buffer": buffer,
        "limitations": [
            "Replays the supplied complete Stage-3 plan and does not reselect candidates.",
            "Uses traced per-tile pipeline cycles; it does not add an RTL SFMB bank-conflict model.",
            "Internal live-region peaks and additional DMA-slot allocations are conservatively reserved from first use through final write; this is not exact per-cycle tensor liveness.",
            "Producer coverage uses spatial tile overlap and external boundary write completion.",
        ],
    }
    if include_events:
        result["events"] = sorted(events, key=lambda event: (event["start_cycle"], event["end_cycle"], event["name"]))
    if not include_buffer_timeline:
        result["buffer"] = dict(buffer)
        result["buffer"].pop("timeline", None)
    return result


def replay_yolo_partition(
    trace_dir: Path,
    *,
    tile_size: int = 24,
    **simulation_options: Any,
) -> dict[str, Any]:
    traces = load_yolo_partition_traces(trace_dir, tile_size=tile_size)
    workloads = build_yolo_partition_workloads(traces)
    return simulate_yolo_partition(workloads, **simulation_options)
