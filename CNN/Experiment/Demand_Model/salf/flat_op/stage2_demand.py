"""Numerical Stage-2 demand evaluation for FlatOp SALF candidates.

The evaluator is deliberately separate from the top-level-module model.  It
uses the same method-neutral spatial, tiling, overlap, storage, and MAC
primitives, but consumes explicit FlatOp DAGs and candidate boundaries.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from typing import Any, Iterable

from segment_level.stage2.segment_resource_feasibility import BufferDecision, assess_segment_buffer
from common.cost_primitives import conv_macs, region_bytes
from common.boundary_tensor_policy import (
    CONSERVATIVE_DRAM,
    boundary_policy_annotation,
)
from common.spatial_regions import Region, disjoint_union, intersections
from common.tile_traversal import Tile, generate_tiles
from salf.common_overlap_adapter import evaluate_salf_overlap

from .mappings import backward_input_regions
from .profile import FlatOpGraphView, flat_op_profile_fingerprint


TensorRef = tuple[str, int]


RETENTION_LIFETIME_CONTRACT_ID = (
    "flat-op-vertical-track-persistent-stripe-lifetime-v2"
)


def _channels(shape: list[int]) -> int:
    if len(shape) != 4:
        raise ValueError(f"expected an NCHW tensor shape, got {shape}")
    return int(shape[1])


def _tensor_bytes(shape: list[int], bytes_act: int) -> int:
    result = bytes_act
    for value in shape:
        result *= int(value)
    return result


def _region_bytes(regions: Iterable[Region], shape: list[int], bytes_act: int) -> int:
    return region_bytes(
        regions, channels=_channels(shape), bytes_per_element=bytes_act
    )


def _incoming_by_port(view: FlatOpGraphView, operation_id: str) -> dict[int, dict]:
    return {
        int(edge.get("target_input", 0)): edge
        for edge in view.sources[operation_id]
    }


def _trace_output_tile(
    view: FlatOpGraphView,
    operation_ids: list[str],
    exit_ref: TensorRef,
    output_region: Region,
) -> dict[str, Any]:
    """Propagate one segment-output tile through an explicit FlatOp DAG."""

    selected = set(operation_ids)
    required: dict[TensorRef, list[Region]] = {exit_ref: [output_region]}
    boundary_inputs: dict[str, dict[str, Any]] = {}
    for operation_id in reversed(operation_ids):
        operation = view.operation(operation_id)
        incoming = _incoming_by_port(view, operation_id)
        input_regions: dict[int, list[Region]] = defaultdict(list)
        mapped = False
        for output_port in range(len(operation["output_shapes"])):
            for region in required.get((operation_id, output_port), []):
                mapped_inputs = backward_input_regions(
                    operation, region, output_port=output_port
                )
                for input_port, input_region in enumerate(mapped_inputs):
                    input_regions[input_port].append(input_region)
                mapped = True
        if not mapped:
            continue
        for input_port, regions in input_regions.items():
            union = disjoint_union(regions)
            edge = incoming.get(input_port)
            if edge is not None and str(edge["source"]) in selected:
                ref = (str(edge["source"]), int(edge.get("source_output", 0)))
                required[ref] = disjoint_union([*required.get(ref, []), *union])
                continue
            if edge is None:
                key = f"MODEL_INPUT@{operation_id}:{input_port}"
                shape = operation["input_shapes"][input_port]
                source = None
                source_output = None
            else:
                source = str(edge["source"])
                source_output = int(edge.get("source_output", 0))
                key = f"{source}:{source_output}"
                shape = view.operation(source)["output_shapes"][source_output]
            row = boundary_inputs.setdefault(
                key,
                {
                    "shape": shape,
                    "regions": [],
                    "consumers": [],
                    "source": source,
                    "source_output": source_output,
                },
            )
            row["regions"] = disjoint_union([*row["regions"], *union])
            if operation_id not in row["consumers"]:
                row["consumers"].append(operation_id)
    return {"required": required, "boundary_inputs": boundary_inputs}


def _tile_traces(
    view: FlatOpGraphView,
    descriptor: dict[str, Any],
) -> list[tuple[Tile, dict[str, Any]]]:
    operation_ids = [str(value) for value in descriptor["operation_ids"]]
    result = []
    tile_offset = 0
    for exit_index, exit_tensor in enumerate(descriptor["exit_tensors"]):
        exit_shape = exit_tensor["shape"]
        exit_ref = (str(exit_tensor["source"]), int(exit_tensor["source_output"]))
        tiles = generate_tiles(
            width=int(exit_shape[3]),
            height=int(exit_shape[2]),
            tile_width=int(descriptor["tile_w"]),
            tile_height=int(descriptor["tile_h"]),
            scan_order="vertical-track",
        )
        for tile in tiles:
            trace = _trace_output_tile(view, operation_ids, exit_ref, tile.region)
            trace["exit_index"] = exit_index
            trace["exit_ref"] = exit_ref
            trace["exit_tensor"] = exit_tensor
            result.append((replace(tile, tile_id=tile.tile_id + tile_offset), trace))
        tile_offset += len(tiles)
    return result


def _predecessor_trace(
    traces_by_grid: dict[tuple[TensorRef, int, int], dict[str, Any]],
    predecessor: tuple[int, int] | None,
    exit_ref: TensorRef | None = None,
) -> dict[str, Any] | None:
    if predecessor is None:
        return None
    if exit_ref is None:
        matches = [
            trace
            for (candidate_ref, grid_x, grid_y), trace in traces_by_grid.items()
            if (grid_x, grid_y) == predecessor
        ]
        return matches[0] if len(matches) == 1 else None
    return traces_by_grid.get((exit_ref, predecessor[0], predecessor[1]))


def _regions_for_ref(trace: dict[str, Any] | None, ref: TensorRef) -> list[Region]:
    if trace is None:
        return []
    return trace["required"].get(ref, [])


def _boundary_regions(trace: dict[str, Any] | None, key: str) -> list[Region]:
    if trace is None:
        return []
    row = trace["boundary_inputs"].get(key)
    return [] if row is None else row["regions"]


def _conv_cost(
    operation: dict[str, Any], regions: Iterable[Region]
) -> int:
    if operation["op_type"] not in {"Conv2d", "ConvAct"}:
        return 0
    attrs = operation.get("attributes") or {}
    return conv_macs(
        regions,
        input_channels=int(attrs["in_channels"]),
        output_channels=int(attrs["out_channels"]),
        kernel_size=attrs.get("kernel_size", 1),
        groups=int(attrs.get("groups", 1)),
    )


def _consumer_release_steps(
    view: FlatOpGraphView, operation_ids: list[str]
) -> tuple[dict[TensorRef, int], dict[str, int]]:
    """Return conservative release steps, extending view-only split aliases."""

    selected = set(operation_ids)
    local = {operation_id: index for index, operation_id in enumerate(operation_ids)}
    release: dict[TensorRef, int] = {}
    split_parent: dict[TensorRef, TensorRef] = {}
    for operation_id in operation_ids:
        operation = view.operation(operation_id)
        if operation["op_type"] == "ChannelSplit":
            edge = _incoming_by_port(view, operation_id).get(0)
            if edge is not None and str(edge["source"]) in selected:
                parent = (str(edge["source"]), int(edge.get("source_output", 0)))
                for output_port in range(len(operation["output_shapes"])):
                    split_parent[(operation_id, output_port)] = parent

    for operation_id in operation_ids:
        operation = view.operation(operation_id)
        for output_port in range(len(operation["output_shapes"])):
            ref = (operation_id, output_port)
            consumers = [
                local[str(edge["target"])]
                for edge in view.consumers[operation_id]
                if int(edge.get("source_output", 0)) == output_port
                and str(edge["target"]) in selected
            ]
            release[ref] = max(consumers, default=local[operation_id])
    for alias, parent in split_parent.items():
        release[parent] = max(release.get(parent, 0), release.get(alias, 0))

    entry_release: dict[str, int] = {}
    for operation_id in operation_ids:
        for input_port, edge in _incoming_by_port(view, operation_id).items():
            if str(edge["source"]) in selected:
                continue
            key = f"{edge['source']}:{int(edge.get('source_output', 0))}"
            entry_release[key] = max(entry_release.get(key, 0), local[operation_id])
        operation = view.operation(operation_id)
        driven = _incoming_by_port(view, operation_id)
        for input_port in range(len(operation["input_shapes"])):
            if input_port not in driven:
                key = f"MODEL_INPUT@{operation_id}:{input_port}"
                entry_release[key] = max(entry_release.get(key, 0), local[operation_id])
    return release, entry_release


def _tile_working_peak(
    view: FlatOpGraphView,
    descriptor: dict[str, Any],
    trace: dict[str, Any],
    *,
    bytes_act: int,
) -> int:
    operation_ids = [str(value) for value in descriptor["operation_ids"]]
    release, entry_release = _consumer_release_steps(view, operation_ids)
    peak = 0
    for step, operation_id in enumerate(operation_ids):
        live = 0
        for key, row in trace["boundary_inputs"].items():
            if entry_release.get(key, -1) >= step:
                live += _region_bytes(row["regions"], row["shape"], bytes_act)
        for producer_step, producer_id in enumerate(operation_ids[: step + 1]):
            operation = view.operation(producer_id)
            # ChannelSplit is a view. Its source allocation remains live via
            # the extended release above; no second physical allocation is made.
            if operation["op_type"] == "ChannelSplit":
                continue
            for output_port, shape in enumerate(operation["output_shapes"]):
                ref = (producer_id, output_port)
                if release.get(ref, producer_step) >= step:
                    live += _region_bytes(
                        trace["required"].get(ref, []), shape, bytes_act
                    )
        peak = max(peak, live)
    return peak


def _keyed_region_bytes(
    regions_by_key: dict[object, list[Region]],
    shapes_by_key: dict[object, list[int]],
    bytes_act: int,
) -> int:
    return sum(
        _region_bytes(disjoint_union(regions), shapes_by_key[key], bytes_act)
        for key, regions in regions_by_key.items()
    )


def _persistent_reuse_lifetime_peak(
    view: FlatOpGraphView,
    descriptor: dict[str, Any],
    traces: list[tuple[Tile, dict[str, Any]]],
    *,
    d_ic: int,
) -> dict[str, int | str]:
    """Measure reuse that remains live across a complete vertical track.

    A y-first scan cannot release an across-track value after its producing
    tile: tile ``(x, y)`` produces data for ``(x + 1, y)``, but every later y
    tile in track x executes before that consumer.  Therefore the complete
    incoming/outgoing x-boundary stripe, rather than one neighbor overlap, is
    live at the track transition.  The along-track window is conservatively
    added because it can coexist with that stripe.

    ChannelSplit outputs are views into their parent allocation and are not
    charged as independent retained storage.  The parent FlatOp requirement
    already has its lifetime extended by ``_consumer_release_steps``.
    """

    bytes_act = int(descriptor["bytes_act"])
    operation_ids = [str(value) for value in descriptor["operation_ids"]]
    policy_ids = [str(value) for value in descriptor["policy_operation_ids"]]
    policy_index = {operation_id: index for index, operation_id in enumerate(policy_ids)}
    operation_shapes: dict[TensorRef, list[int]] = {}
    across_enabled: dict[TensorRef, bool] = {}
    for operation_id in operation_ids:
        operation = view.operation(operation_id)
        if operation["op_type"] == "ChannelSplit":
            continue
        assigned = (
            "IC"
            if operation_id in policy_index and policy_index[operation_id] < d_ic
            else "II"
        )
        for output_port, shape in enumerate(operation["output_shapes"]):
            ref = (operation_id, output_port)
            operation_shapes[ref] = shape
            across_enabled[ref] = assigned == "II"

    # Exit tensors are separate executions in the current Stage-2 contract;
    # match the existing peak=max(tile) treatment rather than summing heads.
    traces_by_exit: dict[TensorRef, dict[tuple[int, int], dict[str, Any]]] = defaultdict(dict)
    for tile, trace in traces:
        traces_by_exit[trace["exit_ref"]][(tile.grid_x, tile.grid_y)] = trace

    peak_retained = 0
    peak_across = 0
    peak_along = 0
    peak_grid_x = 0
    for exit_traces in traces_by_exit.values():
        if not exit_traces:
            continue
        tiles_w = max(grid_x for grid_x, _ in exit_traces) + 1
        tiles_h = max(grid_y for _, grid_y in exit_traces) + 1

        for grid_x in range(tiles_w):
            incoming: dict[object, list[Region]] = defaultdict(list)
            outgoing: dict[object, list[Region]] = defaultdict(list)
            shapes: dict[object, list[int]] = dict(operation_shapes)
            track_along_peak = 0

            for grid_y in range(tiles_h):
                current = exit_traces[(grid_x, grid_y)]
                previous_y = exit_traces.get((grid_x, grid_y - 1))
                previous_x = exit_traces.get((grid_x - 1, grid_y))
                next_x = exit_traces.get((grid_x + 1, grid_y))
                along: dict[object, list[Region]] = defaultdict(list)

                for ref in operation_shapes:
                    required = _regions_for_ref(current, ref)
                    if previous_y is not None:
                        along[ref].extend(
                            intersections(required, _regions_for_ref(previous_y, ref))
                        )
                    if across_enabled[ref] and previous_x is not None:
                        incoming[ref].extend(
                            intersections(required, _regions_for_ref(previous_x, ref))
                        )
                    if across_enabled[ref] and next_x is not None:
                        outgoing[ref].extend(
                            intersections(required, _regions_for_ref(next_x, ref))
                        )

                boundary_keys = set(current["boundary_inputs"])
                if previous_y is not None:
                    boundary_keys.update(previous_y["boundary_inputs"])
                if previous_x is not None:
                    boundary_keys.update(previous_x["boundary_inputs"])
                if next_x is not None:
                    boundary_keys.update(next_x["boundary_inputs"])
                for key in boundary_keys:
                    row = current["boundary_inputs"].get(key)
                    if row is None:
                        continue
                    storage_key = ("boundary", key)
                    shapes[storage_key] = row["shape"]
                    required = row["regions"]
                    if previous_y is not None:
                        along[storage_key].extend(
                            intersections(required, _boundary_regions(previous_y, key))
                        )
                    # The first policy-bearing operation controls boundary
                    # across-track retention, matching EMA accounting below.
                    if d_ic == 0 and previous_x is not None:
                        incoming[storage_key].extend(
                            intersections(required, _boundary_regions(previous_x, key))
                        )
                    if d_ic == 0 and next_x is not None:
                        outgoing[storage_key].extend(
                            intersections(required, _boundary_regions(next_x, key))
                        )

                track_along_peak = max(
                    track_along_peak,
                    _keyed_region_bytes(along, shapes, bytes_act),
                )

            incoming_b = _keyed_region_bytes(incoming, shapes, bytes_act)
            outgoing_b = _keyed_region_bytes(outgoing, shapes, bytes_act)
            track_across = max(incoming_b, outgoing_b)
            track_retained = track_across + track_along_peak
            if track_retained > peak_retained:
                peak_retained = track_retained
                peak_grid_x = grid_x
            peak_across = max(peak_across, track_across)
            peak_along = max(peak_along, track_along_peak)

    return {
        "peak_persistent_retained_B": peak_retained,
        "peak_across_track_stripe_B": peak_across,
        "peak_along_track_window_B": peak_along,
        "persistent_peak_grid_x": peak_grid_x,
        "retention_lifetime_contract_id": RETENTION_LIFETIME_CONTRACT_ID,
    }


def _policy_label(policy_ids: list[str], d_ic: int) -> tuple[str, str]:
    count = len(policy_ids)
    if count == 0 or d_ic == 0:
        return "II", "II"
    if d_ic == count:
        return "IC", "IC"
    return "IC_PREFIX_II", f"IC^{d_ic}+II^{count - d_ic}"


def _evaluate_descriptor(
    view: FlatOpGraphView,
    descriptor: dict[str, Any],
    fallback_ema_by_operation: dict[str, int],
) -> list[dict[str, Any]]:
    if descriptor["stage2_entry_status"] != "ready-for-resource-model":
        return []
    bytes_act = int(descriptor["bytes_act"])
    budget_b = int(descriptor["fm_buffer_kb"]) * 1024
    operation_ids = [str(value) for value in descriptor["operation_ids"]]
    policy_ids = [str(value) for value in descriptor["policy_operation_ids"]]
    policy_index = {operation_id: index for index, operation_id in enumerate(policy_ids)}
    traces = _tile_traces(view, descriptor)
    traces_by_grid = {
        (trace["exit_ref"], tile.grid_x, tile.grid_y): trace
        for tile, trace in traces
    }
    fallback_ema = sum(fallback_ema_by_operation[value] for value in operation_ids)
    # Spatial partitioning dominates runtime. Cache both strategy endpoints
    # once per operation/tile so all d_IC configurations become cheap sums.
    cached_tiles = []
    for tile, trace in traces:
        exit_ref = trace["exit_ref"]
        exit_tensor = trace["exit_tensor"]
        along = _predecessor_trace(
            traces_by_grid, tile.along_predecessor, exit_ref
        )
        across = _predecessor_trace(
            traces_by_grid, tile.across_predecessor, exit_ref
        )
        operation_costs: dict[str, dict[str, tuple[int, int]]] = {}
        for operation_id in operation_ids:
            operation = view.operation(operation_id)
            endpoints = {"IC": [0, 0], "II": [0, 0]}
            for output_port, shape in enumerate(operation["output_shapes"]):
                ref = (operation_id, output_port)
                required = trace["required"].get(ref, [])
                if not required:
                    continue
                for strategy in ("IC", "II"):
                    cost = evaluate_salf_overlap(
                        strategy,
                        required_regions=required,
                        previous_along_regions=_regions_for_ref(along, ref),
                        previous_across_regions=_regions_for_ref(across, ref),
                        channels=_channels(shape),
                        bytes_per_element=bytes_act,
                    )
                    endpoints[strategy][0] += _conv_cost(
                        operation, cost.computed_regions
                    )
                    endpoints[strategy][1] += cost.internal_reuse_B
            operation_costs[operation_id] = {
                key: (int(values[0]), int(values[1]))
                for key, values in endpoints.items()
            }
        boundary_costs = {"IC": [0, 0], "II": [0, 0]}
        for key, entry in trace["boundary_inputs"].items():
            for strategy in ("IC", "II"):
                cost = evaluate_salf_overlap(
                    strategy,
                    required_regions=entry["regions"],
                    previous_along_regions=_boundary_regions(along, key),
                    previous_across_regions=_boundary_regions(across, key),
                    channels=_channels(entry["shape"]),
                    bytes_per_element=bytes_act,
                )
                boundary_costs[strategy][0] += cost.computed_input_B
                boundary_costs[strategy][1] += cost.internal_reuse_B
        cached_tiles.append(
            {
                "operation_costs": operation_costs,
                "boundary_costs": {
                    key: (int(values[0]), int(values[1]))
                    for key, values in boundary_costs.items()
                },
                "output_write_B": _region_bytes(
                    trace["required"].get(exit_ref, []),
                    exit_tensor["shape"],
                    bytes_act,
                ),
                "working_B": _tile_working_peak(
                    view, descriptor, trace, bytes_act=bytes_act
                ),
            }
        )

    ii_base_macs_all = sum(
        tile_cost["operation_costs"][operation_id]["II"][0]
        for tile_cost in cached_tiles
        for operation_id in operation_ids
    )
    rows = []
    for d_ic in range(len(policy_ids) + 1):
        policy, pattern = _policy_label(policy_ids, d_ic)
        effective_macs = 0
        ii_base_macs = ii_base_macs_all
        peak_working = 0
        lifetime = _persistent_reuse_lifetime_peak(
            view, descriptor, traces, d_ic=d_ic
        )
        peak_retained = int(lifetime["peak_persistent_retained_B"])
        entry_read_b = 0
        output_write_b = 0
        for tile_cost in cached_tiles:
            for operation_id in operation_ids:
                assigned = (
                    "IC"
                    if operation_id in policy_index
                    and policy_index[operation_id] < d_ic
                    else "II"
                )
                macs, _neighbor_reuse_b = tile_cost["operation_costs"][operation_id][assigned]
                effective_macs += macs

            # Boundary tensors cannot be regenerated inside the segment.  The
            # first policy-bearing operation determines whether across-track
            # input overlap is retained (II) or fetched again (IC).
            boundary_policy = "IC" if d_ic > 0 else "II"
            boundary_read, _boundary_neighbor_reuse_b = tile_cost["boundary_costs"][boundary_policy]
            entry_read_b += boundary_read
            output_write_b += tile_cost["output_write_B"]
            working = tile_cost["working_B"]
            peak_working = max(peak_working, working)
        peak_high = peak_working + peak_retained

        ema_b = entry_read_b + output_write_b
        recompute_macs = max(effective_macs - ii_base_macs, 0)
        admitted = assess_segment_buffer(peak_high, budget_b) is BufferDecision.FITS
        rows.append(
            {
                "configuration_id": (
                    f"{descriptor['candidate_id']}|T{descriptor['tile_h']}x"
                    f"{descriptor['tile_w']}|dIC{d_ic}"
                ),
                "candidate_id": descriptor["candidate_id"],
                "candidate_type": descriptor["candidate_type"],
                "analysis_granularity": "flat-operation",
                "profile_fingerprint": descriptor["profile_fingerprint"],
                "operation_ids": operation_ids,
                "operation_paths": descriptor["operation_paths"],
                "operation_count": len(operation_ids),
                "top_module_ids": descriptor["top_module_ids"],
                "tile_h": int(descriptor["tile_h"]),
                "tile_w": int(descriptor["tile_w"]),
                "tile_count": len(traces),
                "fm_buffer_kb": int(descriptor["fm_buffer_kb"]),
                "fm_buffer_B": budget_b,
                "overlap_policy": policy,
                "overlap_pattern": pattern,
                "d_ic": d_ic,
                "policy_operation_count": len(policy_ids),
                "policy_assignment": [
                    {
                        "operation_id": operation_id,
                        "strategy": "IC" if index < d_ic else "II",
                    }
                    for index, operation_id in enumerate(policy_ids)
                ],
                "activation_ema_B": ema_b,
                "boundary_input_read_B": entry_read_b,
                "boundary_output_write_B": output_write_b,
                "baseline_singleton_activation_ema_B": fallback_ema,
                "activation_ema_saving_B": fallback_ema - ema_b,
                "activation_ema_saving_ratio": (
                    (fallback_ema - ema_b) / fallback_ema if fallback_ema else 0.0
                ),
                "base_macs": ii_base_macs,
                "recompute_extra_macs": recompute_macs,
                "effective_macs": effective_macs,
                "peak_working_B": peak_working,
                "peak_strategy_reuse_B": peak_retained,
                "peak_persistent_retained_B": peak_retained,
                "peak_across_track_stripe_B": int(
                    lifetime["peak_across_track_stripe_B"]
                ),
                "peak_along_track_window_B": int(
                    lifetime["peak_along_track_window_B"]
                ),
                "persistent_peak_grid_x": int(lifetime["persistent_peak_grid_x"]),
                "retention_lifetime_contract_id": str(
                    lifetime["retention_lifetime_contract_id"]
                ),
                "B_peak_high_B": peak_high,
                "buffer_utilization": peak_high / budget_b,
                "status": "admitted" if admitted else "buffer-infeasible",
                "stage3_selectable": admitted,
                "resource_model": "flat-op-exact-dag-persistent-stripe-demand-v2",
                "scan_order": "vertical-track-y-then-x",
                "channel_split_storage": "view-only-parent-lifetime-extended",
                **boundary_policy_annotation(CONSERVATIVE_DRAM),
            }
        )
    return rows


def evaluate_flat_op_fallbacks(
    profile: dict[str, Any], descriptors: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Evaluate layer-wise FlatOp fallbacks with explicit full-tensor EMA."""

    view = FlatOpGraphView(profile)
    fingerprint = flat_op_profile_fingerprint(profile)
    rows = []
    for descriptor in descriptors:
        if descriptor["profile_fingerprint"] != fingerprint:
            raise ValueError("fallback/profile fingerprint mismatch")
        operation_id = str(descriptor["operation_ids"][0])
        operation = view.operation(operation_id)
        bytes_act = int(descriptor["bytes_act"])
        input_b = sum(
            _tensor_bytes(shape, bytes_act) for shape in operation["input_shapes"]
        )
        output_b = sum(
            _tensor_bytes(shape, bytes_act) for shape in operation["output_shapes"]
        )
        # A view-only split is metadata-only even as a singleton fallback. Its
        # consumers read channel slices of the producer allocation directly;
        # charging another read or write here would double count that boundary.
        if operation["op_type"] == "ChannelSplit" and bool(
            (operation.get("attributes") or {}).get("view_only")
        ):
            input_b = output_b = 0
        peak_b = 0
        if input_b or output_b:
            for output_port, output_shape in enumerate(operation["output_shapes"]):
                for tile in generate_tiles(
                    width=int(output_shape[3]),
                    height=int(output_shape[2]),
                    tile_width=int(descriptor["tile_w"]),
                    tile_height=int(descriptor["tile_h"]),
                    scan_order="vertical-track",
                ):
                    mapped_inputs = backward_input_regions(
                        operation, tile.region, output_port=output_port
                    )
                    tile_input_b = sum(
                        _region_bytes([region], shape, bytes_act)
                        for region, shape in zip(
                            mapped_inputs, operation["input_shapes"], strict=True
                        )
                    )
                    tile_output_b = _region_bytes(
                        [tile.region], output_shape, bytes_act
                    )
                    peak_b = max(peak_b, tile_input_b + tile_output_b)
        base_macs = sum(
            _conv_cost(
                operation,
                [
                    Region(
                        0,
                        int(shape[3]),
                        0,
                        int(shape[2]),
                    )
                ],
            )
            for shape in operation["output_shapes"]
        )
        rows.append(
            {
                "fallback_id": descriptor["fallback_id"],
                "operation_id": operation_id,
                "operation_path": operation["path"],
                "operation_type": operation["op_type"],
                "activation_ema_B": input_b + output_b,
                **boundary_policy_annotation(CONSERVATIVE_DRAM),
                "input_read_B": input_b,
                "output_write_B": output_b,
                "B_peak_high_B": peak_b,
                "base_macs": base_macs,
                "recompute_extra_macs": 0,
                "effective_macs": base_macs,
                "status": (
                    "admitted"
                    if assess_segment_buffer(peak_b, int(descriptor["fm_buffer_kb"]) * 1024) is BufferDecision.FITS
                    else "buffer-infeasible"
                ),
                "resource_model": (
                    "flat-op-singleton-tile-buffer-full-tensor-ema-v2"
                ),
            }
        )
    return rows


def evaluate_flat_op_stage2(
    profile: dict[str, Any],
    candidate_descriptors: list[dict[str, Any]],
    fallback_descriptors: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Evaluate all FlatOp candidates and return Stage-3-ready rows."""

    view = FlatOpGraphView(profile)
    fingerprint = flat_op_profile_fingerprint(profile)
    fallback_rows = evaluate_flat_op_fallbacks(profile, fallback_descriptors)
    fallback_ema = {
        str(row["operation_id"]): int(row["activation_ema_B"])
        for row in fallback_rows
    }
    configurations = []
    for descriptor in candidate_descriptors:
        if descriptor["profile_fingerprint"] != fingerprint:
            raise ValueError("candidate/profile fingerprint mismatch")
        configurations.extend(
            _evaluate_descriptor(view, descriptor, fallback_ema)
        )
    return {
        "configurations": configurations,
        "fallbacks": fallback_rows,
    }
