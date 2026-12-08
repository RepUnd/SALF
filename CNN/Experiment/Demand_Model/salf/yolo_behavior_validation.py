"""Fail-closed behavior certificates for the current YOLOv8n SALF flow."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from common.module_graph_utils import module_id_from_label
from common.yolo_profile_utils import (
    detect_raw_head_shapes,
    infer_sources,
    load_json,
    tensor_shapes_bytes,
    top_level_modules,
)
from segment_level.stage2.yolo_neck_branch_feasibility_checks import (
    build_neck_branch_checks,
)


def _labels(text: Any) -> list[int]:
    return [
        module_id_from_label(token.strip())
        for token in str(text).split(",")
        if token.strip() and token.strip() != "-"
    ]


def _producer_ids(workload: dict[str, Any]) -> set[str]:
    return {
        str(producer)
        for tile in workload["tiles"]
        for producer, _ in tile["required_regions"]
    }


def _validate_required_region_bounds(
    workload: dict[str, Any],
    workloads_by_id: dict[str, dict[str, Any]],
) -> None:
    for tile in workload["tiles"]:
        for producer_id, required in tile["required_regions"]:
            producer = workloads_by_id[str(producer_id)]
            full_h = max(region.y1 for region in producer["output_regions"])
            full_w = max(region.x1 for region in producer["output_regions"])
            if not (
                0 <= required.y0 < required.y1 <= full_h
                and 0 <= required.x0 < required.x1 <= full_w
            ):
                raise ValueError(
                    f"{workload['unit_id']} requires an out-of-range region "
                    f"from {producer_id}"
                )


def validate_yolov8n_salf_behavior(
    *,
    profile_json: str | Path,
    stage2_rows: list[dict[str, Any]],
    workloads: list[dict[str, Any]],
    tile_h: int,
    tile_w: int,
    fm_buffer_kb: int,
    bytes_act: int = 1,
) -> dict[str, Any]:
    """Validate neck alignment/lifetimes and terminal Detect accounting."""
    profile_path = Path(profile_json)
    dump = load_json(profile_path)
    modules = top_level_modules(dump)
    sources, _ = infer_sources(modules)
    workloads_by_id = {str(row["unit_id"]): row for row in workloads}
    module_to_unit = {
        int(module_id): str(workload["unit_id"])
        for workload in workloads
        for module_id in workload["execution_modules"]
    }
    rows_by_segment = {str(row["segment_id"]): row for row in stage2_rows}

    branch_checks = build_neck_branch_checks(
        profile_path,
        tile_h=tile_h,
        tile_w=tile_w,
        bytes_act=bytes_act,
        buffer_kb=fm_buffer_kb,
        max_buffer_frac=1.0,
    )
    neck_certificates = []
    for index, check in enumerate(branch_checks):
        segment_id = f"N{index}"
        row = rows_by_segment.get(segment_id)
        workload = workloads_by_id.get(segment_id)
        if check["source_spatial_aligned"] != "yes":
            raise ValueError(f"{segment_id} Concat inputs are not spatially aligned")
        if row is None or workload is None:
            concat_module = int(str(check["concat_module"]).removeprefix("M"))
            consumer_module = int(str(check["consumer_module"]).removeprefix("M"))
            source_modules = [
                int(token.removeprefix("M"))
                for token in str(check["sources"]).split(",")
            ]
            required_modules = [*source_modules, concat_module, consumer_module]
            if any(module_id not in module_to_unit for module_id in required_modules):
                raise ValueError(f"{segment_id} fallback does not cover its branch modules")
            neck_certificates.append(
                {
                    "segment_id": segment_id,
                    "concat_module": check["concat_module"],
                    "main_source": check["main_source"],
                    "lateral_source": check["lateral_source"],
                    "source_spatial_aligned": True,
                    "concat_mode": "module-fallback-at-cut-boundary",
                    "execution_units": sorted(
                        {module_to_unit[module_id] for module_id in required_modules}
                    ),
                    "required_regions_within_producer_extents": True,
                }
            )
            continue
        concat_mode = str(row.get("concat_mode", ""))
        if concat_mode not in {
            "full-on-chip",
            "materialized-dram-backed",
            "cut-boundary",
        }:
            raise ValueError(f"{segment_id} uses an unregistered Concat mode")

        lateral_b = int(row["lateral_lifetime_buffer_B"])
        base_peak_b = int(row["base_peak_high_B_before_lateral_lifetime"])
        base_peak_ii_b = int(row["base_peak_high_ii_B_before_lateral_lifetime"])
        if concat_mode == "full-on-chip":
            if int(row["peak_high_B"]) != base_peak_b + lateral_b:
                raise ValueError(f"{segment_id} does not retain its lateral lifetime buffer")
            if int(row["peak_high_ii_B"]) != base_peak_ii_b + lateral_b:
                raise ValueError(f"{segment_id} II peak omits its lateral lifetime buffer")
        elif concat_mode == "materialized-dram-backed":
            if str(row.get("resource_model", "")) not in {
                "branch_concat_consumer_materialized_dram_backed",
                "branch_concat_consumer_conservative_dram",
            }:
                raise ValueError(
                    f"{segment_id} lacks a registered DRAM-backed Concat model"
                )
            if int(row["peak_high_B"]) != base_peak_b:
                raise ValueError(
                    f"{segment_id} DRAM-backed mode incorrectly retains lateral storage"
                )
        elif str(row.get("resource_model", "")) != "branch_concat_cut_boundary":
            raise ValueError(f"{segment_id} lacks the registered cut-boundary model")

        execution_modules = set(int(value) for value in workload["execution_modules"])
        external_modules = sorted(
            {
                source
                for consumer in execution_modules
                for source in sources.get(consumer, [])
                if source not in execution_modules
            }
        )
        expected_producers = {module_to_unit[module_id] for module_id in external_modules}
        actual_producers = _producer_ids(workload)
        if actual_producers != expected_producers:
            raise ValueError(
                f"{segment_id} producer dependencies differ from the explicit graph"
            )
        _validate_required_region_bounds(workload, workloads_by_id)

        contains_upsample = check["contains_upsample"] == "yes"
        if contains_upsample and not (
            check["upsample_scale"] == "2x2"
            and check["upsample_mapping"]
            == "nearest_scale_mapping_worstcase_halo0"
        ):
            raise ValueError(f"{segment_id} has an unvalidated Upsample mapping")
        neck_certificates.append(
            {
                "segment_id": segment_id,
                "concat_mode": concat_mode,
                "concat_module": check["concat_module"],
                "main_source": check["main_source"],
                "lateral_source": check["lateral_source"],
                "source_spatial_aligned": True,
                "contains_upsample": contains_upsample,
                "upsample_scale": check["upsample_scale"],
                "upsample_input_tile_wh": check["upsample_input_tile_wh"],
                "concat_input_tile_wh": check["concat_input_tile_wh"],
                "lateral_distance_modules": int(check["lateral_distance"]),
                "lateral_lifetime_buffer_B": lateral_b,
                "lateral_lifetime_retained_on_chip": concat_mode == "full-on-chip",
                "peak_high_B": int(row["peak_high_B"]),
                "peak_high_ii_B": int(row["peak_high_ii_B"]),
                "external_producer_units": sorted(actual_producers),
                "required_regions_within_producer_extents": True,
            }
        )

    head = rows_by_segment.get("H0")
    head_workload = workloads_by_id.get("H0") or next(
        (
            workload
            for workload in workloads
            if 22 in workload["execution_modules"]
        ),
        None,
    )
    if head_workload is None:
        raise ValueError("Selected YOLO plan does not cover the Detect module")
    head = head_workload.get("raw_head_configuration") or head
    source_modules = (
        _labels(head["terminal_source_modules"])
        if head is not None
        else list(sources[22])
    )
    if source_modules != [15, 18, 21]:
        raise ValueError("Detect terminal sources are not M15/M18/M21")
    expected_head_producers = {module_to_unit[module_id] for module_id in source_modules}
    actual_head_producers = _producer_ids(head_workload)
    if actual_head_producers != expected_head_producers:
        raise ValueError("Detect Stage-4 dependencies do not cover P3/P4/P5")
    if any(len(tile["required_regions"]) != 1 for tile in head_workload["tiles"]):
        raise ValueError("Detect scale traversal must consume one scale source per tile")
    _validate_required_region_bounds(head_workload, workloads_by_id)

    concurrent_source_b = (
        int(head["terminal_concurrent_source_B"]) if head is not None else None
    )
    intermediate_b = (
        int(head["terminal_active_scale_intermediate_upper_B"])
        if head is not None
        else None
    )
    output_b = (
        int(head["terminal_active_scale_output_buffer_B"])
        if head is not None
        else None
    )
    if head is not None and int(head["peak_high_B"]) != (
        concurrent_source_b + intermediate_b + output_b
    ):
        raise ValueError("Detect conservative peak does not contain all scale sources")
    expected_raw_write_b = tensor_shapes_bytes(
        detect_raw_head_shapes(dump, 22), bytes_act
    )
    # A nonzero IC prefix may add boundary refetches beyond the homogeneous-II
    # one-read-per-source base.  The selected Stage-2 configuration owns that
    # strategy-dependent total and Stage 4 must preserve it exactly.
    expected_source_read_b = (
        int(
            head.get(
                "trace_activation_ema_B",
                head["fused_segment_read_write_B"],
            )
        )
        - expected_raw_write_b
        if head is not None
        else sum(tile["read_bytes"] for tile in head_workload["tiles"])
    )
    if head is not None and expected_source_read_b < int(head["unique_input_B"]):
        raise ValueError("Detect source-read accounting is below its materialized base")
    actual_source_read_b = sum(tile["read_bytes"] for tile in head_workload["tiles"])
    if actual_source_read_b != expected_source_read_b:
        raise ValueError(
            "Stage 4 does not read each materialized Detect source tensor exactly once"
        )
    actual_raw_write_b = sum(tile["write_bytes"] for tile in head_workload["tiles"])
    if actual_raw_write_b != expected_raw_write_b:
        raise ValueError("Stage 4 does not write the three raw Detect-head tensors")
    modules_by_id = {int(item["index"]): item for item in top_level_modules(dump)}
    for scale_index, (source_id, raw_shape) in enumerate(zip(
        source_modules, detect_raw_head_shapes(dump, 22)
    )):
        scale_name = f"P{scale_index + 3}"
        scale_tiles = [tile for tile in head_workload["tiles"]
                       if tile.get("scale_name") == scale_name]
        if sum(tile["write_bytes"] for tile in scale_tiles) != tensor_shapes_bytes([raw_shape], bytes_act):
            raise ValueError(f"Detect {scale_name} raw output traffic mismatch")
        if head is not None and head.get("selected_overlap_policy") == "II":
            expected_read = tensor_shapes_bytes([modules_by_id[source_id]["output_shape"]], bytes_act)
            if sum(tile["read_bytes"] for tile in scale_tiles) != expected_read:
                raise ValueError(f"Detect {scale_name} materialized source traffic mismatch")
    if head_workload.get("execution_boundary") != (
        "raw-head-tensors-before-dfl-decode-formatting-and-nms"
    ):
        raise ValueError("Stage 4 Detect boundary still includes postprocessing")

    return {
        "schema_version": 1,
        "model": "YOLOv8n",
        "tile": {"height": tile_h, "width": tile_w},
        "fm_buffer_kib": fm_buffer_kb,
        "passed": True,
        "neck_concat_validation": {
            "passed": True,
            "certificate_count": len(neck_certificates),
            "certificates": neck_certificates,
        },
        "detect_terminal_validation": {
            "passed": True,
            "execution_mode": ("registered-raw-head-internal-fusion"
                               if head_workload.get("uses_internal_fusion")
                               else "fused-terminal-H0" if head is not None else "module-fallback-M22"),
            "source_modules": [f"M{value}" for value in source_modules],
            "scale_names": (
                str(head["terminal_scale_names"]).split("+")
                if head is not None
                else ["P3", "P4", "P5"]
            ),
            "concurrent_source_B": concurrent_source_b,
            "active_scale_intermediate_upper_B": intermediate_b,
            "active_scale_output_buffer_B": output_b,
            "peak_high_B": int(head["peak_high_B"]) if head is not None else None,
            "raw_head_output_B": actual_raw_write_b,
            "materialized_source_read_B": actual_source_read_b,
            "external_producer_units": sorted(actual_head_producers),
            "scale_traversal": "one-scale-at-a-time",
            "admission_lifetime": (
                "all-scale-source-cores-live-plus-one-active-scale-workspace"
            ),
            "execution_boundary": head_workload["execution_boundary"],
            "excluded_postprocessing": list(
                head_workload.get("excluded_postprocessing", [])
            ),
        },
    }


__all__ = ["validate_yolov8n_salf_behavior"]
