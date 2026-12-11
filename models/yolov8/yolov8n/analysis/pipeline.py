"""Module-granular SALF using operation lifetimes and materialized segment boundaries."""
import json

from common.sweep_cache import write_json_atomic
from models.yolov8.yolov8n.profiling.profile import build_yolov8n_salf_profile
from salf.flat_op.module_lifetime_alignment import load_or_build_lifetime_catalog
from salf.flat_op.yolov8n import build_yolov8n_flat_op_profile
from salf.run_state import tracked_run
from salf.stage1.module_screening import build_module_screening_report
from salf.stage1.segments import reject_stage1, screen_segments
from segment_level.stage2.segment_resource_feasibility import BufferDecision, assess_segment_buffer
from segment_level.stage2.yolo_module_segment_candidates import build_module_segment_candidates
from segment_level.stage3.core.performance_utils import execution_module_ids_from_stage2_row


class NoFeasiblePartition(ValueError):
    """The admitted options cannot cover every module."""


def policy_options(options, overlap_policy):
    if overlap_policy == "mixed":
        return options
    suffix = {"homo-ic": "|IC", "homo-ii": "|II"}[overlap_policy]
    return [row for row in options if row["configuration_id"].endswith((":standalone", suffix))]


def select_partition(options, module_count, capacity):
    """Minimum external bytes over admitted contiguous covers of the module order."""
    paths = {0: ((0, ()), [])}
    for end in range(1, module_count + 1):
        choices = []
        for row in options:
            start = row["modules"][0]
            if row["modules"][-1] != end - 1 or start not in paths:
                continue
            peak_bound = row["B_peak_high_B"] if "B_peak_high_B" in row else row["peak_B"]
            if assess_segment_buffer(peak_bound, capacity) is not BufferDecision.FITS:
                continue
            (traffic, ids), previous = paths[start]
            ema = row["ema_B"] if "ema_B" in row else row["read_B"] + row["write_B"]
            score = (traffic + ema,
                     tuple(sorted((*ids, row["configuration_id"]))))
            choices.append((score, previous + [row]))
        if choices:
            paths[end] = min(choices, key=lambda choice: choice[0])
    if module_count not in paths:
        raise NoFeasiblePartition("No complete YOLOv8n partition fits this tile and Feature Map buffer.")
    return paths[module_count][1]


@tracked_run
def run_yolov8n_pipeline(profile_json, *, tile_h, tile_w, fm_buffer_kb, out_dir, overlap_policy="mixed"):
    raw = json.loads(profile_json.read_bytes())
    screening = build_module_screening_report(raw, source=str(profile_json))
    write_json_atomic(out_dir / "module_screening.json", screening)
    support = {row["module_id"]: row for row in screening["modules"]}
    for row in support.values():
        if row["structural_support"] != "supported":
            reject_stage1(out_dir, "YOLOv8n", str(row["reason_codes"]), kind="unsupported", module=row["module_id"])

    profile = build_yolov8n_salf_profile(profile_json)
    write_json_atomic(out_dir / "profile.json", profile)
    flat = build_yolov8n_flat_op_profile(raw, source_path=str(profile_json))
    ops = {}
    for op in flat["operations"]:
        ops.setdefault(op["top_module_id"], []).append(op["id"])
    rejections = []
    groups = build_module_segment_candidates(profile_json, linear_mode="all", module_support=support,
                                              screening_rejections=rejections)
    spans = {tuple(execution_module_ids_from_stage2_row(group)): group["segment_id"] for group in groups}
    registered_spans = set(spans)
    for module in ops:
        spans.setdefault((module,), f"M{module}")
    proposals = [(name, [f"M{i}" for i in ids]) for ids, name in spans.items()]
    cuts = screen_segments(profile, proposals, out_dir, rejections=rejections)
    by_operations = {}
    for ids, name in spans.items():
        if ids != tuple(range(ids[0], ids[-1] + 1)):
            raise ValueError(f"Unsupported noncontiguous execution group {name}")
        by_operations[tuple(op for i in ids for op in ops[i])] = (name, ids)
    catalog, _ = load_or_build_lifetime_catalog(
        profile_json, flat, required_spans={s for s in by_operations if len(s) > 1},
        tile_h=tile_h, tile_w=tile_w, bytes_act=1, maximum_operations=20, cache_root=None)
    options = []
    for row in catalog["stage2_configurations"] + catalog["stage2_fallbacks"]:
        if "operation_ids" in row:
            span = tuple(row["operation_ids"])
            read, write = row["boundary_input_read_B"], row["boundary_output_write_B"]
            ic = row["d_ic"]
            ii = row["policy_operation_count"] - ic
        else:
            span = (row["operation_id"],)
            if span not in by_operations:
                continue
            read, write = row["input_read_B"], row["output_write_B"]
            ic = ii = 0
        if read + write != row["activation_ema_B"]:
            raise ValueError("Operation traffic disagrees with segment boundaries")
        name, ids = by_operations[span]
        cost = dict(modules=list(ids), d_ic=ic, d_ii=ii, read_B=read,
                    write_B=write, B_peak_high_B=row["B_peak_high_B"], peak_B=row["B_peak_high_B"])
        # The research catalog admits one standalone alternative per module.
        # Detect also has a registered terminal group with its own policies.
        if len(ids) == 1 and ic == 0:
            standalone = f"M{ids[0]}"
            options.append(dict(cost, candidate_id=name, configuration_id=f"{standalone}:standalone"))
        if ids in registered_spans:
            policy = f"HYBRID-dIC{ic}" if ic and ii else "IC" if ic else "II"
            options.append(dict(cost, candidate_id=name,
                                configuration_id=f"{name}|T{tile_h}x{tile_w}|{policy}"))
    options = policy_options(options, overlap_policy)
    write_json_atomic(out_dir / "stage2.json", options)
    selected = select_partition(options, len(ops), fm_buffer_kb * 1024)
    write_json_atomic(out_dir / "stage3.json", selected)

    # Between segments, all externally consumed outputs are committed to DRAM.
    # Complete one reservation and release it before starting the next segment.
    boundaries = {cut["candidate_id"]: cut for cut in cuts}
    available = set()
    events = []
    for row in selected:
        cut = boundaries[row["candidate_id"]]
        if any(t.startswith("M") and t not in available for t in cut["inputs"]):
            raise ValueError(f"Unavailable boundary tensor for {row['candidate_id']}")
        events.append(dict(segment=cut["candidate_id"], inputs=cut["inputs"], outputs=cut["outputs"],
                           read_B=row["read_B"], write_B=row["write_B"], reserved_B=row["B_peak_high_B"]))
        available.update(cut["outputs"])
    write_json_atomic(out_dir / "stage4.json", events)
    return {"summary": dict(model_name="YOLOv8n", model_family="yolov8n",
                            overlap_policy=overlap_policy, memory_schedule="serial-segments-materialized-boundaries-v1",
                            input_shape=profile["input_shape"], tile_h=tile_h, tile_w=tile_w,
                            fm_buffer_kib=fm_buffer_kb, segments=selected,
                            stage4_activation_ema_B=sum(e["read_B"] + e["write_B"] for e in events),
                            stage4_peak_reserved_buffer_B=max(e["reserved_B"] for e in events))}
