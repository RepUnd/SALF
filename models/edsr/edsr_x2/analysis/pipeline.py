"""Fixed-tile EDSR x2 module partition search and analytical row replay."""
import csv
import gzip
from collections import defaultdict
import json
from functools import lru_cache
from pathlib import Path

from models.edsr.edsr_x2.analysis.row_schedule import evaluate, graph
from common.sweep_cache import write_json_atomic
from models.edsr.edsr_x2.profiling.profile import build_edsr_x2_salf_profile
from segment_level.stage2.segment_resource_feasibility import BufferDecision, evaluate_segment_strategies
from salf.stage1.segments import contiguous_segments, reject_stage1, screen_segments
from salf.run_state import tracked_run


def cost(row):
    return row["fm_ema_bytes"], row["macs"], row["fm_peak_bytes"]


def select_segments(height, width, tile, budget, model_dir, candidates):
    catalog = defaultdict(list)
    registered = []
    if (height, width) == (1080, 1920):
        with gzip.open(model_dir / "reference_costs.csv.gz", "rt", newline="") as stream:
            for row in csv.DictReader(stream):
                if int(row["tile"]) == tile:
                    candidate = {k: int(v) for k, v in row.items()}
                    catalog[candidate["start"], candidate["end"]].append(candidate)
        registered = [r for r in json.loads((model_dir / "registered_full_ic.json").read_bytes())
                      if r["tile"] == tile]

    def admitted(rows):
        assessments = evaluate_segment_strategies(
            rows, capacity_bytes=budget, peak_field="fm_peak_bytes", traffic_field="fm_ema_bytes"
        )
        return (item.strategy for item in assessments if item.decision is BufferDecision.FITS)

    @lru_cache(maxsize=None)
    def best_interval(start, end):
        # Equal-length intervals wholly inside the residual body share costs.
        if 2 < start <= end <= 17:
            row = best_interval(2, 2 + end - start)
            return dict(row, start=start, end=end) if row else None
        rows = catalog.get((start, end))
        if not rows:
            nodes, _ = graph(height, width, start, end)
            count = sum(node["kind"] == "conv" for node in nodes)
            rows = (evaluate(height, width, tile, depth, start, end, False)
                    for depth in range(count + 1))
        return min(admitted(rows), key=cost, default=None)

    starts_by_end = defaultdict(list)
    for candidate in candidates:
        members = candidate["modules"]
        starts_by_end[int(members[-1][1:])].append(int(members[0][1:]))
    whole = None
    if 1 in starts_by_end[21]:
        row = best_interval(1, 21)
        alternatives = list(admitted(registered))
        if row is not None:
            alternatives.insert(0, row)
        whole = min(alternatives, key=cost, default=None)
    # Any cut writes and rereads at least one LR64-equivalent tensor in
    # addition to the mandatory LR RGB input and HR RGB output.
    if whole and whole["fm_ema_bytes"] < height * width * (3 + 12 + 2 * 64):
        return [whole]

    paths = {0: ((0, 0, 0), [])}
    for end in range(1, 22):
        options = []
        for start in starts_by_end[end]:
            if start - 1 not in paths:
                continue
            row = whole if (start, end) == (1, 21) else best_interval(start, end)
            if row:
                (traffic, macs, peak), path = paths[start - 1]
                rdwr, work, reserve = cost(row)
                options.append(((traffic + rdwr, macs + work, max(peak, reserve)), [*path, row]))
        if options:
            paths[end] = min(options, key=lambda option: option[0])
    if 21 not in paths:
        raise ValueError("No complete EDSR x2 partition fits this tile and Feature Map buffer.")
    return paths[21][1]


class UnsupportedEDSRGraph(ValueError):
    pass


def check_edsr_profile(profile):
    shape = profile.get("input_shape")
    if not isinstance(shape, list) or len(shape) != 4:
        raise ValueError("Expected an EDSR x2 profile with NCHW input_shape.")
    height, width = shape[-2:]
    if not all(type(v) is int and v > 0 for v in (height, width)):
        raise ValueError("EDSR input dimensions must be positive integers.")
    expected = build_edsr_x2_salf_profile(input_height=height, input_width=width)
    if any(profile.get(k) != expected[k] for k in
           ("schema_version", "model_family", "modules", "dependencies", "input_shape",
            "output_shape", "activation_precision_bits")):
        raise UnsupportedEDSRGraph("Expected the supported INT8 EDSR x2 graph (16 blocks, 64 features, RGB).")
    return height, width


@tracked_run
def run_edsr(profile, *, tile_h, tile_w, fm_buffer_kb, model_dir, out_dir):
    try:
        height, width = check_edsr_profile(profile)
    except UnsupportedEDSRGraph as exc:
        reject_stage1(out_dir, "EDSR-x2", str(exc), kind="unsupported")
    members = [m["id"] for m in profile["modules"][1:-1]]  # Fold the MeanShift endpoints.
    candidates = screen_segments(profile, contiguous_segments(members), out_dir)
    selected = select_segments(height, width, tile_w, fm_buffer_kb * 1024, model_dir, candidates)
    segments = []
    available = {"rgb"}
    for candidate in selected:
        if candidate.get("construction") == "registered-full-IC-v2.3":
            row = candidate
        else:
            row = evaluate(height, width, tile_w, candidate["d_ic"], candidate["start"],
                           candidate["end"], detail=False)
            if cost(row) != cost(candidate):
                raise ValueError("EDSR selected segment disagrees with analytical replay.")
        if not set(row["input_reads"]) <= available:
            raise ValueError("EDSR segment reads an unavailable boundary tensor.")
        available.update(row["output_writes"])
        if sum(row["input_reads"].values()) + sum(row["output_writes"].values()) != candidate["fm_ema_bytes"]:
            raise ValueError("EDSR segment traffic disagrees with its boundary tensors.")
        segments.append(dict(modules=row["modules"], d_ic=row["d_ic"], d_ii=row["d_ii"],
                             read_B=sum(row["input_reads"].values()), write_B=sum(row["output_writes"].values()),
                             peak_B=row["fm_peak_bytes"], construction=row.get("construction", "module-row-partition")))
    summary = dict(model_name="EDSR-x2", model_family="edsr_x2", tile_h=tile_h, tile_w=tile_w,
                   fm_buffer_kib=fm_buffer_kb, input_shape=profile["input_shape"], segments=segments,
                   stage4_activation_ema_B=sum(s["read_B"] + s["write_B"] for s in segments),
                   stage4_peak_reserved_buffer_B=max(s["peak_B"] for s in segments))
    write_json_atomic(out_dir / "profile.json", profile)
    return {"summary": summary}
