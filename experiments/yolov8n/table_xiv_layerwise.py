"""Reproduce the Table XIV writeback plateau and equal-budget layer-wise comparisons."""
from collections import defaultdict
from functools import lru_cache
import json
from math import prod

from sweep import ROOT, analyze_point, experiment_directory, write_json
from common.spatial_regions import Region
from salf.flat_op.mappings import backward_input_regions
from salf.flat_op.yolov8n import build_yolov8n_flat_op_profile

BUDGET = 1024 * 1024
# Research sweep in bytes, including 37.5 KiB and 62.5 KiB.
WRITEBACK_BUDGETS = (16384, 24576, 32768, 38400, 49152, 64000, 65536, 131072,
                     262144, 524288, 786432, BUDGET, 1572864, 2097152, 4194304, 16777216)
ACCUMULATOR = 25 * 1024
PROFILE = ROOT / "models/yolov8/yolov8n/profiles/yolov8n_640_640_fused.json"


def aligned(size):
    return ((size + 31) // 32) * 32


def tile_cost(op, th, tw):
    _, channels, height, width = op["output_shapes"][0]
    input_channels = [shape[1] for shape in op["input_shapes"]]
    convolution = op["op_type"] in ("ConvAct", "Conv2d")
    if convolution and aligned(th * tw * channels * 4) > ACCUMULATOR:
        return None
    previous = None
    previous_work = traffic = peak = count = 0
    for y in range(0, height, th):
        for x in range(0, width, tw):
            region = Region(x, min(x + tw, width), y, min(y + th, height))
            inputs = backward_input_regions(op, region)
            sizes = [r.area * c for r, c in zip(inputs, input_channels)]
            overlap = []
            if previous is not None:
                for current, older, channels_in in zip(inputs, previous, input_channels):
                    shared = current.intersection(older)
                    overlap.append(shared.area * channels_in if shared else 0)
            output = region.area * channels
            work = sum(map(aligned, sizes)) + aligned(output)
            # The carry allocation between adjacent tiles overlaps each tile's workspace.
            peak = max(peak, max(work, previous_work) + sum(map(aligned, overlap)))
            if peak > WRITEBACK_BUDGETS[-1]:
                return None
            traffic += sum(sizes) - sum(overlap) + output
            previous, previous_work = inputs, work
            count += 1
    acc = aligned(th * tw * channels * 4) if convolution else 0
    return (traffic, peak, acc, count, -th * tw, -tw, -th)


def tile_candidates(op):
    height, width = op["output_shapes"][0][-2:]
    candidates = {(h, width) for h in range(1, height + 1)}
    candidates.update((height, w) for w in range(1, width + 1))
    candidates.update((min(s, height), min(s, width)) for s in (8, 16, 20, 24, 28, 32, 64, 128))
    choices = (tile_cost(op, h, w) for h, w in candidates)
    return sorted(row for row in choices if row is not None)


def choose_tile(candidates, budget):
    best = next((row for row in candidates if row[1] <= budget), None)
    if best is None:
        return None
    traffic, peak, acc, count, _, neg_w, neg_h = best
    return dict(tile_h=-neg_h, tile_w=-neg_w, workspace_B=peak, accumulator_B=acc,
                tile_count=count, writeback_ema_B=traffic)


def writeback_sweep(graph):
    candidates = {op["id"]: tile_candidates(op) for op in graph["operations"]
                  if op["op_type"] != "ChannelSplit"}
    sweep = {}
    for budget in WRITEBACK_BUDGETS:
        choices = {key: choose_tile(rows, budget) for key, rows in candidates.items()}
        missing = [key for key, choice in choices.items() if choice is None]
        traffic = None if missing else sum(choice["writeback_ema_B"] for choice in choices.values())
        sweep[budget] = dict(budget_B=budget, writeback_ema_B=traffic,
                             missing_operations=missing, operations=choices)
    return sweep


def layer_schedule(graph, choices):
    edges = {(e["target"], e["target_input"]): e["source"] for e in graph["dependencies"]}
    outputs = {e["operation"] for e in graph["model_outputs"]}
    roots, uses, operations = {}, defaultdict(list), []
    for op in graph["operations"]:
        key = op["id"]
        if op["op_type"] == "ChannelSplit":
            roots[key] = roots[edges[key, 0]]
            continue
        roots[key] = key
        choice = choices[key]
        size = prod(op["output_shapes"][0])
        reads = []
        for port, shape in enumerate(op["input_shapes"]):
            source = "image" if key == "O000" and port == 0 else roots[edges[key, port]]
            reads.append((source, prod(shape)))
            uses[source].append(len(operations))
        if size + sum(b for _, b in reads) != choice["writeback_ema_B"]:
            raise ValueError(f"Whole-output baseline requires one external read per input at {key}")
        operations.append(dict(op=key, size=size, reads=reads, **choice))
    return operations, uses, outputs


def retention_plan(operations, uses, outputs):
    sizes = {op["op"]: op["size"] for op in operations}

    @lru_cache(maxsize=None)
    def best(index, live):
        if index == len(operations):
            return 0, ()
        op = operations[index]
        key = op["op"]
        peak = op["workspace_B"] + sum(sizes[k] for k in live)
        if peak > BUDGET:
            return float("inf"), ()
        after = tuple(k for k in live if uses[k][-1] > index)
        read = sum(b for k, b in op["reads"] if k not in live)
        cost, plan = best(index + 1, after)
        choices = [(cost + read + sizes[key], plan)]
        if key not in outputs and uses[key] and peak + sizes[key] <= BUDGET:
            cost, plan = best(index + 1, after + (key,))
            choices.append((cost + read, (key,) + plan))
        return min(choices)

    cost, kept = best(0, ())
    live = set()
    for index, op in enumerate(operations):
        key = op["op"]
        read = sum(b for k, b in op["reads"] if k not in live)
        if key in kept:
            live.add(key)
        peak = op["workspace_B"] + sum(sizes[k] for k in live)
        if peak > BUDGET:
            raise ValueError(f"Retention replay exceeded capacity at {key}")
        op.update(retain_output=key in kept, peak_B=peak, external_read_B=read,
                  external_write_B=0 if key in kept else sizes[key])
        live = {k for k in live if uses[k][-1] > index}
    if sum(op["external_read_B"] + op["external_write_B"] for op in operations) != cost:
        raise ValueError("Retention replay and dynamic programming disagree")
    return cost


def main():
    root = experiment_directory("table_xiv_layerwise")
    graph = build_yolov8n_flat_op_profile(json.loads(PROFILE.read_bytes()))
    sweep = writeback_sweep(graph)
    target = sweep[BUDGET]["writeback_ema_B"]
    if target is None:
        raise ValueError("No complete layer-wise schedule at 1 MiB")
    plateau = next(b for b in WRITEBACK_BUDGETS if sweep[b]["writeback_ema_B"] == target)
    previous = max((b for b in WRITEBACK_BUDGETS if b < plateau), default=None)
    operations, uses, outputs = layer_schedule(graph, sweep[BUDGET]["operations"])
    retained = retention_plan(operations, uses, outputs)
    writeback = sum(op["writeback_ema_B"] for op in operations)
    salf = analyze_point(dict(resolution="640x640", buffer_kib=1024), 20, "mixed", root / "salf_t20")
    ema = salf["ema_B_per_frame"]
    report = dict(budget_B=BUDGET, accumulator_budget_B=ACCUMULATOR, salf_B=ema,
                  writeback_B=writeback, retention_B=retained,
                  writeback_lowest_tested_budget_B=plateau, preceding_tested_budget_B=previous,
                  preceding_writeback_ema_B=sweep[previous]["writeback_ema_B"] if previous else None,
                  reduction_vs_writeback_percent=100 * (1 - ema / writeback),
                  reduction_vs_retention_percent=100 * (1 - ema / retained))
    write_json(root / "writeback_sweep.json", list(sweep.values()))
    write_json(root / "operations.json", operations)
    write_json(root / "summary.json", report)
    print(report)
    if (plateau, previous, report["preceding_writeback_ema_B"]) != (38400, 32768, 55686400):
        raise SystemExit("Computed writeback plateau differs from the thesis sweep.")
    if (ema, writeback, retained) != (7752320, 55571200, 22611200):
        raise SystemExit("Computed equal-budget comparison differs from Table XIV.")


if __name__ == "__main__":
    main()
