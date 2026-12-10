"""Endpoint-inclusive partition search over the recorded ResNet50 execution graph."""
import csv
import json
from pathlib import Path

from common.sweep_cache import write_json_atomic
from salf.run_state import tracked_run
from salf.stage1.segments import screen_segments
from segment_level.stage2.segment_resource_feasibility import BufferDecision, assess_segment_buffer


REFERENCE = Path(__file__).resolve().parent / "profiles" / "resnet50_224x224.json"
TILES = (1, 2, 4, 7, 8, 14, 16, 28, 32, 56, 112, 224)


def check_profile(profile, source):
    if profile != json.loads(REFERENCE.read_bytes()):
        raise ValueError("ResNet50 costs require the bundled folded 224x224 execution graph")


def select_partition(rows, count, capacity):
    """Use the research ordering: external bytes, effective MACs, peak bytes."""
    incoming = [[] for _ in range(count + 1)]
    for row in rows:
        if assess_segment_buffer(row["peak_B"], capacity) is BufferDecision.FITS:
            incoming[row["end"] + 1].append(row)
    paths = {0: ((0, 0, 0), [])}
    for end in range(1, count + 1):
        for row in incoming[end]:
            start = row["start"]
            if start not in paths:
                continue
            (traffic, macs, peak), prefix = paths[start]
            score = (traffic + row["read_B"] + row["write_B"], macs + row["macs"],
                     max(peak, row["peak_B"]))
            if end not in paths or score < paths[end][0]:
                paths[end] = score, prefix + [row]
    if count not in paths:
        raise ValueError("No complete ResNet50 partition fits this tile and Feature Map buffer")
    return paths[count][1]


@tracked_run
def analyze(profile, *, model_dir, tile, capacity_kib, out_dir):
    ids = [module["id"] for module in profile["modules"]]
    with (model_dir / "segment_costs.csv").open(newline="", encoding="utf-8") as stream:
        rows = []
        for record in csv.DictReader(stream):
            if int(record["tile"]) == tile:
                row = {key: int(value) for key, value in record.items() if key not in ("order", "add_policy")}
                row.update(order=record["order"], add_policy=record["add_policy"])
                rows.append(row)

    write_json_atomic(out_dir / "profile.json", profile)
    intervals = sorted({(r["start"], r["end"]) for r in rows})
    proposals = [(f"{ids[a]}..{ids[b]}", ids[a:b + 1]) for a, b in intervals]
    cuts = {tuple(cut["modules"]): cut for cut in screen_segments(profile, proposals, out_dir)}
    write_json_atomic(out_dir / "stage2.json", rows)
    selected = select_partition(rows, len(ids), capacity_kib * 1024)
    segments = [dict(row, modules=list(range(row["start"], row["end"] + 1))) for row in selected]
    write_json_atomic(out_dir / "stage3.json", segments)
    available = {"input@M0:0"}
    events = []
    for row in segments:
        cut = cuts[tuple(ids[i] for i in row["modules"])]
        if not available.issuperset(cut["inputs"]):
            raise ValueError(f"Unavailable ResNet50 boundary input for {cut['candidate_id']}")
        available.update(cut["outputs"])
        events.append(dict(segment=cut["candidate_id"], inputs=cut["inputs"], outputs=cut["outputs"],
                           read_B=row["read_B"], write_B=row["write_B"], reserved_B=row["peak_B"]))
    write_json_atomic(out_dir / "stage4.json", events)
    return {"summary": dict(model_family="resnet50", model_name="ResNet50", input_shape=profile["input_shape"],
                            tile_h=tile, tile_w=tile, fm_buffer_kib=capacity_kib, segments=segments,
                            stage4_activation_ema_B=sum(e["read_B"] + e["write_B"] for e in events),
                            stage4_peak_reserved_buffer_B=max(e["reserved_B"] for e in events))}


def run(args, source, model_dir, height, width, definition):
    if source:
        profile = json.loads(source.read_bytes())
        check_profile(profile, source)
    else:
        if (height, width) != (224, 224):
            raise ValueError("ResNet50 supports the recorded 224x224 profile")
        profile = json.loads(REFERENCE.read_bytes())
    if args.export_profile:
        write_json_atomic(args.export_profile, profile)
        return
    if args.tile_h != args.tile_w or args.tile_h not in TILES:
        raise ValueError(f"ResNet50 requires a recorded square tile with side in {TILES}")
    return analyze(profile, model_dir=model_dir, tile=args.tile_h, capacity_kib=args.fm_buffer_kib,
                   out_dir=args.out_dir)
