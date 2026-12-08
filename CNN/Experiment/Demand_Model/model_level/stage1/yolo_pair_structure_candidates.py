import argparse
import sys
from collections import Counter
from pathlib import Path


MODEL_LEVEL_DIR = Path(__file__).resolve().parents[1]
DEMAND_MODEL_DIR = Path(__file__).resolve().parents[2]
for import_dir in (MODEL_LEVEL_DIR, DEMAND_MODEL_DIR):
    if str(import_dir) not in sys.path:
        sys.path.insert(0, str(import_dir))

from common.module_graph_utils import (
    iter_edges,
    module_label,
    module_list,
    module_type,
    spatial_list_text,
    unique_spatials,
)
from common.table_utils import print_aligned_table, write_csv_rows
from common.yolo_profile_utils import (
    DEFAULT_PROFILE_DIR,
    infer_sources,
    json_files,
    load_json,
    shape_items,
    top_level_modules,
)


TERMINAL_BOUNDARY_TYPES = {"Detect"}
TERMINAL_PRODUCER_TYPES = {"Detect"}
SEGMENT_LEVEL_TYPES = {"Concat", "Upsample"}


# ======= Graph edge / structural checks ======= #


def _spatials(item: dict, key: str) -> list[tuple[int, int]]:
    return unique_spatials(shape_items(item.get(key)))


def _spatial_list_text(item: dict, key: str) -> str:
    return spatial_list_text(_spatials(item, key))


def _edge_spatial_traceable(src_item: dict, dst_item: dict) -> bool:
    src_outputs = set(_spatials(src_item, "output_shape"))
    dst_inputs = set(_spatials(dst_item, "input_shape"))
    if not src_outputs or not dst_inputs:
        return False
    return bool(src_outputs & dst_inputs)


def classify_structural_edge(
    src_id: int,
    dst_id: int,
    module_items: dict[int, dict],
    sources: dict[int, list[int]],
    consumers: dict[int, list[int]],
    module_support: dict[str, dict] | None = None,
) -> tuple[str, str, str, list[str]]:
    src_item = module_items[src_id]
    dst_item = module_items[dst_id]
    src_type = module_type(src_item)
    dst_type = module_type(dst_item)

    reasons = []

    if module_support is not None:
        for role, module_id in (("src", src_id), ("dst", dst_id)):
            support = module_support.get(f"M{module_id}")
            if support is None:
                reasons.append(f"{role}_M{module_id}_missing_module_support")
            elif support.get("structural_support") != "supported":
                codes = ",".join(support.get("reason_codes", [])) or "unsupported"
                reasons.append(f"{role}_M{module_id}_unsupported_module:{codes}")
        if reasons:
            return "structural-boundary", "structural-boundary", "-", reasons

    source_terminal = False
    destination_terminal_producer = False
    if src_type in TERMINAL_BOUNDARY_TYPES:
        source_terminal = True
        reasons.append(f"src_{src_type}_terminal_output")
    if dst_type in TERMINAL_PRODUCER_TYPES:
        destination_terminal_producer = True
        reasons.append(f"dst_{dst_type}_terminal_producer")

    if len(consumers.get(src_id, [])) != 1:
        reasons.append(f"src_fanout={len(consumers.get(src_id, []))}")
    if len(sources.get(dst_id, [])) != 1:
        reasons.append(f"dst_fanin={len(sources.get(dst_id, []))}")

    if src_type in SEGMENT_LEVEL_TYPES:
        reasons.append(f"src_{src_type}")
    if dst_type in SEGMENT_LEVEL_TYPES:
        reasons.append(f"dst_{dst_type}")

    if not _edge_spatial_traceable(src_item, dst_item):
        reasons.append("edge_spatial_mismatch")

    if source_terminal:
        return "terminal-boundary", "terminal-boundary", "-", reasons
    if "edge_spatial_mismatch" in reasons:
        return "structural-boundary", "structural-boundary", "-", reasons
    if destination_terminal_producer:
        return "conditional-candidate", "terminal-producing-candidate", "terminal-head-resource", reasons
    if reasons:
        return "conditional-candidate", "conditional-candidate", "segment-level", reasons
    return "simple-candidate", "simple-candidate", "pair-resource", reasons


def build_pair_structure_candidates(
    json_path: str | Path,
    include_same_type: bool = False,
    include_boundaries: bool = False,
    module_support: dict[str, dict] | None = None,
) -> list[dict]:
    json_path = Path(json_path)
    dump = load_json(json_path)
    modules = top_level_modules(dump)
    module_items = {int(item["index"]): item for item in modules}
    sources, consumers = infer_sources(modules)

    rows = []
    for src_id, dst_id in iter_edges(module_items, sources):
        src_item = module_items[src_id]
        dst_item = module_items[dst_id]
        src_type = module_type(src_item)
        dst_type = module_type(dst_item)
        if src_type == dst_type and not include_same_type:
            continue

        structural_class, structural_status, next_stage, reasons = classify_structural_edge(
            src_id,
            dst_id,
            module_items,
            sources,
            consumers,
            module_support=module_support,
        )

        row = {
            "file": json_path.name,
            "edge": f"{module_label(src_id)}->{module_label(dst_id)}",
            "src_module": module_label(src_id),
            "dst_module": module_label(dst_id),
            "src_type": src_type,
            "dst_type": dst_type,
            "pair_type": f"{src_type}->{dst_type}",
            "src_fanout": len(consumers.get(src_id, [])),
            "dst_fanin": len(sources.get(dst_id, [])),
            "src_consumers": module_list(consumers.get(src_id, [])),
            "dst_sources": module_list(sources.get(dst_id, [])),
            "src_output_spatial": _spatial_list_text(src_item, "output_shape"),
            "dst_input_spatial": _spatial_list_text(dst_item, "input_shape"),
            "structural_class": structural_class,
            "structural_status": structural_status,
            "next_stage": next_stage,
            "reason": ";".join(reasons) or "-",
        }

        if not include_boundaries and structural_class in {"terminal-boundary", "structural-boundary"}:
            continue
        rows.append(row)

    return rows


# ======= Output helpers ======= #


CSV_FIELDS = [
    "file",
    "edge",
    "src_module",
    "dst_module",
    "src_type",
    "dst_type",
    "pair_type",
    "src_fanout",
    "dst_fanin",
    "src_consumers",
    "dst_sources",
    "src_output_spatial",
    "dst_input_spatial",
    "structural_class",
    "structural_status",
    "next_stage",
    "reason",
]


def write_csv(path: str | Path, rows: list[dict]):
    write_csv_rows(path, rows, CSV_FIELDS)


def print_summary(rows: list[dict]):
    class_counts = Counter(row["structural_class"] for row in rows)
    status_counts = Counter(row["structural_status"] for row in rows)
    pair_counts = Counter(row["pair_type"] for row in rows)

    print(f"Rows: {len(rows)}")
    if class_counts:
        print("Structural classes: " + ", ".join(f"{key}={value}" for key, value in sorted(class_counts.items())))
    if status_counts:
        print("Structural statuses: " + ", ".join(f"{key}={value}" for key, value in sorted(status_counts.items())))
    if pair_counts:
        print("Pair types: " + ", ".join(f"{key}={value}" for key, value in sorted(pair_counts.items())))


def print_table(rows: list[dict], include_file: bool):
    fields = [
        "edge",
        "pair_type",
        "structural_class",
        "structural_status",
        "src_fanout",
        "dst_fanin",
        "src_output_spatial",
        "dst_input_spatial",
        "next_stage",
        "reason",
    ]
    if include_file:
        fields = ["file", *fields]

    headers = {
        "file": "file",
        "edge": "Edge",
        "pair_type": "Pair type",
        "structural_class": "Class",
        "structural_status": "Structural status",
        "src_fanout": "Fanout",
        "dst_fanin": "Fanin",
        "src_output_spatial": "Src out",
        "dst_input_spatial": "Dst in",
        "next_stage": "Next stage",
        "reason": "Reason",
    }

    print_aligned_table(rows, fields, headers, right_align={"src_fanout", "dst_fanin"})


# ======= CLI entrypoint ======= #


def main():
    parser = argparse.ArgumentParser(
        description="Traverse YOLO module graph edges and list structure-level pair fusion candidates."
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=str(DEFAULT_PROFILE_DIR),
        help="JSON file or directory of JSON dumps. Default: Model_Layer_Profile/forward_ok",
    )
    parser.add_argument("--include-same-type", action="store_true", help="Include same-type adjacent module pairs.")
    parser.add_argument(
        "--include-boundaries",
        action="store_true",
        help="Also print terminal and structural boundary pairs.",
    )
    parser.add_argument("--csv", default=None, help="Optional output CSV path.")
    args = parser.parse_args()

    json_paths = json_files(Path(args.path))
    rows = []
    for json_path in json_paths:
        rows.extend(
            build_pair_structure_candidates(
                json_path,
                include_same_type=args.include_same_type,
                include_boundaries=args.include_boundaries,
            )
        )

    print_summary(rows)
    print()
    print_table(rows, include_file=len(json_paths) > 1)

    if args.csv:
        write_csv(args.csv, rows)
        print(f"\nWrote CSV: {args.csv}")


if __name__ == "__main__":
    main()
