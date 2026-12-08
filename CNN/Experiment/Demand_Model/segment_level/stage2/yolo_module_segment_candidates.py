import argparse
import json
import sys
from collections import Counter
from pathlib import Path


DEMAND_MODEL_DIR = Path(__file__).resolve().parents[2]
MODEL_LEVEL_DIR = DEMAND_MODEL_DIR / "model_level"
for import_dir in (DEMAND_MODEL_DIR, MODEL_LEVEL_DIR):
    if str(import_dir) not in sys.path:
        sys.path.insert(0, str(import_dir))

from common.feasibility_utils import is_downsample, main_input_spatial, main_output_spatial
from common.module_graph_utils import module_label, module_list, module_type, spatial_list_text, spatial_text, unique_spatials
from common.table_utils import print_aligned_table, write_csv_rows
from common.yolo_profile_utils import (
    EXPERIMENT_DIR,
    detect_raw_head_shapes,
    infer_sources,
    json_files,
    load_json,
    shape_items,
    top_level_modules,
)
from stage1.yolo_pair_structure_candidates import build_pair_structure_candidates


DEFAULT_PROFILE_JSON = (
    EXPERIMENT_DIR / "Model_Layer_Profile" / "forward_ok" / "yolov8n_1920_1080_ceil_fused.json"
)


CSV_FIELDS = [
    "file",
    "segment_id",
    "segment_type",
    "topology",
    "modules",
    "execution_modules",
    "candidate_contract_id",
    "boundary_input_tensors",
    "boundary_output_tensors",
    "module_types",
    "module_count",
    "entry_sources",
    "exit_consumers",
    "internal_edges",
    "boundary_before",
    "boundary_after",
    "input_spatial",
    "output_spatial",
    "contains_concat",
    "contains_upsample",
    "contains_sppf",
    "contains_detect",
    "contains_fanout",
    "contains_fanin",
    "contains_spatial_remap",
    "next_stage",
    "reason",
]


def _module_types(module_ids: list[int], module_items: dict[int, dict]) -> list[str]:
    return [module_type(module_items[module_id]) for module_id in module_ids]


def _bool_text(value: bool) -> str:
    return "yes" if value else "no"


def _segment_topology(module_ids: list[int]) -> str:
    return "->".join(module_label(module_id) for module_id in module_ids)


def _internal_edges(module_ids: list[int], sources: dict[int, list[int]]) -> list[tuple[int, int]]:
    segment_set = set(module_ids)
    edges = []
    for dst_id in module_ids:
        for src_id in sources.get(dst_id, []):
            if src_id in segment_set:
                edges.append((src_id, dst_id))
    return edges


def _edge_text(edges: list[tuple[int, int]]) -> str:
    return ",".join(f"{module_label(src)}->{module_label(dst)}" for src, dst in edges) or "-"


def _entry_sources(module_ids: list[int], sources: dict[int, list[int]]) -> list[int]:
    segment_set = set(module_ids)
    out = []
    for module_id in module_ids:
        for src_id in sources.get(module_id, []):
            if src_id not in segment_set and src_id not in out:
                out.append(src_id)
    return out


def _exit_consumers(module_ids: list[int], consumers: dict[int, list[int]]) -> list[int]:
    segment_set = set(module_ids)
    out = []
    for module_id in module_ids:
        for consumer_id in consumers.get(module_id, []):
            if consumer_id not in segment_set and consumer_id not in out:
                out.append(consumer_id)
    return out


def _boundary_before(module_ids: list[int], sources: dict[int, list[int]], module_items: dict[int, dict]) -> str:
    entries = _entry_sources(module_ids, sources)
    if not entries:
        return "model-input"
    labels = []
    for src_id in entries:
        labels.append(f"{module_label(src_id)}:{module_type(module_items[src_id])}")
    return ",".join(labels)


def _boundary_after(module_ids: list[int], consumers: dict[int, list[int]], module_items: dict[int, dict]) -> str:
    exits = _exit_consumers(module_ids, consumers)
    if not exits:
        return "model-output"
    labels = []
    for dst_id in exits:
        labels.append(f"{module_label(dst_id)}:{module_type(module_items[dst_id])}")
    return ",".join(labels)


def _contains_spatial_remap(module_ids: list[int], module_items: dict[int, dict]) -> bool:
    return any(
        main_input_spatial(module_items[module_id], shape_items)
        != main_output_spatial(module_items[module_id], shape_items)
        for module_id in module_ids
    )


def _common_row_fields(
    json_name: str,
    segment_id: str,
    segment_type: str,
    topology: str,
    module_ids: list[int],
    module_items: dict[int, dict],
    sources: dict[int, list[int]],
    consumers: dict[int, list[int]],
    next_stage: str,
    reason: str,
) -> dict:
    types = _module_types(module_ids, module_items)
    entries = _entry_sources(module_ids, sources)
    exits = _exit_consumers(module_ids, consumers)
    input_spatial = main_input_spatial(module_items[module_ids[0]], shape_items)
    output_spatial = main_output_spatial(module_items[module_ids[-1]], shape_items)

    return {
        "file": json_name,
        "segment_id": segment_id,
        "segment_type": segment_type,
        "topology": topology,
        "modules": module_list(module_ids),
        "module_types": "->".join(types),
        "module_count": len(module_ids),
        "entry_sources": module_list(entries),
        "exit_consumers": module_list(exits),
        "internal_edges": _edge_text(_internal_edges(module_ids, sources)),
        "boundary_before": _boundary_before(module_ids, sources, module_items),
        "boundary_after": _boundary_after(module_ids, consumers, module_items),
        "input_spatial": spatial_text(input_spatial),
        "output_spatial": spatial_text(output_spatial),
        "contains_concat": _bool_text("Concat" in types),
        "contains_upsample": _bool_text("Upsample" in types),
        "contains_sppf": _bool_text("SPPF" in types),
        "contains_detect": _bool_text("Detect" in types),
        "contains_fanout": _bool_text(any(len(consumers.get(module_id, [])) > 1 for module_id in module_ids)),
        "contains_fanin": _bool_text(any(len(sources.get(module_id, [])) > 1 for module_id in module_ids)),
        "contains_spatial_remap": _bool_text(_contains_spatial_remap(module_ids, module_items)),
        "next_stage": next_stage,
        "reason": reason,
    }


def _simple_edge_map(json_path: Path, module_support: dict[str, dict] | None = None) -> dict[tuple[int, int], str]:
    rows = build_pair_structure_candidates(
        json_path,
        include_same_type=True,
        include_boundaries=True,
        module_support=module_support,
    )
    out = {}
    for row in rows:
        src_id = int(row["src_module"][1:])
        dst_id = int(row["dst_module"][1:])
        out[(src_id, dst_id)] = row["structural_class"]
    return out


def _maximal_simple_chains(simple_edges: set[tuple[int, int]]) -> list[list[int]]:
    out_edges = {src_id: dst_id for src_id, dst_id in simple_edges}
    in_edges = {dst_id: src_id for src_id, dst_id in simple_edges}
    starts = sorted(src_id for src_id, _ in simple_edges if src_id not in in_edges)

    chains = []
    for start in starts:
        chain = [start]
        current = start
        while current in out_edges:
            current = out_edges[current]
            chain.append(current)
        if len(chain) >= 2:
            chains.append(chain)
    return chains


def _linear_segments_from_chains(chains: list[list[int]], mode: str) -> list[list[int]]:
    if mode == "maximal":
        return chains

    segments = []
    for chain in chains:
        if mode == "pairs":
            for idx in range(len(chain) - 1):
                segments.append(chain[idx : idx + 2])
        elif mode == "all":
            for start in range(len(chain)):
                for end in range(start + 2, len(chain) + 1):
                    segments.append(chain[start:end])
        else:
            raise ValueError(f"Unsupported linear mode: {mode}")
    return segments


def _build_linear_segment_rows(
    json_name: str,
    json_path: Path,
    module_items: dict[int, dict],
    sources: dict[int, list[int]],
    consumers: dict[int, list[int]],
    linear_mode: str,
    start_index: int,
    module_support: dict[str, dict] | None = None,
) -> tuple[list[dict], int]:
    edge_classes = _simple_edge_map(json_path, module_support=module_support)
    simple_edges = {edge for edge, structural_class in edge_classes.items() if structural_class == "simple-candidate"}
    chains = _maximal_simple_chains(simple_edges)
    segments = _linear_segments_from_chains(chains, linear_mode)

    rows = []
    index = start_index
    for module_ids in segments:
        types = _module_types(module_ids, module_items)
        if "SPPF" in types:
            segment_type = "linear-simple-sppf"
            reason = "simple-candidate chain including high-cost SPPF composite module"
        else:
            segment_type = "linear-simple"
            reason = "connected only by Stage 1 simple-candidate edges"

        rows.append(
            _common_row_fields(
                json_name=json_name,
                segment_id=f"L{index}",
                segment_type=segment_type,
                topology=_segment_topology(module_ids),
                module_ids=module_ids,
                module_items=module_items,
                sources=sources,
                consumers=consumers,
                next_stage="segment-resource",
                reason=reason,
            )
        )
        index += 1
    return rows, index


def _source_roles(concat_id: int, source_ids: list[int], module_items: dict[int, dict]) -> tuple[int | None, int | None]:
    immediate = [source_id for source_id in source_ids if source_id == concat_id - 1]
    main_source = immediate[0] if immediate else (max(source_ids) if source_ids else None)
    lateral_candidates = [source_id for source_id in source_ids if source_id != main_source]
    lateral_source = min(lateral_candidates) if lateral_candidates else None

    if main_source is not None and module_type(module_items[main_source]) not in {"Upsample", "Conv"}:
        upsample_sources = [source_id for source_id in source_ids if module_type(module_items[source_id]) == "Upsample"]
        conv_sources = [source_id for source_id in source_ids if module_type(module_items[source_id]) == "Conv"]
        if upsample_sources:
            main_source = upsample_sources[0]
        elif conv_sources:
            main_source = conv_sources[0]
        lateral_candidates = [source_id for source_id in source_ids if source_id != main_source]
        lateral_source = min(lateral_candidates) if lateral_candidates else None

    return main_source, lateral_source


def _neck_pattern(source_ids: list[int], module_items: dict[int, dict]) -> tuple[str, str]:
    if any(module_type(module_items[source_id]) == "Upsample" for source_id in source_ids):
        return "neck-branch-upsample", "multi-source neck branch with Upsample->Concat->C2f"
    if any(is_downsample(module_items[source_id], shape_items) for source_id in source_ids):
        return "neck-branch-downsample", "multi-source neck branch with downsample source->Concat->C2f"
    return "neck-branch", "multi-source neck branch with Concat->C2f"


def _build_neck_branch_rows(
    json_name: str,
    module_items: dict[int, dict],
    sources: dict[int, list[int]],
    consumers: dict[int, list[int]],
    start_index: int,
) -> tuple[list[dict], int]:
    rows = []
    index = start_index

    for concat_id, concat_item in sorted(module_items.items()):
        if module_type(concat_item) != "Concat":
            continue

        source_ids = sources.get(concat_id, [])
        consumer_ids = consumers.get(concat_id, [])
        if len(source_ids) < 2 or len(consumer_ids) != 1:
            continue

        consumer_id = consumer_ids[0]
        if module_type(module_items[consumer_id]) != "C2f":
            continue

        main_source, lateral_source = _source_roles(concat_id, source_ids, module_items)
        ordered_sources = []
        for source_id in (main_source, lateral_source):
            if source_id is not None and source_id not in ordered_sources:
                ordered_sources.append(source_id)
        for source_id in source_ids:
            if source_id not in ordered_sources:
                ordered_sources.append(source_id)

        module_ids = [*ordered_sources, concat_id, consumer_id]
        segment_type, reason = _neck_pattern(source_ids, module_items)
        topology = f"{'+'.join(module_label(source_id) for source_id in ordered_sources)}->{module_label(concat_id)}->{module_label(consumer_id)}"

        rows.append(
            _common_row_fields(
                json_name=json_name,
                segment_id=f"N{index}",
                segment_type=segment_type,
                topology=topology,
                module_ids=module_ids,
                module_items=module_items,
                sources=sources,
                consumers=consumers,
                next_stage="branch-resource",
                reason=reason,
            )
        )
        index += 1

    return rows, index



def _build_partial_neck_rows(json_path, neck_rows, module_items, sources,
                             consumers, screening_rejections):
    """Enumerate both module-complete pairs of each registered neck template.

    External producers are tensor inputs, never executable members of the pair.
    A separate operation-graph check prevents multi-output or disconnected pairs.
    """
    from salf.flat_op.yolov8n import build_yolov8n_flat_op_profile
    from salf.flat_op.profile import FlatOpGraphView
    from salf.flat_op.stage1 import assess_operation_group

    flat = build_yolov8n_flat_op_profile(load_json(json_path), source_path=str(json_path))
    view = FlatOpGraphView(flat)
    rows = []
    seen = set()
    for parent in neck_rows:
        parts = parent['topology'].split('->')
        main = int(parts[0].split('+')[0][1:])
        concat, consumer = (int(part[1:]) for part in parts[1:])
        for suffix, members in [('prefix', [main, concat]), ('suffix', [concat, consumer])]:
            key = tuple(members)
            if key in seen:
                continue
            seen.add(key)
            operation_ids = [op['id'] for op in flat['operations']
                             if int(op['top_module_id']) in members]
            assessment = assess_operation_group(view, operation_ids)
            if not assessment['supported']:
                if screening_rejections is not None:
                    screening_rejections.append(dict(
                        segment_id=parent['segment_id'] + '-' + suffix,
                        execution_modules=module_list(members),
                        reason_codes=[assessment['reason_code']]))
                continue
            row = _common_row_fields(
                json_name=json_path.name, segment_id=parent['segment_id'] + '-' + suffix,
                segment_type='neck-branch-partial', topology=_segment_topology(members),
                module_ids=members, module_items=module_items, sources=sources,
                consumers=consumers, next_stage='partial-neck-resource',
                reason='module-complete partial neck; operation graph verified')
            row.update(execution_modules=module_list(members),
                       candidate_contract_id='module-partial-neck-v1',
                       boundary_input_tensors=json.dumps(assessment['entry_tensors'], sort_keys=True),
                       boundary_output_tensors=json.dumps(assessment['exit_tensors'], sort_keys=True))
            rows.append(row)
    return rows


def _build_terminal_head_rows(
    json_name: str,
    dump: dict,
    module_items: dict[int, dict],
    sources: dict[int, list[int]],
    consumers: dict[int, list[int]],
    start_index: int,
) -> tuple[list[dict], int]:
    rows = []
    index = start_index

    for head_id, head_item in sorted(module_items.items()):
        if module_type(head_item) != "Detect":
            continue

        source_ids = sources.get(head_id, [])
        if not source_ids:
            continue

        topology = f"{'+'.join(module_label(source_id) for source_id in source_ids)}->{module_label(head_id)}"
        row = _common_row_fields(
            json_name=json_name,
            segment_id=f"H{index}",
            segment_type="terminal-head",
            topology=topology,
            module_ids=[head_id],
            module_items=module_items,
            sources=sources,
            consumers=consumers,
            next_stage="terminal-head-resource",
            reason=(
                "Detect convolution branches produce raw multi-scale head tensors; "
                "pre-NMS decoding and NMS are outside the SALF terminal boundary"
            ),
        )
        row["entry_sources"] = module_list(source_ids)
        row["internal_edges"] = _edge_text((source_id, head_id) for source_id in source_ids)
        row["input_spatial"] = spatial_list_text(unique_spatials(shape_items(head_item.get("input_shape"))))
        raw_shapes = detect_raw_head_shapes(dump, head_id)
        row["output_spatial"] = " + ".join(
            f"{shape[3]}x{shape[2]}x{shape[1]}" for shape in raw_shapes
        ) or "-"
        row["boundary_after"] = "raw-detect-head-tensors"
        row["contains_fanin"] = _bool_text(len(source_ids) > 1)
        rows.append(row)
        index += 1

    return rows, index


def build_module_segment_candidates(
    json_path: str | Path,
    linear_mode: str = "maximal",
    include_linear: bool = True,
    include_neck_branches: bool = True,
    include_terminal_heads: bool = True,
    module_support: dict[str, dict] | None = None,
    screening_rejections: list[dict] | None = None,
) -> list[dict]:
    json_path = Path(json_path)
    dump = load_json(json_path)
    modules = top_level_modules(dump)
    module_items = {int(item["index"]): item for item in modules}
    sources, consumers = infer_sources(modules)

    rows = []
    if include_linear:
        linear_rows, _ = _build_linear_segment_rows(
            json_name=json_path.name,
            json_path=json_path,
            module_items=module_items,
            sources=sources,
            consumers=consumers,
            linear_mode=linear_mode,
            start_index=0,
            module_support=module_support,
        )
        rows.extend(linear_rows)

    if include_neck_branches:
        neck_rows, _ = _build_neck_branch_rows(
            json_name=json_path.name,
            module_items=module_items,
            sources=sources,
            consumers=consumers,
            start_index=0,
        )
        rows.extend(neck_rows)
        rows.extend(_build_partial_neck_rows(
            json_path, neck_rows, module_items, sources, consumers, screening_rejections))

    if include_terminal_heads:
        head_rows, _ = _build_terminal_head_rows(
            json_name=json_path.name,
            dump=dump,
            module_items=module_items,
            sources=sources,
            consumers=consumers,
            start_index=0,
        )
        rows.extend(head_rows)

    if module_support is not None:
        # Specialized recognizers bypass the linear edge classifier. Apply the
        # same module contract to every generated unit, including terminal heads.
        accepted = []
        for row in rows:
            labels = [label.strip() for label in row['modules'].split(',') if label.strip()]
            rejected = [label for label in labels
                        if module_support.get(label, {}).get('structural_support') != 'supported']
            if rejected:
                if screening_rejections is not None:
                    screening_rejections.append({
                        'segment_id': row['segment_id'], 'segment_type': row['segment_type'],
                        'modules': row['modules'], 'unsupported_modules': rejected,
                        'reason_codes': {
                            label: module_support.get(label, {}).get(
                                'reason_codes', ['missing-module-support']) for label in rejected
                        },
                    })
            else:
                accepted.append(row)
        rows = accepted
    return rows


def write_csv(path: str | Path, rows: list[dict]):
    write_csv_rows(path, rows, CSV_FIELDS)


def print_summary(rows: list[dict]):
    type_counts = Counter(row["segment_type"] for row in rows)
    next_stage_counts = Counter(row["next_stage"] for row in rows)

    print(f"Rows: {len(rows)}")
    if type_counts:
        print("Segment types: " + ", ".join(f"{key}={value}" for key, value in sorted(type_counts.items())))
    if next_stage_counts:
        print("Next stages: " + ", ".join(f"{key}={value}" for key, value in sorted(next_stage_counts.items())))


def print_table(rows: list[dict], include_file: bool):
    fields = [
        "segment_id",
        "segment_type",
        "topology",
        "module_types",
        "entry_sources",
        "exit_consumers",
        "input_spatial",
        "output_spatial",
        "next_stage",
        "reason",
    ]
    if include_file:
        fields = ["file", *fields]

    headers = {
        "file": "file",
        "segment_id": "Segment",
        "segment_type": "Type",
        "topology": "Topology",
        "module_types": "Module types",
        "entry_sources": "Entries",
        "exit_consumers": "Exits",
        "input_spatial": "Input WH",
        "output_spatial": "Output WH",
        "next_stage": "Next stage",
        "reason": "Reason",
    }
    print_aligned_table(rows, fields, headers)


def main():
    parser = argparse.ArgumentParser(
        description="Enumerate YOLO module-level candidate fusion segments from Stage 1 structural analysis."
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=str(DEFAULT_PROFILE_JSON),
        help="JSON file or directory of JSON dumps. Default: 1920x1080 YOLOv8n JSON",
    )
    parser.add_argument(
        "--linear-mode",
        choices=("maximal", "pairs", "all"),
        default="maximal",
        help="How to emit linear simple-candidate chains.",
    )
    parser.add_argument("--no-linear", action="store_true", help="Skip linear simple-candidate segments.")
    parser.add_argument("--no-neck", action="store_true", help="Skip neck branch Concat segments.")
    parser.add_argument("--no-terminal-heads", action="store_true", help="Skip terminal-producing Detect head segments.")
    parser.add_argument("--csv", default=None, help="Optional output CSV path.")
    args = parser.parse_args()

    json_paths = json_files(Path(args.path))
    rows = []
    for json_path in json_paths:
        rows.extend(
            build_module_segment_candidates(
                json_path,
                linear_mode=args.linear_mode,
                include_linear=not args.no_linear,
                include_neck_branches=not args.no_neck,
                include_terminal_heads=not args.no_terminal_heads,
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
