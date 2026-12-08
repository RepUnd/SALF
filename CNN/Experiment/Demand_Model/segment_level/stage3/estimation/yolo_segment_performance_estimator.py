import argparse
import math
import sys
from pathlib import Path


DEMAND_MODEL_DIR = Path(__file__).resolve().parents[3]
MODEL_LEVEL_DIR = DEMAND_MODEL_DIR / "model_level"
SEGMENT_LEVEL_DIR = DEMAND_MODEL_DIR / "segment_level"
for import_dir in (DEMAND_MODEL_DIR, MODEL_LEVEL_DIR, SEGMENT_LEVEL_DIR):
    if str(import_dir) not in sys.path:
        sys.path.insert(0, str(import_dir))

from common.table_utils import print_aligned_table, write_csv_rows
from common.yolo_profile_utils import EXPERIMENT_DIR
from stage2.yolo_segment_resource_feasibility import (
    CONCAT_MODES,
    DEFAULT_CONCAT_MODE,
    build_segment_resource_feasibility,
)
from stage3.core.performance_utils import (
    build_baseline_module_rows,
    build_fused_segment_rows,
    build_mixed_execution_plan,
    compare_baseline_vs_fusion,
    load_hardware_config,
    module_demands_by_id,
    read_csv_rows,
    select_non_overlapping_stage2_segments,
    summarize_execution_plan,
)


DEFAULT_PROFILE_JSON = (
    EXPERIMENT_DIR / "Model_Layer_Profile" / "forward_ok" / "yolov8n_1920_1080_ceil_fused.json"
)
DEFAULT_HARDWARE_CONFIG = (
    Path(__file__).resolve().parents[1] / "configs" / "hardware_config_template.json"
)

SELECTION_POLICIES = ("recommended-only", "recommended+conditional", "all-non-boundary", "all")

SUMMARY_FIELDS = [
    "case_type",
    "execution_units",
    "macs",
    "dram_bytes",
    "latency_ms",
    "fps",
    "target_fps",
    "real_time_pass",
    "bottleneck",
    "compute_bound_units",
    "memory_bound_units",
]

COMPARISON_FIELDS = [
    "selection_policy",
    "hardware_config",
    "baseline_latency_ms",
    "fusion_latency_ms",
    "speedup",
    "latency_reduction_ratio",
    "baseline_dram_bytes",
    "fusion_dram_bytes",
    "dram_reduction_ratio",
    "baseline_fps",
    "fusion_fps",
    "target_fps",
    "baseline_real_time_pass",
    "fusion_real_time_pass",
    "baseline_bottleneck",
    "fusion_bottleneck",
    "baseline_execution_units",
    "fusion_execution_units",
]

PLAN_FIELDS = [
    "case_type",
    "unit_id",
    "unit_type",
    "source",
    "execution_modules",
    "modules",
    "stage2_status",
    "stage2_segment_type",
    "overlap_policy",
    "overlap_pattern",
    "d_ic",
    "recompute_extra_macs",
    "trace_compute_cycles",
    "cycle_model",
    "macs",
    "dram_bytes",
    "latency_ms",
    "compute_time_ms",
    "memory_time_ms",
    "bottleneck",
    "dram_model",
]

SELECTED_SEGMENT_FIELDS = [
    "segment_id",
    "segment_type",
    "topology",
    "modules",
    "execution_modules",
    "concat_mode",
    "main_source",
    "lateral_source",
    "status",
    "tile_recommendation",
    "peak_high_ii_budget_ratio",
    "ii_reuse_buffer_B",
    "fused_segment_read_write_B",
]


def _fmt_float(value, digits: int = 6) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isinf(number):
        return "inf"
    return f"{number:.{digits}f}"


def _fmt_int(value) -> str:
    try:
        return str(int(value))
    except (TypeError, ValueError):
        return str(value)


def _format_summary(row: dict) -> dict:
    return {
        "case_type": row.get("case_type", ""),
        "execution_units": _fmt_int(row.get("execution_units", "")),
        "macs": _fmt_int(row.get("macs", "")),
        "dram_bytes": _fmt_int(row.get("dram_bytes", "")),
        "latency_ms": _fmt_float(row.get("latency_ms", ""), digits=3),
        "fps": _fmt_float(row.get("fps", ""), digits=3),
        "target_fps": _fmt_float(row.get("target_fps", ""), digits=3),
        "real_time_pass": row.get("real_time_pass", ""),
        "bottleneck": row.get("bottleneck", ""),
        "compute_bound_units": _fmt_int(row.get("compute_bound_units", "")),
        "memory_bound_units": _fmt_int(row.get("memory_bound_units", "")),
    }


def _format_comparison(row: dict, selection_policy: str, hw_name: str) -> dict:
    out = {
        "selection_policy": selection_policy,
        "hardware_config": hw_name,
    }
    out.update(
        {
            "baseline_latency_ms": _fmt_float(row.get("baseline_latency_ms", ""), digits=3),
            "fusion_latency_ms": _fmt_float(row.get("fusion_latency_ms", ""), digits=3),
            "speedup": _fmt_float(row.get("speedup", ""), digits=4),
            "latency_reduction_ratio": _fmt_float(row.get("latency_reduction_ratio", ""), digits=6),
            "baseline_dram_bytes": _fmt_int(row.get("baseline_dram_bytes", "")),
            "fusion_dram_bytes": _fmt_int(row.get("fusion_dram_bytes", "")),
            "dram_reduction_ratio": _fmt_float(row.get("dram_reduction_ratio", ""), digits=6),
            "baseline_fps": _fmt_float(row.get("baseline_fps", ""), digits=3),
            "fusion_fps": _fmt_float(row.get("fusion_fps", ""), digits=3),
            "target_fps": _fmt_float(row.get("target_fps", ""), digits=3),
            "baseline_real_time_pass": row.get("baseline_real_time_pass", ""),
            "fusion_real_time_pass": row.get("fusion_real_time_pass", ""),
            "baseline_bottleneck": row.get("baseline_bottleneck", ""),
            "fusion_bottleneck": row.get("fusion_bottleneck", ""),
            "baseline_execution_units": _fmt_int(row.get("baseline_execution_units", "")),
            "fusion_execution_units": _fmt_int(row.get("fusion_execution_units", "")),
        }
    )
    return out


def _format_plan_row(row: dict) -> dict:
    return {
        "case_type": row.get("case_type", ""),
        "unit_id": row.get("unit_id", ""),
        "unit_type": row.get("unit_type", ""),
        "source": row.get("source", ""),
        "execution_modules": row.get("execution_modules", ""),
        "modules": row.get("modules", ""),
        "stage2_status": row.get("stage2_status", ""),
        "stage2_segment_type": row.get("stage2_segment_type", ""),
        "overlap_policy": row.get("overlap_policy", "-"),
        "overlap_pattern": row.get("overlap_pattern", "-"),
        "d_ic": row.get("d_ic", "-"),
        "recompute_extra_macs": _fmt_int(row.get("recompute_extra_macs", 0)),
        "trace_compute_cycles": _fmt_int(row.get("trace_compute_cycles", 0)),
        "cycle_model": row.get("cycle_model", "-"),
        "macs": _fmt_int(row.get("macs", "")),
        "dram_bytes": _fmt_int(row.get("dram_bytes", "")),
        "latency_ms": _fmt_float(row.get("latency_ms", ""), digits=4),
        "compute_time_ms": _fmt_float(row.get("compute_time_ms", ""), digits=4),
        "memory_time_ms": _fmt_float(row.get("memory_time_ms", ""), digits=4),
        "bottleneck": row.get("bottleneck", ""),
        "dram_model": row.get("dram_model", ""),
    }


def _selected_segment_rows(stage2_rows: list[dict], fused_rows: list[dict]) -> list[dict]:
    by_id = {row.get("segment_id"): row for row in stage2_rows}
    out = []
    for fused_row in fused_rows:
        stage2_row = by_id.get(fused_row.get("unit_id", ""), {})
        out.append(
            {
                "segment_id": fused_row.get("unit_id", ""),
                "segment_type": stage2_row.get("segment_type", ""),
                "topology": stage2_row.get("topology", ""),
                "modules": stage2_row.get("modules", ""),
                "execution_modules": fused_row.get("execution_modules", ""),
                "concat_mode": stage2_row.get("concat_mode", "-"),
                "main_source": stage2_row.get("main_source", "-"),
                "lateral_source": stage2_row.get("lateral_source", "-"),
                "status": stage2_row.get("status", ""),
                "tile_recommendation": stage2_row.get("tile_recommendation", ""),
                "peak_high_ii_budget_ratio": stage2_row.get("peak_high_ii_budget_ratio", ""),
                "ii_reuse_buffer_B": stage2_row.get("ii_reuse_buffer_B", ""),
                "fused_segment_read_write_B": stage2_row.get("fused_segment_read_write_B", "-"),
            }
        )
    return out


def _load_or_build_stage2_rows(args) -> tuple[list[dict], str]:
    if args.stage2_csv:
        return read_csv_rows(args.stage2_csv), str(args.stage2_csv)

    rows = build_segment_resource_feasibility(
        args.profile_json,
        tile_h=args.tile_h,
        tile_w=args.tile_w,
        bytes_act=args.bytes_act,
        fm_buffer_kb=args.fm_buffer_kb,
        linear_mode=args.linear_mode,
        concat_mode=args.concat_mode,
    )
    return rows, "built_from_profile"


def print_hardware_summary(hw):
    print(f"Hardware config: {hw.name}")
    print(
        "Compute rate: "
        f"{hw.compute_rate_macs_per_s / 1_000_000_000:.3f} GMAC/s, "
        f"memory rate: {hw.memory_rate_Bps / 1_000_000_000:.3f} GB/s, "
        f"target FPS: {hw.target_fps:.3f}"
    )


def print_selected_segments(rows: list[dict]):
    print("Selected Stage 2 segments:")
    if not rows:
        print("(none)")
        return

    fields = [
        "segment_id",
        "segment_type",
        "topology",
        "execution_modules",
        "concat_mode",
        "status",
        "peak_high_ii_budget_ratio",
    ]
    headers = {
        "segment_id": "Segment",
        "segment_type": "Type",
        "topology": "Topology",
        "execution_modules": "Exec modules",
        "concat_mode": "Concat mode",
        "status": "Status",
        "peak_high_ii_budget_ratio": "Peak II/B",
    }
    print_aligned_table(rows, fields, headers, right_align={"peak_high_ii_budget_ratio"})


def print_summary_table(rows: list[dict]):
    headers = {
        "case_type": "Case",
        "execution_units": "Units",
        "macs": "MACs",
        "dram_bytes": "DRAM B",
        "latency_ms": "Latency ms",
        "fps": "FPS",
        "target_fps": "Target FPS",
        "real_time_pass": "RT",
        "bottleneck": "Bottleneck",
        "compute_bound_units": "Compute-bound",
        "memory_bound_units": "Memory-bound",
    }
    print_aligned_table(
        rows,
        SUMMARY_FIELDS,
        headers,
        right_align={
            "execution_units",
            "macs",
            "dram_bytes",
            "latency_ms",
            "fps",
            "target_fps",
            "compute_bound_units",
            "memory_bound_units",
        },
    )


def print_comparison_table(row: dict):
    fields = [
        "baseline_latency_ms",
        "fusion_latency_ms",
        "speedup",
        "latency_reduction_ratio",
        "dram_reduction_ratio",
        "baseline_fps",
        "fusion_fps",
        "baseline_real_time_pass",
        "fusion_real_time_pass",
        "baseline_bottleneck",
        "fusion_bottleneck",
    ]
    headers = {
        "baseline_latency_ms": "Base ms",
        "fusion_latency_ms": "Fusion ms",
        "speedup": "Speedup",
        "latency_reduction_ratio": "Latency red.",
        "dram_reduction_ratio": "DRAM red.",
        "baseline_fps": "Base FPS",
        "fusion_fps": "Fusion FPS",
        "baseline_real_time_pass": "Base RT",
        "fusion_real_time_pass": "Fusion RT",
        "baseline_bottleneck": "Base bottleneck",
        "fusion_bottleneck": "Fusion bottleneck",
    }
    print_aligned_table(
        [row],
        fields,
        headers,
        right_align={
            "baseline_latency_ms",
            "fusion_latency_ms",
            "speedup",
            "latency_reduction_ratio",
            "dram_reduction_ratio",
            "baseline_fps",
            "fusion_fps",
        },
    )


def print_plan_table(rows: list[dict]):
    fields = [
        "unit_id",
        "unit_type",
        "source",
        "execution_modules",
        "stage2_status",
        "latency_ms",
        "dram_bytes",
        "bottleneck",
    ]
    headers = {
        "unit_id": "Unit",
        "unit_type": "Type",
        "source": "Source",
        "execution_modules": "Exec modules",
        "stage2_status": "Stage2 status",
        "latency_ms": "Latency ms",
        "dram_bytes": "DRAM B",
        "bottleneck": "Bottleneck",
    }
    print_aligned_table(rows, fields, headers, right_align={"latency_ms", "dram_bytes"})


def main():
    parser = argparse.ArgumentParser(
        description="Estimate Stage 3 YOLO baseline vs segment-fusion performance with a roofline model."
    )
    parser.add_argument(
        "profile_json",
        nargs="?",
        default=str(DEFAULT_PROFILE_JSON),
        help="YOLO profile JSON. Default: 1920x1080 YOLOv8n JSON.",
    )
    parser.add_argument(
        "--stage2-csv",
        default=None,
        help="Optional Stage 2 yolo_segment_resource_feasibility CSV. If omitted, Stage 2 rows are built from profile_json.",
    )
    parser.add_argument(
        "--hardware-config",
        default=str(DEFAULT_HARDWARE_CONFIG),
        help="Hardware config JSON.",
    )
    parser.add_argument("--tile-h", type=int, default=32, help="Output tile height when building Stage 2 rows.")
    parser.add_argument("--tile-w", type=int, default=32, help="Output tile width when building Stage 2 rows.")
    parser.add_argument("--fm-buffer-kb", type=int, default=1024, help="FM buffer KiB when building Stage 2 rows.")
    parser.add_argument("--bytes-act", type=int, default=1, help="Activation bytes per element.")
    parser.add_argument("--bytes-w", type=int, default=1, help="Weight bytes per element.")
    parser.add_argument(
        "--count-activation-ops",
        action="store_true",
        help="Include standalone activation ops in module demand baseline.",
    )
    parser.add_argument(
        "--linear-mode",
        choices=("maximal", "pairs", "all"),
        default="maximal",
        help="Stage 2 linear segment mode when --stage2-csv is omitted.",
    )
    parser.add_argument(
        "--concat-mode",
        choices=CONCAT_MODES,
        default=DEFAULT_CONCAT_MODE,
        help="Stage 2 branch Concat implementation model when --stage2-csv is omitted.",
    )
    parser.add_argument(
        "--selection-policy",
        choices=SELECTION_POLICIES,
        default="recommended+conditional",
        help="Which Stage 2 segments to use for the fusion execution plan.",
    )
    parser.add_argument("--summary-csv", default=None, help="Optional summary CSV output path.")
    parser.add_argument("--comparison-csv", default=None, help="Optional baseline-vs-fusion comparison CSV output path.")
    parser.add_argument("--plan-csv", default=None, help="Optional mixed execution plan CSV output path.")
    parser.add_argument("--selected-csv", default=None, help="Optional selected Stage 2 segment CSV output path.")
    parser.add_argument("--stage2-out-csv", default=None, help="Optional CSV path for Stage 2 rows built internally.")
    parser.add_argument("--show-plan", action="store_true", help="Print the mixed execution plan table.")
    args = parser.parse_args()

    profile_json = Path(args.profile_json)
    hw = load_hardware_config(args.hardware_config)
    stage2_rows, stage2_source = _load_or_build_stage2_rows(args)
    demands_by_module = module_demands_by_id(
        profile_json,
        bytes_act=args.bytes_act,
        bytes_w=args.bytes_w,
        count_activation_ops=args.count_activation_ops,
    )

    baseline_rows = build_baseline_module_rows(demands_by_module, hw)
    fused_segment_rows = build_fused_segment_rows(
        stage2_rows,
        demands_by_module=demands_by_module,
        hw=hw,
        selection_policy=args.selection_policy,
        non_overlapping=True,
    )
    mixed_plan_rows = build_mixed_execution_plan(
        stage2_rows,
        demands_by_module=demands_by_module,
        hw=hw,
        selection_policy=args.selection_policy,
    )

    baseline_summary = summarize_execution_plan(baseline_rows, hw, case_type="baseline")
    fusion_summary = summarize_execution_plan(mixed_plan_rows, hw, case_type="fusion")
    comparison = compare_baseline_vs_fusion(baseline_rows, mixed_plan_rows, hw)

    summary_rows = [_format_summary(baseline_summary), _format_summary(fusion_summary)]
    comparison_row = _format_comparison(comparison, selection_policy=args.selection_policy, hw_name=hw.name)
    plan_rows = [_format_plan_row(row) for row in mixed_plan_rows]
    selected_rows = _selected_segment_rows(stage2_rows, fused_segment_rows)

    print_hardware_summary(hw)
    print(f"Profile: {profile_json}")
    print(f"Stage 2 source: {stage2_source}")
    print(f"Selection policy: {args.selection_policy}")
    print()
    print_selected_segments(selected_rows)
    print()
    print("Execution summary:")
    print_summary_table(summary_rows)
    print()
    print("Baseline vs fusion:")
    print_comparison_table(comparison_row)

    if args.show_plan:
        print()
        print("Mixed execution plan:")
        print_plan_table(plan_rows)

    if args.stage2_out_csv:
        write_csv_rows(args.stage2_out_csv, stage2_rows, list(stage2_rows[0].keys()) if stage2_rows else [])
        print(f"\nWrote Stage 2 CSV: {args.stage2_out_csv}")
    if args.summary_csv:
        write_csv_rows(args.summary_csv, summary_rows, SUMMARY_FIELDS)
        print(f"\nWrote summary CSV: {args.summary_csv}")
    if args.comparison_csv:
        write_csv_rows(args.comparison_csv, [comparison_row], COMPARISON_FIELDS)
        print(f"\nWrote comparison CSV: {args.comparison_csv}")
    if args.plan_csv:
        write_csv_rows(args.plan_csv, plan_rows, PLAN_FIELDS)
        print(f"\nWrote plan CSV: {args.plan_csv}")
    if args.selected_csv:
        write_csv_rows(args.selected_csv, selected_rows, SELECTED_SEGMENT_FIELDS)
        print(f"\nWrote selected segment CSV: {args.selected_csv}")


if __name__ == "__main__":
    main()
