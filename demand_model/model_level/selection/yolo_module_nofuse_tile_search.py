import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path


MODEL_LEVEL_DIR = Path(__file__).resolve().parents[1]
DEMAND_MODEL_DIR = Path(__file__).resolve().parents[2]
for import_dir in (MODEL_LEVEL_DIR, DEMAND_MODEL_DIR):
    if str(import_dir) not in sys.path:
        sys.path.insert(0, str(import_dir))

from common.feasibility_utils import effective_stride
from common.table_utils import print_aligned_table, write_csv_rows
from common.yolo_profile_utils import (
    DEFAULT_PROFILE_DIR,
    json_files,
    load_json,
    parsed_rows_by_module,
    shape_items,
    top_level_modules,
)


DEFAULT_TILE_SPECS = [
    (8, 8),
    (16, 16),
    (24, 24),
    (32, 32),
    (40, 40),
    (48, 48),
    (56, 56),
    (64, 64),
    (72, 72),
    (80, 80),
    (96, 96),
    (112, 112),
    (128, 128),
    (160, 160),
    (192, 192),
    (224, 224),
    (256, 256),
]


def parse_tile_specs(value: str | None) -> list[tuple[int, int]]:
    if not value:
        return list(DEFAULT_TILE_SPECS)

    out = []
    for token in value.split(","):
        token = token.strip().lower()
        if not token:
            continue
        if "x" in token:
            left, right = token.split("x", 1)
            out.append((int(left), int(right)))
        else:
            size = int(token)
            out.append((size, size))
    return out


def first_shape(shape) -> tuple[int, int, int] | None:
    items = shape_items(shape)
    return items[0] if items else None


def sum_channels(shape) -> int:
    return sum(c for c, _, _ in shape_items(shape))


def max_parsed_concat_channels(rows: list[dict]) -> int:
    values = [row["c_out"] for row in rows if row["type"].lower() == "concat"]
    return max(values) if values else 0


def first_conv_row(rows: list[dict], suffix: str) -> dict | None:
    for row in rows:
        if str(row["idx"]).endswith(suffix) and row["type"].lower() == "conv":
            return row
    return None


def effective_halo(rows: list[dict]) -> int:
    halo = 0
    for row in rows:
        row_type = row["type"].lower()
        kernel = int(row["kernel"])
        if row_type in {"conv", "conv2d", "maxpool", "maxpool2d"}:
            halo += max((kernel - 1) // 2, 0)
    return halo


def c2f_internal_workspace(rows: list[dict], tile_h: int, tile_w: int, bytes_act: int) -> tuple[int, str]:
    bottleneck_ids = set()
    shortcut = False
    split_channels = None

    for row in rows:
        idx = str(row["idx"])
        route = row.get("route") if isinstance(row.get("route"), dict) else {}
        if ".b" in idx:
            try:
                bottleneck_ids.add(int(idx.split(".b", 1)[1].split(".", 1)[0]))
            except (TypeError, ValueError):
                pass
        if row["type"].lower() == "add" or route.get("shortcut_add"):
            shortcut = True
        if route.get("is_split"):
            split_channels = route.get("split_channels")

    cv1 = first_conv_row(rows, ".cv1")
    hidden_c = split_channels or (int(cv1["c_out"]) // 2 if cv1 else 0)
    concat_c = max_parsed_concat_channels(rows)
    tile_area = tile_h * tile_w
    hidden_tile_b = tile_area * max(hidden_c, 0) * bytes_act
    concat_tile_b = tile_area * max(concat_c, 0) * bytes_act

    if not bottleneck_ids:
        return concat_tile_b, "c2f concat-chain only"
    if shortcut:
        return concat_tile_b + 2 * hidden_tile_b, "c2f concat-chain + residual workspace"
    return concat_tile_b + hidden_tile_b, "c2f concat-chain + bottleneck workspace"


def sppf_internal_workspace(rows: list[dict], tile_h: int, tile_w: int, bytes_act: int) -> tuple[int, str]:
    concat_c = max_parsed_concat_channels(rows)
    if concat_c <= 0:
        return 0, "sppf internal concat unavailable"
    return tile_h * tile_w * concat_c * bytes_act, "sppf pooled branches kept for final concat"


def module_required_input_tile(
    item: dict,
    rows: list[dict],
    out_tile_h: int,
    out_tile_w: int,
) -> tuple[int, int, str]:
    module_type = item.get("module_type") or "Unknown"
    input_shape = first_shape(item.get("input_shape"))
    output_shape = first_shape(item.get("output_shape"))
    if input_shape is None or output_shape is None:
        return 0, 0, "shape unavailable"

    _, in_h_fm, in_w_fm = input_shape
    _, out_h_fm, out_w_fm = output_shape
    eff_out_h = min(out_tile_h, out_h_fm)
    eff_out_w = min(out_tile_w, out_w_fm)

    if module_type == "Upsample":
        scale_h = out_h_fm / in_h_fm if in_h_fm else 1.0
        scale_w = out_w_fm / in_w_fm if in_w_fm else 1.0
        req_h = math.ceil(eff_out_h / scale_h) if scale_h > 0 else eff_out_h
        req_w = math.ceil(eff_out_w / scale_w) if scale_w > 0 else eff_out_w
        return min(req_h, in_h_fm), min(req_w, in_w_fm), f"upsample inverse map ({scale_w:.1f}x,{scale_h:.1f}x)"

    stride = effective_stride(item, shape_items)
    halo = effective_halo(rows)
    req_h = (eff_out_h - 1) * stride + 1 + 2 * halo
    req_w = (eff_out_w - 1) * stride + 1 + 2 * halo
    return min(req_h, in_h_fm), min(req_w, in_w_fm), f"stride={stride}, halo={halo}"


def module_internal_workspace(
    item: dict,
    rows: list[dict],
    out_tile_h: int,
    out_tile_w: int,
    bytes_act: int,
) -> tuple[int, str]:
    module_type = item.get("module_type") or "Unknown"
    if module_type == "C2f":
        return c2f_internal_workspace(rows, out_tile_h, out_tile_w, bytes_act)
    if module_type == "SPPF":
        return sppf_internal_workspace(rows, out_tile_h, out_tile_w, bytes_act)
    return 0, "no extra internal FM workspace"


def evaluate_module_tile(
    item: dict,
    rows: list[dict],
    tile_h: int,
    tile_w: int,
    bytes_act: int,
    fm_buffer_kb: int,
) -> dict:
    module_id = int(item["index"])
    module_type = item.get("module_type") or "Unknown"
    buffer_bytes = fm_buffer_kb * 1024

    if module_type == "Detect":
        return {
            "module_id": f"M{module_id}",
            "module_type": module_type,
            "tile_h": tile_h,
            "tile_w": tile_w,
            "requested_tile": f"{tile_w}x{tile_h}",
            "effective_output_tile": "-",
            "output_wh": "-",
            "input_required_wh": "-",
            "input_fm_B": "-",
            "internal_workspace_B": "-",
            "output_tile_B": "-",
            "peak_fm_B": "-",
            "peak_fm_kb": "-",
            "fit": "special",
            "num_tiles_total": "-",
            "tile_area": "-",
            "note": "terminal multi-scale Detect; analyze separately in head-engine model",
        }

    output_shape = first_shape(item.get("output_shape"))
    if output_shape is None:
        return {
            "module_id": f"M{module_id}",
            "module_type": module_type,
            "tile_h": tile_h,
            "tile_w": tile_w,
            "requested_tile": f"{tile_w}x{tile_h}",
            "effective_output_tile": "-",
            "output_wh": "-",
            "input_required_wh": "-",
            "input_fm_B": "-",
            "internal_workspace_B": "-",
            "output_tile_B": "-",
            "peak_fm_B": "-",
            "peak_fm_kb": "-",
            "fit": "no",
            "num_tiles_total": "-",
            "tile_area": "-",
            "note": "output shape unavailable",
        }

    out_c, out_h_fm, out_w_fm = output_shape
    eff_out_h = min(tile_h, out_h_fm)
    eff_out_w = min(tile_w, out_w_fm)
    req_in_h, req_in_w, input_note = module_required_input_tile(item, rows, tile_h, tile_w)
    internal_workspace_b, internal_note = module_internal_workspace(
        item, rows, eff_out_h, eff_out_w, bytes_act
    )

    c_in_sum = sum_channels(item.get("input_shape"))
    c_out_sum = sum_channels(item.get("output_shape"))
    input_fm_b = req_in_h * req_in_w * max(c_in_sum, 1) * bytes_act
    output_tile_b = eff_out_h * eff_out_w * max(c_out_sum, 1) * bytes_act
    peak_fm_b = input_fm_b + internal_workspace_b + output_tile_b
    fit = peak_fm_b <= buffer_bytes

    num_tiles_w = math.ceil(out_w_fm / eff_out_w) if eff_out_w > 0 else 0
    num_tiles_h = math.ceil(out_h_fm / eff_out_h) if eff_out_h > 0 else 0
    num_tiles_total = num_tiles_w * num_tiles_h if num_tiles_w and num_tiles_h else 0

    return {
        "module_id": f"M{module_id}",
        "module_type": module_type,
        "tile_h": tile_h,
        "tile_w": tile_w,
        "requested_tile": f"{tile_w}x{tile_h}",
        "effective_output_tile": f"{eff_out_w}x{eff_out_h}",
        "output_wh": f"{out_w_fm}x{out_h_fm}",
        "input_required_wh": f"{req_in_w}x{req_in_h}",
        "input_fm_B": str(input_fm_b),
        "internal_workspace_B": str(internal_workspace_b),
        "output_tile_B": str(output_tile_b),
        "peak_fm_B": str(peak_fm_b),
        "peak_fm_kb": f"{peak_fm_b / 1024:.1f}",
        "fit": "yes" if fit else "no",
        "num_tiles_total": str(num_tiles_total),
        "tile_area": str(eff_out_w * eff_out_h),
        "note": f"{input_note}; {internal_note}",
    }


def selection_rank(row: dict) -> tuple:
    fit_rank = 0 if row["fit"] == "yes" else 1
    special_rank = 1 if row["fit"] == "special" else 0

    def _num(key: str, default: int = 0) -> int:
        try:
            return int(str(row.get(key, default)).split(".", 1)[0])
        except (TypeError, ValueError):
            return default

    area = _num("tile_area")
    tiles = _num("num_tiles_total", default=10**9)
    req_tile_area = _num("tile_h") * _num("tile_w")
    peak = float(row["peak_fm_kb"]) if row["peak_fm_kb"] not in {"-", ""} else math.inf
    return (
        fit_rank,
        special_rank,
        -area,
        tiles,
        req_tile_area,
        peak,
    )


def build_summary_rows(detail_rows: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in detail_rows:
        grouped[row["module_id"]].append(row)

    summary = []
    for module_id in sorted(grouped.keys(), key=lambda value: int(value[1:])):
        rows = grouped[module_id]
        best = sorted(rows, key=selection_rank)[0]
        selected_tile = best["requested_tile"]
        effective_output_tile = best["effective_output_tile"]
        if best["fit"] == "special":
            selected_tile = "special-head"
            effective_output_tile = "-"
        summary.append(
            {
                "module_id": best["module_id"],
                "module_type": best["module_type"],
                "selected_tile": selected_tile,
                "effective_output_tile": effective_output_tile,
                "output_wh": best["output_wh"],
                "input_required_wh": best["input_required_wh"],
                "peak_fm_kb": best["peak_fm_kb"],
                "num_tiles_total": best["num_tiles_total"],
                "fit": best["fit"],
                "note": best["note"],
            }
        )
    return summary


def collect_detail_rows(
    json_path: Path,
    tile_specs: list[tuple[int, int]],
    bytes_act: int,
    fm_buffer_kb: int,
) -> list[dict]:
    dump = load_json(json_path)
    modules = top_level_modules(dump)
    parsed_by_module = parsed_rows_by_module(json_path)

    detail_rows = []
    for item in modules:
        module_id = int(item["index"])
        module_type = item.get("module_type") or "Unknown"
        rows = parsed_by_module.get(module_id, [])
        output_shape = first_shape(item.get("output_shape"))

        candidates = list(tile_specs)
        if module_type != "Detect" and output_shape is not None:
            _, out_h_fm, out_w_fm = output_shape
            full_fm = (out_h_fm, out_w_fm)
            if full_fm not in candidates:
                candidates.append(full_fm)

        seen = set()
        for candidate_h, candidate_w in candidates:
            key = (candidate_h, candidate_w)
            if key in seen:
                continue
            seen.add(key)
            detail_rows.append(
                evaluate_module_tile(
                    item,
                    rows,
                    tile_h=candidate_h,
                    tile_w=candidate_w,
                    bytes_act=bytes_act,
                    fm_buffer_kb=fm_buffer_kb,
                )
            )

    return detail_rows


def print_summary_table(rows: list[dict]):
    print_aligned_table(
        rows,
        fields=[
            "module_id",
            "module_type",
            "selected_tile",
            "effective_output_tile",
            "output_wh",
            "input_required_wh",
            "peak_fm_kb",
            "num_tiles_total",
            "fit",
        ],
        headers={
            "module_id": "Module",
            "module_type": "Type",
            "selected_tile": "Selected tile",
            "effective_output_tile": "Eff out tile",
            "output_wh": "Output WH",
            "input_required_wh": "Req input WH",
            "peak_fm_kb": "Peak FM KB",
            "num_tiles_total": "Tiles/frame",
            "fit": "Fit",
        },
        right_align={"peak_fm_kb", "num_tiles_total"},
    )


def write_summary_csv(path: Path, rows: list[dict]):
    write_csv_rows(
        path,
        rows,
        fields=[
            "module_id",
            "module_type",
            "selected_tile",
            "effective_output_tile",
            "output_wh",
            "input_required_wh",
            "peak_fm_kb",
            "num_tiles_total",
            "fit",
            "note",
        ],
    )


def write_detail_csv(path: Path, rows: list[dict]):
    write_csv_rows(
        path,
        rows,
        fields=[
            "module_id",
            "module_type",
            "requested_tile",
            "effective_output_tile",
            "output_wh",
            "input_required_wh",
            "input_fm_B",
            "internal_workspace_B",
            "output_tile_B",
            "peak_fm_B",
            "peak_fm_kb",
            "num_tiles_total",
            "tile_area",
            "fit",
            "note",
        ],
    )


def main():
    parser = argparse.ArgumentParser(
        description="Search maximum standalone module tile size under a fixed FM buffer budget."
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=str(DEFAULT_PROFILE_DIR / "yolov8n_1920_1080_ceil_fused.json"),
        help="YOLO profile JSON path.",
    )
    parser.add_argument("--fm-buffer-kb", type=int, default=1536, help="Standalone module FM buffer budget in KiB.")
    parser.add_argument("--bytes-act", type=int, default=1, help="Activation bytes per element.")
    parser.add_argument(
        "--tiles",
        default=None,
        help="Candidate output tiles. Examples: 16,24,32 or 32x16,32x32,64x32",
    )
    parser.add_argument("--csv", default=None, help="Optional summary CSV output path.")
    parser.add_argument("--detail-csv", default=None, help="Optional detailed candidate CSV output path.")
    args = parser.parse_args()

    json_paths = json_files(Path(args.path))
    if len(json_paths) != 1:
        raise SystemExit("This selector expects a single JSON profile path.")
    json_path = json_paths[0]

    tile_specs = parse_tile_specs(args.tiles)
    detail_rows = collect_detail_rows(
        json_path=json_path,
        tile_specs=tile_specs,
        bytes_act=args.bytes_act,
        fm_buffer_kb=args.fm_buffer_kb,
    )
    summary_rows = build_summary_rows(detail_rows)

    print(
        f"profile={json_path.name} fm_buffer_kb={args.fm_buffer_kb} bytes_act={args.bytes_act} "
        f"candidate_tiles={len(tile_specs)} + full-FM"
    )
    print()
    print_summary_table(summary_rows)

    if args.csv:
        write_summary_csv(Path(args.csv), summary_rows)
        print(f"\nWrote summary CSV: {args.csv}")
    if args.detail_csv:
        write_detail_csv(Path(args.detail_csv), detail_rows)
        print(f"Wrote detail CSV: {args.detail_csv}")


if __name__ == "__main__":
    main()
