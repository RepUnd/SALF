import argparse
import csv
import json
import re
import sys
from pathlib import Path


"""
YOLO profile summary and layer-wise DRAM baseline demand model.

This script uses the simplified/block-level layer list produced by
Model_Layer_Profile/parse_yolo_log.py, not the full raw module/op list. The
reported act_B is activation external-memory traffic:

    input feature-map read + output feature-map write

Included in act_B:
- Conv / Conv2d
- Add: two same-shape inputs are read, one output is written.
- Concat: all input channels are read, the concatenated output is written.
- Upsample and MaxPool: input is read, output is written.
- Detect and other parsed block-level rows: input is read, output is written
  when present in the parsed layer list.

Not included by default:
- Standalone SiLU/ReLU external-memory traffic. This matches the intended
  paper baseline, where activation functions are treated as fused or local
  elementwise work. Use --count-activation-ops only for an operation-level
  pessimistic baseline.
"""


MODEL_LAYER_PROFILE_DIR = Path(__file__).resolve().parent
DEFAULT_PROFILE_DIR = MODEL_LAYER_PROFILE_DIR / "forward_ok"
PARSER_DIR = MODEL_LAYER_PROFILE_DIR


def layer_demands(
    layer_type: str,
    C_in: int,
    H_in: int,
    W_in: int,
    C_out: int,
    H_out: int,
    W_out: int,
    K: int = 1,
    bytes_act: int = 1,
    bytes_w: int = 1,
    group: int = 1,
    count_activation_ops: bool = False,
) -> dict:
    """
    Compute per-layer full-feature-map demands for layer-by-layer DRAM execution.

    ema_act_bytes means input feature-map read plus output feature-map write.

    Assumptions:
    - No layer fusion.
    - Full feature map is read from / written to external memory.
    - Conv weights are read from external memory once per inference.
    - Activation and weight precision are represented in bytes.
    - For Concat, C_in is assumed to be the sum of all input channels.
    - For Add, C_in is assumed to be one branch channel count, and both inputs have same shape.
    - SiLU/ReLU are ignored as external memory ops unless count_activation_ops=True.
    """

    t = layer_type.lower()

    if t in {"silu", "relu"} and not count_activation_ops:
        input_act_bytes = 0
        output_act_bytes = 0
    elif t == "add":
        input_act_bytes = 2 * H_in * W_in * C_in * bytes_act
        output_act_bytes = H_out * W_out * C_out * bytes_act
    else:
        input_act_bytes = H_in * W_in * C_in * bytes_act
        output_act_bytes = H_out * W_out * C_out * bytes_act

    weight_bytes = 0
    macs = 0

    if t in ["conv", "conv2d"]:
        weight_bytes = K * K * (C_in // group) * C_out * bytes_w
        macs = H_out * W_out * C_out * K * K * (C_in // group)

    elif t in ["silu", "relu", "add", "maxpool", "maxpool2d", "upsample"]:
        weight_bytes = 0
        macs = 0

    elif t == "concat":
        weight_bytes = 0
        macs = 0

    else:
        weight_bytes = 0
        macs = 0
    
    ema_act_bytes = input_act_bytes + output_act_bytes
    ema_total_bytes = ema_act_bytes + weight_bytes

    return {
        "layer_type": layer_type,
        "input_act_bytes": input_act_bytes,
        "output_act_bytes": output_act_bytes,
        "weight_bytes": weight_bytes,
        "ema_act_bytes": ema_act_bytes,
        "ema_weight_bytes": weight_bytes,
        "ema_total_bytes": ema_total_bytes,
        "macs": macs,
    }


def _load_parse_yolo_log():
    if str(PARSER_DIR) not in sys.path:
        sys.path.insert(0, str(PARSER_DIR))

    from parse_yolo_log import parse_yolo_log

    return parse_yolo_log


def _json_files(path: Path) -> list[Path]:
    if path.is_file():
        if path.suffix.lower() != ".json":
            raise ValueError(f"Expected a JSON file: {path}")
        return [path]

    if not path.is_dir():
        raise FileNotFoundError(f"JSON path not found: {path}")

    files = sorted(path.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No JSON files found in: {path}")
    return files


def json_to_layer_demands(
    json_path: str | Path,
    bytes_act: int = 1,
    bytes_w: int = 1,
    count_activation_ops: bool = False,
) -> list[dict]:
    """Read one YOLO JSON dump and compute the block-level DRAM baseline."""

    parse_yolo_log = _load_parse_yolo_log()
    rows = parse_yolo_log(str(json_path))

    demands = []
    for layer_no, row in enumerate(rows):
        idx, layer_type, k, c_in, c_out, h_in, w_in, h_out, w_out, route = row
        demand = layer_demands(
            layer_type=layer_type,
            C_in=c_in,
            H_in=h_in,
            W_in=w_in,
            C_out=c_out,
            H_out=h_out,
            W_out=w_out,
            K=k,
            bytes_act=bytes_act,
            bytes_w=bytes_w,
            count_activation_ops=count_activation_ops,
        )
        demands.append(
            {
                "json": str(json_path),
                "layer_no": layer_no,
                "idx": idx,
                "layer_type": layer_type,
                "kernel": k,
                "C_in": c_in,
                "H_in": h_in,
                "W_in": w_in,
                "C_out": c_out,
                "H_out": h_out,
                "W_out": w_out,
                "route": route,
                **demand,
            }
        )

    return demands


def load_profile_dir(
    path: str | Path = DEFAULT_PROFILE_DIR,
    bytes_act: int = 1,
    bytes_w: int = 1,
    count_activation_ops: bool = False,
) -> list[dict]:
    all_demands = []
    for json_file in _json_files(Path(path)):
        all_demands.extend(
            json_to_layer_demands(
                json_file,
                bytes_act=bytes_act,
                bytes_w=bytes_w,
                count_activation_ops=count_activation_ops,
            )
        )
    return all_demands


def _fmt_int(value: int) -> str:
    return f"{int(value):,}"


def _fmt_mb(value: int) -> str:
    return f"{value / 1_000_000:.3f}"


def _fmt_gmac(value: int) -> str:
    return f"{value / 1_000_000_000:.3f}"


def _shape_to_nchw(shape) -> tuple[int, int, int, int] | None:
    if isinstance(shape, list) and len(shape) == 4 and all(isinstance(v, (int, float)) for v in shape):
        return tuple(int(v) for v in shape)
    return None


def _shape_to_ncl(shape) -> tuple[int, int, int] | None:
    if isinstance(shape, list) and len(shape) == 3 and all(isinstance(v, (int, float)) for v in shape):
        return tuple(int(v) for v in shape)
    return None


def _iter_shapes(shape):
    nchw = _shape_to_nchw(shape)
    if nchw is not None:
        yield nchw
        return

    ncl = _shape_to_ncl(shape)
    if ncl is not None:
        yield ncl
        return

    if isinstance(shape, list):
        for item in shape:
            yield from _iter_shapes(item)
    elif isinstance(shape, dict):
        for item in shape.values():
            yield from _iter_shapes(item)


def _load_json_dump(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        dump = json.load(f)
    if not isinstance(dump, dict):
        raise ValueError(f"Expected object JSON at {path}")
    return dump


def _input_resolution_label(json_path: Path, dump: dict) -> str:
    dummy = dump.get("dummy_input_shape") or []
    actual = None
    if isinstance(dummy, list) and len(dummy) == 4:
        actual = (int(dummy[3]), int(dummy[2]))
    elif isinstance(dump.get("imgsz"), list) and len(dump["imgsz"]) == 2:
        actual = (int(dump["imgsz"][1]), int(dump["imgsz"][0]))

    nominal = None
    match = re.search(r"_(\d+)_(\d+)(?:_|\.json$)", json_path.name)
    if match:
        nominal = (int(match.group(1)), int(match.group(2)))

    if actual is None:
        return "-"
    actual_str = f"{actual[0]}x{actual[1]}"
    if nominal and nominal != actual:
        return f"{nominal[0]}x{nominal[1]} -> {actual_str}"
    return actual_str


def _top_operator_summary(dump: dict) -> tuple[int, str]:
    counts = {}
    for item in dump.get("layers", []):
        if not isinstance(item, dict) or item.get("depth") != 0:
            continue
        module_type = item.get("module_type") or "Unknown"
        counts[module_type] = counts.get(module_type, 0) + 1

    order = ["Conv", "C2f", "SPPF", "Upsample", "Concat", "Detect"]
    parts = [f"{name}:{counts[name]}" for name in order if name in counts]
    parts.extend(f"{name}:{count}" for name, count in sorted(counts.items()) if name not in order)
    return sum(counts.values()), ", ".join(parts)


def _raw_conv2d_macs_and_params(dump: dict, bytes_w: int) -> tuple[int, int]:
    macs = 0
    params = 0
    for item in dump.get("layers", []):
        if not isinstance(item, dict) or item.get("module_type") != "Conv2d":
            continue
        output_shape = _shape_to_nchw(item.get("output_shape"))
        attrs = item.get("attributes") or {}
        if output_shape is None:
            continue
        _, c_out, h_out, w_out = output_shape
        kernel = attrs.get("kernel_size") or [1, 1]
        if isinstance(kernel, (int, float)):
            k_h = k_w = int(kernel)
        else:
            k_h = int(kernel[0])
            k_w = int(kernel[1] if len(kernel) > 1 else kernel[0])
        c_in = int(attrs.get("in_channels", 0))
        groups = int(attrs.get("groups") or 1)
        macs += h_out * w_out * c_out * k_h * k_w * (c_in // groups)
        params += int(item.get("params") or 0)

    total_params = dump.get("total_params")
    if isinstance(total_params, int):
        params = total_params
    return macs, params * bytes_w


def _max_feature_map(dump: dict) -> tuple[str, int, int]:
    best_shape = "-"
    best_elems = 0
    max_c = 0
    for item in dump.get("layers", []):
        if not isinstance(item, dict):
            continue
        for key in ("input_shape", "output_shape"):
            for shape in _iter_shapes(item.get(key)):
                if len(shape) == 4:
                    _, c, h, w = shape
                    elems = c * h * w
                    label = f"{w}x{h}x{c}"
                elif len(shape) == 3:
                    _, c, length = shape
                    elems = c * length
                    label = f"1x{length}x{c}"
                else:
                    continue
                max_c = max(max_c, c)
                if elems > best_elems:
                    best_elems = elems
                    best_shape = label
    return best_shape, best_elems, max_c


def _multi_scale_outputs(dump: dict) -> str:
    detect = None
    for item in dump.get("layers", []):
        if isinstance(item, dict) and item.get("module_type") == "Detect" and item.get("depth") == 0:
            detect = item
            break
    if detect is None:
        return "-"

    shapes = [_shape_to_nchw(shape) for shape in detect.get("input_shape", [])]
    shapes = [shape for shape in shapes if shape is not None]
    labels = []
    for name, shape in zip(["P3", "P4", "P5"], shapes):
        _, _, h, w = shape
        labels.append(f"{name}={w}x{h}")
    return ", ".join(labels) if labels else "-"


def _build_yolo_summary(
    json_path: Path,
    bytes_act: int,
    bytes_w: int,
    count_activation_ops: bool,
) -> dict:
    dump = _load_json_dump(json_path)
    demands = json_to_layer_demands(
        json_path,
        bytes_act=bytes_act,
        bytes_w=bytes_w,
        count_activation_ops=count_activation_ops,
    )
    top_layers, top_ops = _top_operator_summary(dump)
    raw_macs, raw_weight_bytes = _raw_conv2d_macs_and_params(dump, bytes_w=bytes_w)
    max_fm, max_fm_elems, max_c = _max_feature_map(dump)

    return {
        "file": json_path.name,
        "input": _input_resolution_label(json_path, dump),
        "top_layers": top_layers,
        "parsed_layers": len(demands),
        "operators": top_ops,
        "macs": raw_macs,
        "weight_bytes": raw_weight_bytes,
        "act_bytes": sum(item["ema_act_bytes"] for item in demands),
        "max_fm": max_fm,
        "max_fm_elems": max_fm_elems,
        "max_c": max_c,
        "outputs": _multi_scale_outputs(dump),
    }


def _print_yolo_summary(
    path: str | Path,
    bytes_act: int,
    bytes_w: int,
    count_activation_ops: bool,
):
    summaries = [
        _build_yolo_summary(json_file, bytes_act, bytes_w, count_activation_ops)
        for json_file in _json_files(Path(path))
    ]

    headers = [
        "file",
        "input",
        "top/parsed layers",
        "operators",
        "GMACs",
        "weight_MB",
        "act_MB",
        "max FM",
        "max C",
        "P3/P4/P5",
    ]
    rows = []
    for item in summaries:
        rows.append(
            [
                item["file"],
                item["input"],
                f'{item["top_layers"]}/{item["parsed_layers"]}',
                item["operators"],
                _fmt_gmac(item["macs"]),
                _fmt_mb(item["weight_bytes"]),
                _fmt_mb(item["act_bytes"]),
                f'{item["max_fm"]} ({_fmt_int(item["max_fm_elems"])})',
                str(item["max_c"]),
                item["outputs"],
            ]
        )

    widths = [len(header) for header in headers]
    for row in rows:
        for i, value in enumerate(row):
            widths[i] = max(widths[i], len(value))

    def fmt(row: list[str]) -> str:
        right = {2, 4, 5, 6, 8}
        return "  ".join(
            value.rjust(widths[i]) if i in right else value.ljust(widths[i])
            for i, value in enumerate(row)
        )

    print("YOLOV8N_SUMMARY")
    print(f"bytes_act={bytes_act} bytes_w={bytes_w}")
    print("GMACs are computed from all raw Conv2d modules, including Detect head.")
    print("act_MB is the block-level layer-wise DRAM activation traffic.")
    print()
    print(fmt(headers))
    print(fmt(["-" * width for width in widths]))
    for row in rows:
        print(fmt(row))


def _print_demands(demands: list[dict], limit: int | None = None):
    rows = demands if limit is None else demands[:limit]
    headers = [
        "file",
        "layer",
        "idx",
        "type",
        "K",
        "input",
        "output",
        "act_B",
        "weight_B",
        "total_B",
        "MACs",
    ]

    table = []
    for item in rows:
        table.append(
            [
                Path(item["json"]).name,
                str(item["layer_no"]),
                str(item["idx"]),
                item["layer_type"],
                str(item["kernel"]),
                f'{item["H_in"]}x{item["W_in"]}x{item["C_in"]}',
                f'{item["H_out"]}x{item["W_out"]}x{item["C_out"]}',
                _fmt_int(item["ema_act_bytes"]),
                _fmt_int(item["ema_weight_bytes"]),
                _fmt_int(item["ema_total_bytes"]),
                _fmt_int(item["macs"]),
            ]
        )

    widths = [len(header) for header in headers]
    for row in table:
        for i, value in enumerate(row):
            widths[i] = max(widths[i], len(value))

    def fmt(row: list[str]) -> str:
        return "  ".join(
            value.rjust(widths[i]) if i in {1, 4, 7, 8, 9, 10} else value.ljust(widths[i])
            for i, value in enumerate(row)
        )

    print(fmt(headers))
    print(fmt(["-" * width for width in widths]))
    for row in table:
        print(fmt(row))


def _print_summary(demands: list[dict]):
    by_file = {}
    for item in demands:
        by_file.setdefault(item["json"], []).append(item)

    print()
    print("SUMMARY")
    for json_path, items in sorted(by_file.items()):
        total_act = sum(item["ema_act_bytes"] for item in items)
        total_weight = sum(item["ema_weight_bytes"] for item in items)
        total = sum(item["ema_total_bytes"] for item in items)
        macs = sum(item["macs"] for item in items)
        print(
            f"{Path(json_path).name}: layers={len(items)} "
            f"act_B={_fmt_int(total_act)} weight_B={_fmt_int(total_weight)} "
            f"total_B={_fmt_int(total)} MACs={_fmt_int(macs)}"
        )


def _write_csv(path: str | Path, demands: list[dict]):
    fields = [
        "json",
        "layer_no",
        "idx",
        "layer_type",
        "kernel",
        "C_in",
        "H_in",
        "W_in",
        "C_out",
        "H_out",
        "W_out",
        "input_act_bytes",
        "output_act_bytes",
        "ema_act_bytes",
        "ema_weight_bytes",
        "ema_total_bytes",
        "macs",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for item in demands:
            writer.writerow({field: item.get(field) for field in fields})


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compute a block-level layer-wise DRAM baseline from forward_ok YOLO JSON dumps. "
            "act_B = input feature-map read + output feature-map write."
        )
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=str(DEFAULT_PROFILE_DIR),
        help="JSON file or directory of JSON dumps. Default: Model_Layer_Profile/forward_ok",
    )
    parser.add_argument("--bytes-act", type=int, default=1, help="Activation bytes per element.")
    parser.add_argument("--bytes-w", type=int, default=1, help="Weight bytes per element.")
    parser.add_argument(
        "--count-activation-ops",
        action="store_true",
        help=(
            "Count standalone SiLU/ReLU as external memory read/write ops. "
            "This makes the result an operation-level pessimistic baseline."
        ),
    )
    parser.add_argument("--limit", type=int, default=None, help="Print only the first N layer rows.")
    parser.add_argument("--summary-only", action="store_true", help="Only print per-JSON totals.")
    parser.add_argument(
        "--yolo-summary",
        action="store_true",
        help="Print compact YOLOv8n model summary: resolution, operators, full Conv2d GMACs, weights, act traffic, and P3/P4/P5 sizes.",
    )
    parser.add_argument("--csv", default=None, help="Optional output CSV path.")
    args = parser.parse_args()

    if args.yolo_summary:
        _print_yolo_summary(
            args.path,
            bytes_act=args.bytes_act,
            bytes_w=args.bytes_w,
            count_activation_ops=args.count_activation_ops,
        )
        return

    demands = load_profile_dir(
        args.path,
        bytes_act=args.bytes_act,
        bytes_w=args.bytes_w,
        count_activation_ops=args.count_activation_ops,
    )

    if not args.summary_only:
        _print_demands(demands, limit=args.limit)
    _print_summary(demands)

    if args.csv:
        _write_csv(args.csv, demands)
        print(f"\nWrote CSV: {args.csv}")


if __name__ == "__main__":
    main()
