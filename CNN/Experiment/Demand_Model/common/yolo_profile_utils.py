import json
import re
import sys
from pathlib import Path


EXPERIMENT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_PROFILE_DIR = EXPERIMENT_DIR / "Model_Layer_Profile" / "forward_ok"
PARSER_DIR = EXPERIMENT_DIR / "Model_Layer_Profile"


def load_parse_yolo_log():
    if str(PARSER_DIR) not in sys.path:
        sys.path.insert(0, str(PARSER_DIR))

    from parse_yolo_log import parse_yolo_log

    return parse_yolo_log


def load_json_to_layer_demands():
    if str(PARSER_DIR) not in sys.path:
        sys.path.insert(0, str(PARSER_DIR))

    from yolo_profile_summary import json_to_layer_demands

    return json_to_layer_demands


def json_files(path: Path) -> list[Path]:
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


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        dump = json.load(f)
    if not isinstance(dump, dict):
        raise ValueError(f"Expected object JSON at {path}")
    return dump


def shape_to_chw(shape) -> tuple[int, int, int] | None:
    if not isinstance(shape, list):
        return None
    if len(shape) == 4 and all(isinstance(value, (int, float)) for value in shape):
        return int(shape[1]), int(shape[2]), int(shape[3])
    if len(shape) == 3 and all(isinstance(value, (int, float)) for value in shape):
        return int(shape[1]), 1, int(shape[2])
    return None


def shape_items(shape) -> list[tuple[int, int, int]]:
    single = shape_to_chw(shape)
    if single is not None:
        return [single]

    if isinstance(shape, list):
        out = []
        for item in shape:
            out.extend(shape_items(item))
        return out

    if isinstance(shape, dict):
        out = []
        for item in shape.values():
            out.extend(shape_items(item))
        return out

    return []


def format_fm(shape) -> str:
    shapes = shape_items(shape)
    if not shapes:
        return "-"
    labels = [f"{w}x{h}x{c}" for c, h, w in shapes]
    return " + ".join(labels)


def format_ch(shapes: list[tuple[int, int, int]]) -> str:
    if not shapes:
        return "-"
    channels = [str(c) for c, _, _ in shapes]
    return "+".join(channels)


def top_level_modules(dump: dict) -> list[dict]:
    top = []
    for item in dump.get("layers", []):
        if not isinstance(item, dict):
            continue
        path = item.get("path", "")
        match = re.fullmatch(r"model\.(\d+)", path)
        if match and item.get("depth") == 0:
            top.append((int(match.group(1)), item))
    top.sort(key=lambda pair: pair[0])
    return [item for _, item in top]


def detect_raw_head_shapes(dump: dict, detect_id: int) -> list[list[int]]:
    """Return the per-scale raw YOLO Detect tensors before DFL/box decoding.

    Ultralytics records the top-level Detect output after decoding, but the
    accelerator terminal boundary is the concatenation of the final ``cv2``
    regression logits and ``cv3`` class logits at each feature-map scale.
    This helper reconstructs those shapes from the final branch convolutions
    and deliberately excludes ``Detect.dfl`` and all post-head processing.
    """

    branch_shapes: dict[int, dict[str, tuple[int, int, int]]] = {}
    pattern = re.compile(
        rf"model\.{int(detect_id)}\.(cv2|cv3)\.(\d+)\.2"
    )
    for layer in dump.get("layers", []):
        if not isinstance(layer, dict):
            continue
        match = pattern.fullmatch(str(layer.get("path", "")))
        if match is None or layer.get("module_type") != "Conv2d":
            continue
        chw = shape_to_chw(layer.get("output_shape"))
        if chw is None:
            continue
        branch, scale_text = match.groups()
        branch_shapes.setdefault(int(scale_text), {})[branch] = chw

    raw_shapes: list[list[int]] = []
    for scale_index in sorted(branch_shapes):
        branches = branch_shapes[scale_index]
        if "cv2" not in branches or "cv3" not in branches:
            continue
        reg_c, reg_h, reg_w = branches["cv2"]
        cls_c, cls_h, cls_w = branches["cv3"]
        if (reg_h, reg_w) != (cls_h, cls_w):
            raise ValueError(
                f"Detect M{detect_id} scale {scale_index} branch shapes disagree"
            )
        raw_shapes.append([1, reg_c + cls_c, reg_h, reg_w])
    return raw_shapes


def tensor_shapes_bytes(shapes: list[list[int]], bytes_act: int) -> int:
    """Return bytes occupied by a list of NCHW tensors."""

    total = 0
    for shape in shapes:
        if len(shape) != 4:
            raise ValueError(f"Expected NCHW shape, got: {shape}")
        elements = 1
        for value in shape:
            elements *= int(value)
        total += elements * int(bytes_act)
    return total


def detect_raw_head_demand(
    dump: dict,
    detect_id: int,
    *,
    bytes_act: int,
    bytes_w: int,
) -> dict[str, int]:
    """Return the Detect convolution demand up to the raw-head boundary."""

    prefix = f"model.{int(detect_id)}."
    conv_count = 0
    macs = 0
    params = 0
    for layer in dump.get("layers", []):
        path = str(layer.get("path", ""))
        if (
            not path.startswith(prefix)
            or layer.get("module_type") != "Conv2d"
            or ".dfl" in path
        ):
            continue
        attrs = layer.get("attributes") or {}
        output = shape_to_chw(layer.get("output_shape"))
        if output is None:
            continue
        out_c, out_h, out_w = output
        kernel = attrs.get("kernel_size", [1, 1])
        if isinstance(kernel, int):
            kernel_h = kernel_w = kernel
        else:
            kernel_h = int(kernel[0])
            kernel_w = int(kernel[1] if len(kernel) > 1 else kernel[0])
        in_c = int(attrs.get("in_channels", 0))
        groups = max(int(attrs.get("groups", 1)), 1)
        macs += out_h * out_w * out_c * (in_c // groups) * kernel_h * kernel_w
        params += int(layer.get("params", 0))
        conv_count += 1

    top = next(
        (
            item
            for item in top_level_modules(dump)
            if int(item.get("index", -1)) == int(detect_id)
        ),
        None,
    )
    input_shapes = shape_items(top.get("input_shape")) if top is not None else []
    input_b = sum(c * h * w for c, h, w in input_shapes) * int(bytes_act)
    output_b = tensor_shapes_bytes(
        detect_raw_head_shapes(dump, detect_id), int(bytes_act)
    )
    weight_b = params * int(bytes_w)
    return {
        "layers": conv_count,
        "macs": macs,
        "input_act_bytes": input_b,
        "output_act_bytes": output_b,
        "act_bytes": input_b + output_b,
        "weight_bytes": weight_b,
        "total_bytes": input_b + output_b + weight_b,
    }


def parsed_layer_map(json_path: Path) -> dict[int, dict]:
    parse_yolo_log = load_parse_yolo_log()
    rows = parse_yolo_log(str(json_path))
    parsed = {}

    for layer_no, row in enumerate(rows):
        idx = str(row[0])
        top_id = int(idx.split(".", 1)[0])
        entry = parsed.setdefault(
            top_id,
            {
                "first": layer_no,
                "last": layer_no,
                "count": 0,
                "types": [],
            },
        )
        entry["first"] = min(entry["first"], layer_no)
        entry["last"] = max(entry["last"], layer_no)
        entry["count"] += 1
        entry["types"].append(str(row[1]))

    return parsed


def parsed_rows_by_module(json_path: Path) -> dict[int, list[dict]]:
    parse_yolo_log = load_parse_yolo_log()
    grouped: dict[int, list[dict]] = {}

    for layer_no, row in enumerate(parse_yolo_log(str(json_path))):
        idx, layer_type, kernel, c_in, c_out, h_in, w_in, h_out, w_out, route = row
        module_id = int(str(idx).split(".", 1)[0])
        grouped.setdefault(module_id, []).append(
            {
                "layer_no": layer_no,
                "idx": str(idx),
                "type": str(layer_type),
                "kernel": int(kernel),
                "c_in": int(c_in),
                "c_out": int(c_out),
                "h_in": int(h_in),
                "w_in": int(w_in),
                "h_out": int(h_out),
                "w_out": int(w_out),
                "route": route,
            }
        )

    return grouped


def infer_sources(modules: list[dict]) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
    """Return top-level edges, preferring explicit model-definition sources.

    Schema-v2 dumps store ``source_module_ids`` on every top-level module.
    Shape matching remains only as a compatibility path for legacy dumps.
    """
    if modules and all("source_module_ids" in item for item in modules):
        known = {int(item["index"]) for item in modules}
        sources: dict[int, list[int]] = {}
        consumers: dict[int, list[int]] = {module_id: [] for module_id in known}
        for item in modules:
            module_id = int(item["index"])
            module_sources = []
            for value in item.get("source_module_ids", []):
                source_id = int(str(value).upper().removeprefix("M"))
                if source_id not in known:
                    raise ValueError(
                        f"M{module_id} references unknown explicit source M{source_id}"
                    )
                if source_id >= module_id:
                    raise ValueError(
                        f"M{module_id} has non-topological explicit source M{source_id}"
                    )
                if source_id not in module_sources:
                    module_sources.append(source_id)
                    consumers[source_id].append(module_id)
            sources[module_id] = module_sources
        return sources, consumers

    # Legacy schema-v1 compatibility. Do not use this path for new experiment
    # profiles because equal-shaped tensors do not uniquely identify producers.
    outputs_by_shape: dict[tuple[int, int, int], list[int]] = {}
    sources: dict[int, list[int]] = {}
    consumers: dict[int, list[int]] = {int(item["index"]): [] for item in modules}

    for item in modules:
        module_id = int(item["index"])
        module_sources = []
        used_for_this_module = set()

        for shape in shape_items(item.get("input_shape")):
            candidates = outputs_by_shape.get(shape, [])
            if not candidates:
                continue
            source_id = candidates[-1]
            module_sources.append(source_id)
            used_for_this_module.add(source_id)

        sources[module_id] = module_sources
        for source_id in used_for_this_module:
            consumers.setdefault(source_id, []).append(module_id)

        for shape in shape_items(item.get("output_shape")):
            outputs_by_shape.setdefault(shape, []).append(module_id)

    return sources, consumers
