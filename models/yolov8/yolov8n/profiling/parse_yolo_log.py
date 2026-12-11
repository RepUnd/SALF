import argparse
import json
import os
import re


def _require_json_dump(filepath: str) -> str:
    if filepath.lower().endswith(".json"):
        if os.path.exists(filepath):
            return filepath
        raise FileNotFoundError(f"JSON dump not found: {filepath}")

    stem, _ = os.path.splitext(filepath)
    json_path = f"{stem}.json"
    if os.path.exists(json_path):
        return json_path

    raise ValueError(
        f"YOLO parsing now requires a JSON dump. No sibling JSON found for {filepath!r}; "
        f"expected {json_path!r}."
    )


def _kernel_size_from_raw(raw, default: int) -> int:
    if isinstance(raw, (list, tuple)) and raw:
        return int(raw[0])
    if isinstance(raw, (int, float)):
        return int(raw)
    return default


def _shape_to_chw(shape) -> tuple[int, int, int] | None:
    if not isinstance(shape, list):
        return None
    if len(shape) == 4 and all(isinstance(v, (int, float)) for v in shape):
        return int(shape[1]), int(shape[2]), int(shape[3])
    if len(shape) == 3 and all(isinstance(v, (int, float)) for v in shape):
        return int(shape[1]), 1, int(shape[2])
    return None


def _shape_list_to_chw(shape) -> list[tuple[int, int, int]]:
    single = _shape_to_chw(shape)
    if single is not None:
        return [single]
    if not isinstance(shape, list):
        return []
    out = []
    for item in shape:
        chw = _shape_to_chw(item)
        if chw is not None:
            out.append(chw)
    return out


def _require_chw(shape, context: str) -> tuple[int, int, int]:
    chw = _shape_to_chw(shape)
    if chw is None:
        raise ValueError(f"Missing tensor shape for {context}: {shape!r}")
    return chw


def _resolve_conv_item(lookup: dict, item: dict) -> dict:
    if item.get("module_type") == "Conv":
        return lookup.get(f"{item['path']}.conv", item)
    return item


def _kernel_size_from_item(lookup: dict, item: dict, default: int) -> int:
    conv_item = _resolve_conv_item(lookup, item)
    attrs = conv_item.get("attributes") or {}
    return _kernel_size_from_raw(attrs.get("kernel_size"), default)


def _numeric_children(lookup: dict, prefix: str, module_type: str | None = None) -> list[tuple[int, dict]]:
    children = []
    prefix_dot = f"{prefix}."
    for path, item in lookup.items():
        if not path.startswith(prefix_dot):
            continue
        suffix = path[len(prefix_dot):]
        if "." in suffix or not suffix.isdigit():
            continue
        if module_type is not None and item.get("module_type") != module_type:
            continue
        children.append((int(suffix), item))
    children.sort(key=lambda pair: pair[0])
    return children


def _append_conv_from_json(layers: list, lookup: dict, idx: str, item: dict):
    c_in, h_in, w_in = _require_chw(item.get("input_shape"), item["path"])
    c_out, h_out, w_out = _require_chw(item.get("output_shape"), item["path"])
    k = _kernel_size_from_item(lookup, item, 3)
    layers.append((idx, "Conv", k, c_in, c_out, h_in, w_in, h_out, w_out, {}))


def _lower_c2f_from_json(idx: str, lookup: dict, item: dict) -> list:
    base_path = item["path"]
    c2f_layers = []

    cv1 = lookup.get(f"{base_path}.cv1")
    cv2 = lookup.get(f"{base_path}.cv2")
    if cv1 is None or cv2 is None:
        raise ValueError(f"Incomplete C2f block at {base_path}")

    c_in, h_in, w_in = _require_chw(item.get("input_shape"), base_path)
    cv1_c_out, cv1_h, cv1_w = _require_chw(cv1.get("output_shape"), f"{base_path}.cv1")
    hidden = cv1_c_out // 2

    c2f_layers.append(
        (
            f"{idx}.cv1",
            "Conv",
            _kernel_size_from_item(lookup, cv1, 1),
            c_in,
            cv1_c_out,
            h_in,
            w_in,
            cv1_h,
            cv1_w,
            {"is_split": True, "split_channels": hidden},
        )
    )

    for bottleneck_idx, bottleneck in _numeric_children(lookup, f"{base_path}.m", "Bottleneck"):
        b_cv1 = lookup.get(f"{bottleneck['path']}.cv1")
        b_cv2 = lookup.get(f"{bottleneck['path']}.cv2")
        if b_cv1 is None or b_cv2 is None:
            raise ValueError(f"Incomplete Bottleneck block at {bottleneck['path']}")

        b1_c_in, b1_h_in, b1_w_in = _require_chw(b_cv1.get("input_shape"), f"{bottleneck['path']}.cv1")
        b1_c_out, b1_h_out, b1_w_out = _require_chw(b_cv1.get("output_shape"), f"{bottleneck['path']}.cv1")
        c2f_layers.append(
            (
                f"{idx}.b{bottleneck_idx}.cv1",
                "Conv",
                _kernel_size_from_item(lookup, b_cv1, 3),
                b1_c_in,
                b1_c_out,
                b1_h_in,
                b1_w_in,
                b1_h_out,
                b1_w_out,
                {},
            )
        )

        b2_c_in, b2_h_in, b2_w_in = _require_chw(b_cv2.get("input_shape"), f"{bottleneck['path']}.cv2")
        b2_c_out, b2_h_out, b2_w_out = _require_chw(b_cv2.get("output_shape"), f"{bottleneck['path']}.cv2")
        c2f_layers.append(
            (
                f"{idx}.b{bottleneck_idx}.cv2",
                "Conv",
                _kernel_size_from_item(lookup, b_cv2, 3),
                b2_c_in,
                b2_c_out,
                b2_h_in,
                b2_w_in,
                b2_h_out,
                b2_w_out,
                {},
            )
        )

        if bottleneck.get("residual"):
            c2f_layers.append(
                (
                    f"{idx}.b{bottleneck_idx}.add",
                    "Add",
                    1,
                    b2_c_out,
                    b2_c_out,
                    b2_h_out,
                    b2_w_out,
                    b2_h_out,
                    b2_w_out,
                    {"shortcut_add": True},
                )
            )

    concat_c, concat_h, concat_w = _require_chw(cv2.get("input_shape"), f"{base_path}.cv2")
    c2f_layers.append(
        (
            f"{idx}.concat",
            "Concat",
            1,
            concat_c,
            concat_c,
            concat_h,
            concat_w,
            concat_h,
            concat_w,
            {},
        )
    )

    cv2_c_out, cv2_h_out, cv2_w_out = _require_chw(cv2.get("output_shape"), f"{base_path}.cv2")
    c2f_layers.append(
        (
            f"{idx}.cv2",
            "Conv",
            _kernel_size_from_item(lookup, cv2, 1),
            concat_c,
            cv2_c_out,
            concat_h,
            concat_w,
            cv2_h_out,
            cv2_w_out,
            {},
        )
    )

    return c2f_layers


def _lower_sppf_from_json(idx: str, lookup: dict, item: dict) -> list:
    base_path = item["path"]
    sppf_layers = []

    cv1 = lookup.get(f"{base_path}.cv1")
    pool = lookup.get(f"{base_path}.m")
    cv2 = lookup.get(f"{base_path}.cv2")
    if cv1 is None or pool is None or cv2 is None:
        raise ValueError(f"Incomplete SPPF block at {base_path}")

    cv1_c_in, cv1_h_in, cv1_w_in = _require_chw(cv1.get("input_shape"), f"{base_path}.cv1")
    cv1_c_out, cv1_h_out, cv1_w_out = _require_chw(cv1.get("output_shape"), f"{base_path}.cv1")
    sppf_layers.append(
        (
            f"{idx}.cv1",
            "Conv",
            _kernel_size_from_item(lookup, cv1, 1),
            cv1_c_in,
            cv1_c_out,
            cv1_h_in,
            cv1_w_in,
            cv1_h_out,
            cv1_w_out,
            {},
        )
    )

    pool_c_in, pool_h_in, pool_w_in = _require_chw(pool.get("input_shape"), f"{base_path}.m")
    pool_c_out, pool_h_out, pool_w_out = _require_chw(pool.get("output_shape"), f"{base_path}.m")
    pool_k = _kernel_size_from_raw((pool.get("attributes") or {}).get("kernel_size"), 5)
    for pool_idx in range(3):
        sppf_layers.append(
            (
                f"{idx}.m{pool_idx}",
                "MaxPool",
                pool_k,
                pool_c_in,
                pool_c_out,
                pool_h_in,
                pool_w_in,
                pool_h_out,
                pool_w_out,
                {},
            )
        )

    concat_c, concat_h, concat_w = _require_chw(cv2.get("input_shape"), f"{base_path}.cv2")
    sppf_layers.append(
        (
            f"{idx}.concat",
            "Concat",
            1,
            concat_c,
            concat_c,
            concat_h,
            concat_w,
            concat_h,
            concat_w,
            {},
        )
    )

    cv2_c_out, cv2_h_out, cv2_w_out = _require_chw(cv2.get("output_shape"), f"{base_path}.cv2")
    sppf_layers.append(
        (
            f"{idx}.cv2",
            "Conv",
            _kernel_size_from_item(lookup, cv2, 1),
            concat_c,
            cv2_c_out,
            concat_h,
            concat_w,
            cv2_h_out,
            cv2_w_out,
            {},
        )
    )

    return sppf_layers


def _parse_yolo_json(json_path: str) -> list:
    with open(json_path, "r", encoding="utf-8") as f:
        dump = json.load(f)

    if not dump.get("forward_pass", {}).get("success", False):
        raise ValueError(f"Forward pass was not successful in {json_path}")

    layer_items = dump.get("layers")
    if not isinstance(layer_items, list):
        raise ValueError(f"Missing layers in {json_path}")

    lookup = {item["path"]: item for item in layer_items if isinstance(item, dict) and "path" in item}
    top_level = []
    for item in layer_items:
        if not isinstance(item, dict):
            continue
        path = item.get("path", "")
        match = re.fullmatch(r"model\.(\d+)", path)
        if match and item.get("depth") == 0:
            top_level.append((int(match.group(1)), item))
    top_level.sort(key=lambda pair: pair[0])

    layers = []
    for idx_int, item in top_level:
        idx = str(idx_int)
        module_type = item.get("module_type")

        if module_type == "Conv":
            _append_conv_from_json(layers, lookup, idx, item)
        elif module_type == "C2f":
            layers.extend(_lower_c2f_from_json(idx, lookup, item))
        elif module_type == "SPPF":
            layers.extend(_lower_sppf_from_json(idx, lookup, item))
        elif module_type == "Upsample":
            c_in, h_in, w_in = _require_chw(item.get("input_shape"), item["path"])
            c_out, h_out, w_out = _require_chw(item.get("output_shape"), item["path"])
            layers.append((idx, "Upsample", 1, c_in, c_out, h_in, w_in, h_out, w_out, {}))
        elif module_type == "Concat":
            input_shapes = _shape_list_to_chw(item.get("input_shape"))
            if not input_shapes:
                raise ValueError(f"Missing concat input shapes for {item['path']}")
            _, h_in, w_in = input_shapes[0]
            if any((h, w) != (h_in, w_in) for _, h, w in input_shapes):
                raise ValueError(f"Concat input spatial shapes do not match for {item['path']}: {input_shapes!r}")
            c_in = sum(c for c, _, _ in input_shapes)
            c_out, h_out, w_out = _require_chw(item.get("output_shape"), item["path"])
            layers.append((idx, "Concat", 1, c_in, c_out, h_in, w_in, h_out, w_out, {}))
        elif module_type == "Detect":
            input_shapes = _shape_list_to_chw(item.get("input_shape"))
            output_shapes = _shape_list_to_chw(item.get("output_shape"))
            if not input_shapes or not output_shapes:
                raise ValueError(f"Missing detect shapes for {item['path']}")
            c_in, h_in, w_in = input_shapes[-1]
            c_out, h_out, w_out = output_shapes[0]
            layers.append((idx, "Detect", 1, c_in, c_out, h_in, w_in, h_out, w_out, {}))
        else:
            c_in, h_in, w_in = _require_chw(item.get("input_shape"), item["path"])
            c_out, h_out, w_out = _require_chw(item.get("output_shape"), item["path"])
            layers.append((idx, module_type or "Unknown", 1, c_in, c_out, h_in, w_in, h_out, w_out, {}))

    return layers


def parse_yolo_log(filepath: str) -> list:
    return _parse_yolo_json(_require_json_dump(filepath))


def _load_json_dump(filepath: str) -> dict:
    json_path = _require_json_dump(filepath)
    with open(json_path, "r", encoding="utf-8") as f:
        dump = json.load(f)
    if not isinstance(dump, dict):
        raise ValueError(f"Expected object JSON at {json_path}")
    return dump


def print_layers(layers: list):
    print("PARSED_LAYERS = [")
    for row in layers:
        idx, mod, kl, ci, co, hi, wi, ho, wo, route = row
        route_str = str(route) if route else "{}"
        print(
            f"    ({idx!r:>8}, {mod!r:>8}, {kl:>2}, {ci:>4}, {co:>4}, "
            f"{hi:>4}, {wi:>4}, {ho:>4}, {wo:>4}, {route_str}),"
        )
    print("]")


_CONTAINER_MODULE_TYPES = {
    "Conv",
    "C2f",
    "Bottleneck",
    "SPPF",
    "ModuleList",
    "Sequential",
}


def _top_idx_from_path(path: str) -> str:
    match = re.match(r"model\.(\d+)(?:\.|$)", path or "")
    return match.group(1) if match else "-"


def _format_shape(shape) -> str:
    chw = _shape_to_chw(shape)
    if chw is not None:
        c, h, w = chw
        return f"{h}x{w}x{c}"
    if isinstance(shape, list):
        if not shape:
            return "[]"
        if all(isinstance(v, (int, float)) for v in shape):
            return "x".join(str(int(v)) for v in shape)
        return "[" + ", ".join(_format_shape(v) for v in shape) + "]"
    if isinstance(shape, dict):
        parts = [f"{k}:{_format_shape(v)}" for k, v in shape.items()]
        return "{" + ", ".join(parts) + "}"
    if shape is None:
        return "-"
    return str(shape)


def _format_pair(raw) -> str:
    if isinstance(raw, (list, tuple)):
        if len(raw) >= 2:
            return f"{raw[0]}x{raw[1]}"
        if len(raw) == 1:
            return f"{raw[0]}x{raw[0]}"
    if isinstance(raw, (int, float)):
        return f"{int(raw)}x{int(raw)}"
    return "-"


def _display_width(value: str, limit: int) -> str:
    value = str(value)
    if len(value) <= limit:
        return value
    return value[: max(0, limit - 3)] + "..."


def print_ops(dump: dict, include_containers: bool = False):
    layers = dump.get("layers")
    if not isinstance(layers, list):
        raise ValueError("Missing layers in JSON dump")

    forward = dump.get("forward_pass") or {}
    print(f"model_path: {dump.get('model_path')}")
    print(f"imgsz: {dump.get('imgsz')}  dummy_input_shape: {dump.get('dummy_input_shape')}")
    print(f"forward_success: {forward.get('success')}  error: {forward.get('error')}")
    print()

    headers = ["op#", "idx", "depth", "path", "op", "params", "kernel", "stride", "input FM", "output FM"]
    rows = []
    for item in layers:
        if not isinstance(item, dict):
            continue
        module_type = item.get("module_type") or "Unknown"
        if not include_containers and module_type in _CONTAINER_MODULE_TYPES:
            continue
        if item.get("input_shape") is None and item.get("output_shape") is None:
            continue

        attrs = item.get("attributes") or {}
        kernel = _format_pair(attrs.get("kernel_size"))
        stride = item.get("stride")
        if stride in (None, "-"):
            stride = _format_pair(attrs.get("stride"))

        rows.append(
            [
                str(len(rows)),
                _top_idx_from_path(item.get("path", "")),
                str(item.get("depth", "-")),
                item.get("path", "-"),
                module_type,
                f"{item.get('params') or 0:,}",
                kernel,
                str(stride),
                _format_shape(item.get("input_shape")),
                _format_shape(item.get("output_shape")),
            ]
        )

    path_limit = 34
    fm_limit = 44
    display_rows = []
    for row in rows:
        row = row.copy()
        row[3] = _display_width(row[3], path_limit)
        row[8] = _display_width(row[8], fm_limit)
        row[9] = _display_width(row[9], fm_limit)
        display_rows.append(row)

    widths = [len(h) for h in headers]
    for row in display_rows:
        for i, value in enumerate(row):
            widths[i] = max(widths[i], len(value))

    def fmt(row: list[str]) -> str:
        return "  ".join(value.rjust(widths[i]) if i in {0, 1, 2, 5} else value.ljust(widths[i]) for i, value in enumerate(row))

    print(fmt(headers))
    print(fmt(["-" * width for width in widths]))
    for row in display_rows:
        print(fmt(row))


def _shape_key(shape):
    if isinstance(shape, list) and len(shape) == 4 and all(isinstance(v, (int, float)) for v in shape):
        return tuple(int(v) for v in shape)
    if isinstance(shape, list) and len(shape) == 3 and all(isinstance(v, (int, float)) for v in shape):
        return tuple(int(v) for v in shape)
    return None


def _shape_items(shape):
    key = _shape_key(shape)
    if key is not None:
        return [shape]
    if isinstance(shape, list):
        return [item for item in shape if _shape_key(item) is not None]
    return []


def _top_level_items(layers: list[dict]) -> list[tuple[int, dict]]:
    top = []
    for item in layers:
        if not isinstance(item, dict):
            continue
        match = re.fullmatch(r"model\.(\d+)", item.get("path", ""))
        if match and item.get("depth") == 0:
            top.append((int(match.group(1)), item))
    top.sort(key=lambda pair: pair[0])
    return top


def _producer_path_for_top_level(idx: int, lookup: dict[str, dict]) -> str:
    base = f"model.{idx}"
    item = lookup.get(base, {})
    module_type = item.get("module_type")
    if module_type == "Conv":
        return f"{base}.conv"
    if module_type in {"C2f", "SPPF"}:
        return f"{base}.cv2.conv"
    return base


def _reuse_records(dump: dict) -> list[dict]:
    layers = dump.get("layers")
    if not isinstance(layers, list):
        raise ValueError("Missing layers in JSON dump")

    lookup = {item["path"]: item for item in layers if isinstance(item, dict) and "path" in item}
    records = []

    # Bottleneck residual: shortcut input is kept live and added after cv1/cv2.
    for item in layers:
        if not isinstance(item, dict) or item.get("module_type") != "Bottleneck" or not item.get("residual"):
            continue
        path = item.get("path", "")
        match = re.fullmatch(r"model\.(\d+)\.m\.(\d+)", path)
        if not match:
            continue
        top_idx = int(match.group(1))
        bottleneck_idx = int(match.group(2))
        if bottleneck_idx == 0:
            source_path = f"model.{top_idx}.cv1.conv"
            source_note = "C2f split shortcut branch"
        else:
            source_path = f"model.{top_idx}.m.{bottleneck_idx - 1}"
            source_note = "previous Bottleneck output"
        main_path = f"{path}.cv2.conv"
        records.append(
            {
                "source_idx": str(top_idx),
                "source": source_path,
                "source_fm": _format_shape(item.get("input_shape")),
                "consumer_idx": str(top_idx),
                "consumer": f"{path}.add",
                "consumer_type": "Add",
                "reason": f"residual shortcut ({source_note})",
            }
        )
        records.append(
            {
                "source_idx": str(top_idx),
                "source": main_path,
                "source_fm": _format_shape((lookup.get(main_path) or {}).get("output_shape")),
                "consumer_idx": str(top_idx),
                "consumer": f"{path}.add",
                "consumer_type": "Add",
                "reason": "residual main branch",
            }
        )

    # C2f internal concat: cv1 split outputs and Bottleneck outputs are concatenated before cv2.
    for idx, item in _top_level_items(layers):
        if item.get("module_type") != "C2f":
            continue
        base = f"model.{idx}"
        concat_path = f"{idx}.concat"
        cv1_conv = lookup.get(f"{base}.cv1.conv") or lookup.get(f"{base}.cv1")
        records.append(
            {
                "source_idx": str(idx),
                "source": f"{base}.cv1.conv",
                "source_fm": _format_shape((cv1_conv or {}).get("output_shape")),
                "consumer_idx": str(idx),
                "consumer": concat_path,
                "consumer_type": "Concat",
                "reason": "C2f split branches",
            }
        )
        for bottleneck_idx, bottleneck in _numeric_children(lookup, f"{base}.m", "Bottleneck"):
            source_path = (
                f"{base}.m.{bottleneck_idx}"
                if bottleneck.get("residual")
                else f"{base}.m.{bottleneck_idx}.cv2.conv"
            )
            records.append(
                {
                    "source_idx": str(idx),
                    "source": source_path,
                    "source_fm": _format_shape(bottleneck.get("output_shape")),
                    "consumer_idx": str(idx),
                    "consumer": concat_path,
                    "consumer_type": "Concat",
                    "reason": "C2f internal concat",
                }
            )

    # SPPF internal concat: cv1 and three max-pool outputs are concatenated before cv2.
    for idx, item in _top_level_items(layers):
        if item.get("module_type") != "SPPF":
            continue
        base = f"model.{idx}"
        cv1 = lookup.get(f"{base}.cv1.conv") or lookup.get(f"{base}.cv1")
        pool = lookup.get(f"{base}.m")
        for source, note, fm in [
            (f"{base}.cv1.conv", "SPPF cv1 branch", (cv1 or {}).get("output_shape")),
            (f"{base}.m", "SPPF maxpool branch x3", (pool or {}).get("output_shape")),
        ]:
            records.append(
                {
                    "source_idx": str(idx),
                    "source": source,
                    "source_fm": _format_shape(fm),
                    "consumer_idx": str(idx),
                    "consumer": f"{idx}.concat",
                    "consumer_type": "Concat",
                    "reason": note,
                }
            )

    # Top-level FPN/PAN concat: infer branch producers by matching branch shapes
    # against earlier top-level outputs. The source path reports the conv that
    # produced that top-level output when available.
    top_items = _top_level_items(layers)
    top_by_idx = dict(top_items)
    top_outputs = {idx: _shape_key(item.get("output_shape")) for idx, item in top_items}
    for idx, item in top_items:
        if item.get("module_type") != "Concat":
            continue
        used_sources = set()
        for branch_i, branch_shape in enumerate(_shape_items(item.get("input_shape"))):
            branch_key = _shape_key(branch_shape)
            candidates = [
                src_idx
                for src_idx, src_key in top_outputs.items()
                if src_idx < idx and src_key == branch_key and src_idx not in used_sources
            ]
            if not candidates:
                source_idx = "?"
                source_path = "unknown"
                source_fm = _format_shape(branch_shape)
            else:
                source_idx_int = max(candidates)
                used_sources.add(source_idx_int)
                source_idx = str(source_idx_int)
                source_path = _producer_path_for_top_level(source_idx_int, lookup)
                source_fm = _format_shape((top_by_idx[source_idx_int]).get("output_shape"))
            records.append(
                {
                    "source_idx": source_idx,
                    "source": source_path,
                    "source_fm": source_fm,
                    "consumer_idx": str(idx),
                    "consumer": item.get("path", f"model.{idx}"),
                    "consumer_type": "Concat",
                    "reason": f"top-level concat branch {branch_i}",
                }
            )

    return records


def print_reuse(dump: dict):
    records = _reuse_records(dump)
    forward = dump.get("forward_pass") or {}
    print(f"model_path: {dump.get('model_path')}")
    print(f"imgsz: {dump.get('imgsz')}  dummy_input_shape: {dump.get('dummy_input_shape')}")
    print(f"forward_success: {forward.get('success')}  error: {forward.get('error')}")
    print()

    headers = ["#", "src idx", "source", "source FM", "consumer idx", "consumer", "type", "reason"]
    rows = []
    for i, record in enumerate(records):
        rows.append(
            [
                str(i),
                record["source_idx"],
                _display_width(record["source"], 34),
                _display_width(record["source_fm"], 20),
                record["consumer_idx"],
                _display_width(record["consumer"], 24),
                record["consumer_type"],
                record["reason"],
            ]
        )

    widths = [len(h) for h in headers]
    for row in rows:
        for i, value in enumerate(row):
            widths[i] = max(widths[i], len(value))

    def fmt(row: list[str]) -> str:
        return "  ".join(value.rjust(widths[i]) if i in {0, 1, 4} else value.ljust(widths[i]) for i, value in enumerate(row))

    print(fmt(headers))
    print(fmt(["-" * width for width in widths]))
    for row in rows:
        print(fmt(row))


def main():
    parser = argparse.ArgumentParser(description="Parse a YOLO JSON dump into a granular layer list.")
    parser.add_argument(
        "log_path",
        type=str,
        help="Path to the .json file, or a .log path with a sibling .json dump",
    )
    parser.add_argument(
        "--ops",
        action="store_true",
        help="Print every operation from the JSON dump with top-level idx/path/shape.",
    )
    parser.add_argument(
        "--all-modules",
        action="store_true",
        help="With --ops, include container modules such as Conv/C2f/SPPF/Sequential.",
    )
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="Print inferred Conv/block outputs reused by later Add or Concat consumers.",
    )
    args = parser.parse_args()
    if args.ops:
        print_ops(_load_json_dump(args.log_path), include_containers=args.all_modules)
    elif args.reuse:
        print_reuse(_load_json_dump(args.log_path))
    else:
        print_layers(parse_yolo_log(args.log_path))


if __name__ == "__main__":
    main()
