"""Export a detailed YOLOv8n profile from a local checkpoint and an input shape."""
import argparse
from collections import defaultdict
import contextlib
import json
import logging
import os
from pathlib import Path
import tempfile

import torch
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.utils import LOGGER

def format_shape(shape):
    if isinstance(shape, list):
        return str(shape)
    if isinstance(shape, dict):
        return str({k: v for k, v in shape.items()})
    return str(shape)

def normalize_value(value):
    if isinstance(value, torch.Size):
        return list(value)
    if isinstance(value, tuple):
        return [normalize_value(v) for v in value]
    if isinstance(value, list):
        return [normalize_value(v) for v in value]
    if isinstance(value, dict):
        return {k: normalize_value(v) for k, v in value.items()}
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return str(value)


def extract_tensor_shapes(data):
    if torch.is_tensor(data):
        return list(data.shape)
    if isinstance(data, (list, tuple)):
        shapes = [extract_tensor_shapes(item) for item in data]
        shapes = [shape for shape in shapes if shape is not None]
        if not shapes:
            return None
        return shapes[0] if len(shapes) == 1 else shapes
    if isinstance(data, dict):
        shapes = {k: extract_tensor_shapes(v) for k, v in data.items()}
        shapes = {k: v for k, v in shapes.items() if v is not None}
        return shapes or None
    return None


def derive_json_path(log_file):
    if not log_file:
        return None
    root, _ = os.path.splitext(log_file)
    return f"{root}.json"


def extract_module_metadata(module):
    metadata = {}
    for attr in ("kernel_size", "stride", "padding", "dilation"):
        if hasattr(module, attr):
            metadata[attr] = normalize_value(getattr(module, attr))
    for attr in ("groups", "in_channels", "out_channels", "num_features"):
        if hasattr(module, attr):
            metadata[attr] = normalize_value(getattr(module, attr))
    if isinstance(module, nn.Upsample):
        metadata["scale_factor"] = normalize_value(module.scale_factor)
        metadata["mode"] = module.mode
    if hasattr(module, "upscale_factor"):
        metadata["upscale_factor"] = normalize_value(module.upscale_factor)
    return metadata


def resolve_top_level_sources(module_index, from_spec):
    """Resolve Ultralytics ``m.f`` entries to absolute top-level indices."""
    values = from_spec if isinstance(from_spec, (list, tuple)) else [from_spec]
    sources = []
    for value in values:
        if value is None:
            continue
        source = int(value)
        if source == -1:
            if module_index == 0:
                continue
            source = module_index - 1
        elif source < 0:
            source = module_index + source
        if source < 0 or source >= module_index:
            raise ValueError(
                f"Invalid top-level source {value} for module {module_index}"
            )
        if source not in sources:
            sources.append(source)
    return sources


def iter_children_in_forward_order(module):
    """Return child modules in a forward-aware order for common YOLO composite blocks."""
    children = list(module.named_children())
    if not children:
        return children

    forward_orders = {
        "C1": ["cv1", "m"],
        "C2": ["cv1", "m", "cv2"],
        "C2f": ["cv1", "m", "cv2"],
        "C3": ["cv1", "m", "cv2", "cv3"],
        "C3x": ["cv1", "m", "cv2", "cv3"],
        "RepC3": ["cv1", "m", "cv2", "cv3"],
        "SPP": ["cv1", "m", "cv2"],
        "SPPF": ["cv1", "m", "cv2"],
    }

    order = forward_orders.get(module.__class__.__name__)
    if not order:
        return children

    child_map = dict(children)
    ordered = []
    seen = set()

    for name in order:
        if name in child_map:
            ordered.append((name, child_map[name]))
            seen.add(name)

    for name, child in children:
        if name not in seen:
            ordered.append((name, child))

    return ordered


def dump_architecture(model_path="yolov8n.pt", log_file=None, imgsz=640, json_file=None):
    """
    Load a YOLOv8 model and dump its granular architecture information (recursive layers, FM info, stride, residuals).
    """
    json_file = json_file or derive_json_path(log_file)

    # Create a local logger handler if log_file is specified
    file_handler = None
    if log_file:
        print(f"Directing output to: {log_file}")
        file_handler = logging.FileHandler(log_file, mode='w', encoding='utf-8')
        file_handler.setFormatter(logging.Formatter("%(message)s"))
        LOGGER.addHandler(file_handler)
    if json_file:
        print(f"Directing JSON output to: {json_file}")

    try:
        with contextlib.ExitStack() as stack:
            if log_file:
                # Use append mode since logger already wrote some info
                f = stack.enter_context(open(log_file, 'a', encoding='utf-8'))
                stack.enter_context(contextlib.redirect_stdout(f))

            print(f"Loading YOLOv8 model: {model_path}")
            model = YOLO(model_path)
            model.model.eval()
            model.model.fuse(verbose=False)
            
            # Prepare dummy input for FM extraction
            if isinstance(imgsz, int):
                imgsz = (imgsz, imgsz)
            elif isinstance(imgsz, (list, tuple)) and len(imgsz) == 2:
                imgsz = tuple(imgsz)
            else:
                imgsz = (640, 640) # Fallback
            dummy_input = torch.zeros(1, 3, *imgsz)
            
            # Store per-call input/output shapes to handle shared modules.
            call_history = defaultdict(list)

            def hook_fn(module, input, output):
                call_history[id(module)].append({
                    "input_shape": extract_tensor_shapes(input),
                    "output_shape": extract_tensor_shapes(output) or "Complex Output",
                })

            # Register hooks for ALL modules once
            hooks = []
            for m in model.model.modules():
                hooks.append(m.register_forward_hook(hook_fn))

            print(f"Running forward pass with dummy input {list(dummy_input.shape)}...")
            forward_error = None
            try:
                with torch.no_grad():
                    model.model(dummy_input)
            except Exception as e:
                forward_error = str(e)
                print(f"Forward pass failed: {e}")
            finally:
                for h in hooks:
                    h.remove()

            print("\n" + "="*170)
            print(f"{'INDEX':>5} {'RES':<4} {'NAME':<45} {'STRIDE':>8} {'PARAMS':>12}  {'MODULE':<45} {'OUTPUT SHAPE':<30}")
            print("-" * 170)
            
            seen_counts = defaultdict(int)
            json_layers = []

            def get_stride(module):
                """Helper to extract stride from various module types."""
                if hasattr(module, "stride"):
                    s = module.stride
                    return s[0] if isinstance(s, (list, tuple)) else s
                for attr in ["conv", "cv1", "cv2"]:
                    m = getattr(module, attr, None)
                    if m and hasattr(m, "stride"):
                        s = m.stride
                        return s[0] if isinstance(s, (list, tuple)) else s
                return "-"

            def print_recursive(
                module,
                name,
                depth=0,
                top_idx=None,
                module_path=None,
                shortcut_depths=None,
                source_module_ids=None,
                raw_from=None,
            ):
                if shortcut_depths is None:
                    shortcut_depths = set()

                # Calculate internal params
                params = sum(p.numel() for p in module.parameters())
                trainable_params = sum(p.numel() for p in module.parameters() if p.requires_grad)
                
                # Get the correct shape from history
                calls = call_history.get(id(module), [])
                count = seen_counts[id(module)]
                if count < len(calls):
                    call = calls[count]
                    i_shape = call.get("input_shape")
                    o_shape = call.get("output_shape")
                    seen_counts[id(module)] += 1
                else:
                    i_shape = None
                    o_shape = "N/A"
                
                m_type = module.__class__.__name__
                stride = get_stride(module)
                
                # Check for residual connection (v8 uses 'add' in Bottleneck)
                is_shortcut = getattr(module, 'add', False)
                res_marker = "⊕" if is_shortcut else " "
                
                # Residual path indicator
                res_path = ""
                for d in range(depth):
                    if d in shortcut_depths:
                        res_path += "┊ "
                    else:
                        res_path += "  "
                
                # Format line
                idx_str = str(top_idx) if top_idx is not None else ""
                display_name = res_path + name
                
                print(f"{idx_str:>5} {res_marker:<4} {display_name:<45} {str(stride):>8} {params:>12.0f}  {m_type:<45} {format_shape(o_shape):<30}")

                layer_record = {
                    "index": top_idx,
                    "name": name,
                    "display_name": display_name,
                    "path": module_path or name,
                    "depth": depth,
                    "module_type": m_type,
                    "params": int(params),
                    "trainable_params": int(trainable_params),
                    "residual": bool(is_shortcut),
                    "stride": normalize_value(stride),
                    "input_shape": normalize_value(i_shape),
                    "output_shape": normalize_value(o_shape if o_shape != "N/A" else None),
                    "attributes": extract_module_metadata(module),
                }
                if depth == 0:
                    layer_record["source_module_ids"] = source_module_ids or []
                    layer_record["raw_from"] = normalize_value(raw_from)
                json_layers.append(layer_record)
                
                # Recurse into children
                new_shortcut_depths = shortcut_depths.copy()
                if is_shortcut:
                    new_shortcut_depths.add(depth)
                    
                for child_name, child_module in iter_children_in_forward_order(module):
                    child_path = f"{module_path}.{child_name}" if module_path else child_name
                    print_recursive(
                        child_module,
                        child_name,
                        depth + 1,
                        module_path=child_path,
                        shortcut_depths=new_shortcut_depths,
                    )

            # Iterate over top-level layers
            for i, m in enumerate(model.model.model):
                raw_from = getattr(m, "f", -1)
                source_module_ids = resolve_top_level_sources(i, raw_from)
                print_recursive(
                    m,
                    f"Layer {i}",
                    depth=0,
                    top_idx=i,
                    module_path=f"model.{i}",
                    source_module_ids=source_module_ids,
                    raw_from=raw_from,
                )
                print("-" * 170)

            print("\n" + "="*50)
            print("Summary from model.info()")
            print("="*50)
            try:
                model.info(detailed=False, verbose=True, imgsz=imgsz)
            except TypeError as e:
                if "imgsz" not in str(e):
                    raise
                model.info(detailed=False, verbose=True)

            if json_file:
                top_level_dependencies = [
                    {
                        "source": f"M{source_id}",
                        "target": f"M{int(layer['index'])}",
                        "source_output_index": 0,
                        "target_input_index": input_index,
                    }
                    for layer in json_layers
                    if layer.get("depth") == 0
                    for input_index, source_id in enumerate(
                        layer.get("source_module_ids", [])
                    )
                ]
                payload = {
                    "schema_version": 2,
                    "model_family": "yolo",
                    "dependency_source": "model-definition-explicit",
                    "model_path": str(model_path),
                    "imgsz": list(imgsz),
                    "dummy_input_shape": list(dummy_input.shape),
                    "forward_pass": {
                        "success": forward_error is None,
                        "error": forward_error,
                    },
                    "total_params": int(sum(p.numel() for p in model.model.parameters())),
                    "trainable_params": int(sum(p.numel() for p in model.model.parameters() if p.requires_grad)),
                    "dependencies": top_level_dependencies,
                    "layers": json_layers,
                }
                with open(json_file, "w", encoding="utf-8") as jf:
                    json.dump(payload, jf, indent=2)

    finally:
        if file_handler:
            LOGGER.removeHandler(file_handler)
            file_handler.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        export_profile(args.weights, args.height, args.width, args.output)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Saved {args.output}")


def export_profile(weights, height, width, output, *, reference=None):
    if not weights.is_file() or weights.suffix != ".pt":
        raise ValueError("--weights must point to an existing YOLOv8n .pt checkpoint")
    if min(height, width) <= 0:
        raise ValueError("input dimensions must be positive")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        candidate = Path(temporary) / "profile.json"
        dump_architecture(str(weights), imgsz=(height, width), json_file=candidate)
        profile = json.loads(candidate.read_text())
        if not profile["forward_pass"]["success"]:
            raise ValueError(f"Forward pass failed: {profile['forward_pass']['error']}\n")
        reference = reference or (Path(__file__).resolve().parents[1] / "models/yolov8n/profiles"
                     / "yolov8n_640_640_fused.json")
        def signature(record):
            return [(row["path"], row["module_type"], row["params"], row.get("source_module_ids"))
                    for row in record["layers"]]
        if signature(profile) != signature(json.loads(reference.read_text())):
            raise ValueError("Checkpoint differs from the bundled YOLOv8n architecture.\n")
        candidate.replace(output)


if __name__ == "__main__":
    main()
