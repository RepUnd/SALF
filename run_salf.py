"""Analyze a model or export a reusable SALF input profile."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "demand_model"))

from common.sweep_cache import write_json_atomic
from salf.local_model import MODEL_DIRECTORIES, load_adapter, resolve_model_path
from salf.run_state import buffer_peak_label, peak_reserved_buffer_bytes


def local_model(args, source, model_dir, height, width, definition, digest):
    from salf.local_model import analyze_local, make_profile
    exported = None
    if source:
        exported = json.loads(source.read_bytes())
        shape = exported.get("input_shape") if isinstance(exported, dict) else None
        if not isinstance(shape, list) or len(shape) != 4 or any(type(v) is not int or v < 1 for v in shape):
            raise ValueError("Expected a local model profile with a positive NCHW input_shape")
        height, width = shape[-2:]
    if args.export_profile:
        profile = make_profile(definition, height, width, load_adapter(model_dir, digest))
        write_json_atomic(args.export_profile, profile)
        return
    return analyze_local(definition, model_dir=model_dir, adapter_digest=digest, height=height,
                         width=width, tile_h=args.tile_h, tile_w=args.tile_w,
                         fm_buffer_kb=args.fm_buffer_kib, exported=exported, out_dir=args.out_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--model-dir", type=Path, help="Local directory with model.json and optional adapter.py")
    selection.add_argument("--model", choices=tuple(MODEL_DIRECTORIES),
                        help="Model to analyze (default: yolov8n)")
    geometry = parser.add_mutually_exclusive_group()
    geometry.add_argument("--resolution", help="Input height x width (EDSR uses low-resolution input)")
    geometry.add_argument("--profile", type=Path, help="Previously exported profile for this model")
    geometry.add_argument("--yolo-profile", type=Path, help="YOLOv8n alias for --profile")
    parser.add_argument("--weights", type=Path, help="Local YOLOv8n .pt for --export-profile")
    parser.add_argument("--tile-h", type=int, default=16)
    parser.add_argument("--tile-w", type=int, default=16)
    parser.add_argument("--fm-buffer-kib", "--fm-buffer-kb", type=int, default=1024, help="FM capacity in KiB")
    parser.add_argument("--overlap-policy", choices=("mixed", "homo-ic", "homo-ii"), default="mixed",
                        help="YOLOv8n fusion policies allowed during partition selection (default: mixed)")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out-dir", type=Path, help="Run analysis into this directory")
    action.add_argument("--export-profile", type=Path, help="Write the model profile for reuse")
    args = parser.parse_args()
    args.fm_buffer_kb = args.fm_buffer_kib  # Compatibility with user-owned adapters.
    if min(args.tile_h, args.tile_w, args.fm_buffer_kib) <= 0:
        parser.error("tile dimensions and FM capacity must be positive")
    model = args.model or "yolov8n"
    bundled = ROOT / "models" / MODEL_DIRECTORIES[model]
    model_dir = resolve_model_path(args.model_dir or bundled)
    try:
        definition = json.loads((model_dir / "model.json").read_bytes())
        if not isinstance(definition, dict) or definition.get("schema_version") != 1:
            raise ValueError("Expected model.json with schema_version 1")
        pipeline = definition.get("pipeline", "local")
        if pipeline not in ("local", "adapter"):
            raise ValueError(f"Unknown pipeline {pipeline!r}")
        path = model_dir / "adapter.py"
        digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        if pipeline == "adapter":
            handler = getattr(load_adapter(model_dir, digest), "run", None)
            if not callable(handler):
                raise ValueError("The model directory requires adapter.py with a callable run entry point")
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Cannot load {model_dir}: {exc}\n")
    source = args.profile or args.yolo_profile
    if source is not None:
        source = resolve_model_path(source)
    supports_checkpoint = pipeline == "adapter" and definition.get("yolo_checkpoint") is True
    if args.overlap_policy != "mixed" and (not definition.get("homogeneous_policy_search") or args.export_profile):
        parser.error("Homogeneous policy selection requires a supported analysis model and --out-dir")
    if args.yolo_profile and not supports_checkpoint:
        parser.error("--yolo-profile is for yolov8n. Use --profile for other models.")
    if args.weights and (not supports_checkpoint or not args.export_profile or source):
        parser.error("--weights requires yolov8n and --export-profile without an input profile")
    if args.export_profile and source:
        parser.error("Use --resolution when exporting a profile")
    resolution = args.resolution or definition.get("default_resolution", "640x640")
    try:
        height, width = map(int, resolution.lower().split("x"))
        if min(height, width) <= 0:
            raise ValueError
    except (ValueError, AttributeError):
        parser.error("--resolution must be positive HEIGHTxWIDTH")
    try:
        if pipeline == "adapter":
            result = handler(args, source, model_dir, height, width, definition)
        else:
            result = local_model(args, source, model_dir, height, width, definition, digest)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Cannot process {model_dir.name}: {exc}\n")
    if args.export_profile:
        print(f"Saved {args.export_profile}")
        return
    summary = result["summary"]
    print(f"External Feature Map reads + writes: {summary['stage4_activation_ema_B']:,} Byte/frame")
    print(f"{buffer_peak_label(summary)}: {peak_reserved_buffer_bytes(summary):,} / {args.fm_buffer_kib * 1024:,} Byte")
    print(f"Results: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
