"""Analyze a model or export a reusable SALF input profile."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
EXPERIMENT = ROOT / "CNN" / "Experiment"
sys.path.insert(0, str(EXPERIMENT / "Demand_Model"))

from model_adapters.edsr import build_edsr_x2_salf_profile
from salf.edsr_pipeline import run_edsr
from common.sweep_cache import write_json_atomic
from model_adapters.yolo import build_yolov8n_salf_profile


YOLO_PROFILES = {
    "224x224": "yolov8n_224_224_fused.json",
    "320x320": "yolov8n_320_320_fused.json",
    "640x640": "yolov8n_640_640_fused.json",
    "736x1280": "yolov8n_1280_720_ceil_fused.json",
    "1088x1920": "yolov8n_1920_1080_ceil_fused.json",
}


def edsr_x2(args, source, model_dir, height, width):
    profile = (json.loads(source.read_bytes()) if source else
               build_edsr_x2_salf_profile(input_height=height, input_width=width))
    if args.export_profile:
        write_json_atomic(args.export_profile, profile)
        return
    if args.tile_h != args.tile_w or args.tile_w % 2:
        raise ValueError("EDSR x2 requires an even, square tile")
    if not isinstance(profile, dict):
        raise ValueError("Expected a model profile JSON object")
    return run_edsr(profile, tile_h=args.tile_h, tile_w=args.tile_w,
                    fm_buffer_kb=args.fm_buffer_kb, model_dir=model_dir, out_dir=args.out_dir)


def write_yolo_profile(source, output):
    # Retain the detailed layers needed by the Detect and C2f cost models.
    detailed = json.loads(source.read_bytes())
    normalized = build_yolov8n_salf_profile(source)
    normalized["source"] = detailed.get("model_path") or source.name
    write_json_atomic(output, {**detailed, **normalized})


def yolov8n(args, source, model_dir, height, width):
    if args.weights:
        sys.path.insert(0, str(ROOT / "tools"))
        try:
            from export_yolov8n_profile import export_profile
        except ModuleNotFoundError as exc:
            raise ValueError("Install requirements-profile.txt in the YOLO export environment.") from exc
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / "profile.json"
            export_profile(args.weights, height, width, raw)
            write_yolo_profile(raw, args.export_profile)
        return
    if source is None:
        key = f"{height}x{width}"
        if key not in YOLO_PROFILES:
            raise ValueError(f"Bundled YOLOv8n resolutions: {', '.join(YOLO_PROFILES)}. "
                             "Use --profile for an exported resolution.")
        source = model_dir / "profiles" / YOLO_PROFILES[key]
    if args.export_profile:
        write_yolo_profile(source, args.export_profile)
        return
    if args.profile or args.yolo_profile:
        record = json.loads(source.read_bytes())
        if not isinstance(record, dict) or not record.get("layers"):
            raise ValueError("Expected a detailed YOLOv8n profile with layers")
        if record.get("schema_version") == "salf-profile-v1":
            normalized = build_yolov8n_salf_profile(source)
            if any(record.get(k) != normalized[k] for k in
                   ("model_family", "modules", "dependencies", "input_shape", "output_shape")):
                raise ValueError("YOLOv8n graph disagrees with its detailed layers")
    from salf.yolo_pipeline import run_yolov8n_pipeline
    return run_yolov8n_pipeline(
        source.resolve(), hardware_config=model_dir / "yolov8n_200mhz.json",
        tile_h=args.tile_h, tile_w=args.tile_w, fm_buffer_kb=args.fm_buffer_kb,
        stage4_timing_mode="analytical",
        objective="ema-opt", boundary_policy="conservative-dram", out_dir=args.out_dir,
    )


def local_model(args, source, model_dir, height, width):
    from salf.local_model import analyze_local, load_adapter, make_profile
    definition = json.loads((model_dir / "model.json").read_bytes())
    path = model_dir / "adapter.py"
    digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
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
                         fm_buffer_kb=args.fm_buffer_kb, exported=exported, out_dir=args.out_dir)


MODELS = {"yolov8n": ("640x640", yolov8n), "edsr_x2": ("1080x1920", edsr_x2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--model-dir", type=Path, help="Local directory with model.json and optional adapter.py")
    selection.add_argument("--model", choices=MODELS,
                        help="Model to analyze (default: yolov8n)")
    geometry = parser.add_mutually_exclusive_group()
    geometry.add_argument("--resolution", help="Input height x width (EDSR uses low-resolution input)")
    geometry.add_argument("--profile", type=Path, help="Previously exported profile for this model")
    geometry.add_argument("--yolo-profile", type=Path, help="YOLOv8n alias for --profile")
    parser.add_argument("--weights", type=Path, help="Local YOLOv8n .pt for --export-profile")
    parser.add_argument("--tile-h", type=int, default=16)
    parser.add_argument("--tile-w", type=int, default=16)
    parser.add_argument("--fm-buffer-kb", type=int, default=1024, help="FM capacity in KiB")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out-dir", type=Path, help="Run analysis into this directory")
    action.add_argument("--export-profile", type=Path, help="Write the model profile for reuse")
    args = parser.parse_args()
    if min(args.tile_h, args.tile_w, args.fm_buffer_kb) <= 0:
        parser.error("tile dimensions and FM capacity must be positive")
    args.model = "local" if args.model_dir else (args.model or "yolov8n")
    model_dir = args.model_dir.resolve() if args.model_dir else ROOT / "models" / args.model
    source = args.profile or args.yolo_profile
    if args.yolo_profile and args.model != "yolov8n":
        parser.error("--yolo-profile is for yolov8n. Use --profile for other models.")
    if args.weights and (args.model != "yolov8n" or not args.export_profile or source):
        parser.error("--weights requires yolov8n and --export-profile without an input profile")
    if args.export_profile and source:
        parser.error("Use --resolution when exporting a profile")
    default_resolution, handler = ("640x640", local_model) if args.model_dir else MODELS[args.model]
    resolution = args.resolution or default_resolution
    try:
        height, width = map(int, resolution.lower().split("x"))
        if min(height, width) <= 0:
            raise ValueError
    except ValueError:
        parser.error("--resolution must be positive HEIGHTxWIDTH")
    try:
        result = handler(args, source, model_dir, height, width)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Cannot process {args.model}: {exc}\n")
    if args.export_profile:
        print(f"Saved {args.export_profile}")
        return
    summary = result["summary"]
    print(f"External Feature Map reads + writes: {summary['stage4_activation_ema_B']:,} Byte/frame")
    print(f"Peak Feature Map buffer: {summary['stage4_peak_live_buffer_B']:,} / {args.fm_buffer_kb * 1024:,} Byte")
    print(f"Results: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
