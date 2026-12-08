"""SALF directory entry point for YOLOv8n."""
import json
import tempfile
from pathlib import Path

from model_adapters.yolo import build_yolov8n_salf_profile
from common.sweep_cache import write_json_atomic


def write_yolo_profile(source, output):
    # Retain the detailed layers needed by the Detect and C2f cost models.
    detailed = json.loads(source.read_bytes())
    normalized = build_yolov8n_salf_profile(source)
    normalized["source"] = detailed.get("model_path") or source.name
    write_json_atomic(output, {**detailed, **normalized})


def run(args, source, model_dir, height, width, definition):
    profiles = definition["profiles"]
    if args.weights:
        try:
            from tools.export_yolov8n_profile import export_profile
        except ModuleNotFoundError as exc:
            raise ValueError("Install requirements-profile.txt in the YOLO export environment.") from exc
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / "profile.json"
            export_profile(args.weights, height, width, raw, reference=model_dir / "profiles" / profiles["640x640"])
            write_yolo_profile(raw, args.export_profile)
        return
    if source is None:
        key = f"{height}x{width}"
        if key not in profiles:
            raise ValueError(f"Bundled YOLOv8n resolutions: {', '.join(profiles)}. "
                             "Use --profile for an exported resolution.")
        source = model_dir / "profiles" / profiles[key]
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
        source.resolve(), hardware_config=model_dir / definition["hardware_config"],
        tile_h=args.tile_h, tile_w=args.tile_w, fm_buffer_kb=args.fm_buffer_kb,
        stage4_timing_mode="analytical",
        objective="ema-opt", boundary_policy="conservative-dram", out_dir=args.out_dir,
    )
