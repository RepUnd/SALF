"""SALF directory entry point for YOLOv8n."""
import json
import tempfile
from pathlib import Path

from models.yolov8.yolov8n.profiling.profile import build_yolov8n_salf_profile
from common.sweep_cache import write_json_atomic


def write_yolo_profile(source, output):
    # Retain the detailed layers needed by the Detect and C2f cost models.
    detailed = json.loads(source.read_bytes())
    normalized = build_yolov8n_salf_profile(source)
    normalized["source"] = detailed.get("model_path") or source.name
    write_json_atomic(output, {**detailed, **normalized})


def check_detailed_profile(record, source):
    if not isinstance(record, dict) or not record.get("layers"):
        raise ValueError("Expected a detailed YOLOv8n profile with layers")
    if record.get("schema_version") == "salf-profile-v1":
        normalized = build_yolov8n_salf_profile(source)
        if any(record.get(k) != normalized[k] for k in
               ("model_family", "modules", "dependencies", "input_shape", "output_shape")):
            raise ValueError("YOLOv8n graph disagrees with its detailed layers")


def check_profile(profile, source):
    from salf.stage1.module_screening import build_module_screening_report
    from salf.flat_op.yolov8n import build_yolov8n_flat_op_profile

    if not profile.get("layers"):
        raise ValueError("Expected detailed layer records for YOLOv8n")
    report = build_module_screening_report(profile, source=str(source))
    problems = []
    for row in report["modules"]:
        if row["structural_support"] == "supported":
            continue
        mid = row["module_id"]
        problems.append(f"{mid} ({row['module_type']}): {', '.join(row['reason_codes'])}: "
                        + "; ".join(row["reasons"]))
        if "unsupported-module-type" in row["reason_codes"]:
            prefix = f"model.{mid[1:]}."
            children = [f"{layer['path']} ({layer.get('module_type', '?')})"
                        for layer in profile["layers"] if layer.get("path", "").startswith(prefix)]
            problems.append("  Recorded children: " + (", ".join(children) if children else "none"))
    if problems:
        raise ValueError("\n" + "\n".join(problems))
    check_detailed_profile(profile, source)
    build_yolov8n_flat_op_profile(profile, source_path=str(source))


def run(args, source, model_dir, height, width, definition):
    profiles = definition["profiles"]
    if args.weights:
        try:
            from models.yolov8.yolov8n.profiling.export_yolov8n_profile import export_profile
        except ModuleNotFoundError as exc:
            raise ValueError("Install requirements.txt in the YOLO export environment.") from exc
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
        check_detailed_profile(record, source)
    from models.yolov8.yolov8n.analysis.pipeline import run_yolov8n_pipeline
    return run_yolov8n_pipeline(
        source.resolve(), tile_h=args.tile_h, tile_w=args.tile_w,
        fm_buffer_kb=args.fm_buffer_kib, out_dir=args.out_dir, overlap_policy=args.overlap_policy,
    )
