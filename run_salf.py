"""Run YOLOv8n module-level SALF with analytical Stage 4 timing."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
EXPERIMENT = ROOT / "CNN" / "Experiment"
sys.path.insert(0, str(EXPERIMENT / "Demand_Model"))

from salf.yolo_pipeline import run_yolov8n_pipeline


MODEL_RUNNERS = {"yolov8n": run_yolov8n_pipeline}


YOLO_PROFILES = {
    "224x224": "yolov8n_224_224_fused.json",
    "320x320": "yolov8n_320_320_fused.json",
    "640x640": "yolov8n_640_640_fused.json",
    "736x1280": "yolov8n_1280_720_ceil_fused.json",
    "1088x1920": "yolov8n_1920_1080_ceil_fused.json",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_RUNNERS, default="yolov8n",
                        help="Model to analyze (default: yolov8n)")
    geometry = parser.add_mutually_exclusive_group()
    geometry.add_argument("--resolution", choices=YOLO_PROFILES, default="640x640",
                          help="Effective input height x width after padding (default: 640x640)")
    geometry.add_argument("--yolo-profile", type=Path,
                          help="Detailed YOLOv8n profile defining the input geometry")
    parser.add_argument("--tile-h", type=int, default=16)
    parser.add_argument("--tile-w", type=int, default=16)
    parser.add_argument("--fm-buffer-kb", type=int, default=1024, help="FM capacity in KiB")
    parser.add_argument("--minimum-fps", type=float, default=0.0,
                        help="Optional modeled throughput threshold for the configured accelerator (default: disabled)")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if min(args.tile_h, args.tile_w, args.fm_buffer_kb) <= 0:
        parser.error("tile dimensions and FM capacity must be positive")
    if not 0 <= args.minimum_fps < float("inf"):
        parser.error("minimum FPS must be finite and nonnegative")
    model_dir = ROOT / "models" / args.model
    profile = args.yolo_profile or model_dir / "profiles" / YOLO_PROFILES[args.resolution]
    result = MODEL_RUNNERS[args.model](
        profile.resolve(), hardware_config=model_dir / "yolov8n_200mhz.json",
        tile_h=args.tile_h, tile_w=args.tile_w, fm_buffer_kb=args.fm_buffer_kb,
        minimum_fps=args.minimum_fps, stage4_timing_mode="analytical",
        objective="ema-opt", boundary_policy="conservative-dram", out_dir=args.out_dir,
    )
    summary = result["summary"]
    print(f"Activation EMA: {summary['stage4_activation_ema_B']:,} Byte")
    print(f"Peak FM buffer: {summary['stage4_peak_live_buffer_B']:,} / {args.fm_buffer_kb * 1024:,} Byte")
    print(f"Results: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
