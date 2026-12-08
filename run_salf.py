"""Run YOLOv8n module-level SALF with analytical Stage 4 timing."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
EXPERIMENT = ROOT / "CNN" / "Experiment"
MODEL_DIR = ROOT / "models" / "yolov8n"
sys.path.insert(0, str(EXPERIMENT / "Demand_Model"))

from salf.yolo_pipeline import run_yolov8n_pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yolo-profile", type=Path, default=MODEL_DIR /
                        "profiles/yolov8n_640_640_fused.json",
                        help="Detailed YOLOv8n profile defining the input geometry")
    parser.add_argument("--tile-h", type=int, default=16)
    parser.add_argument("--tile-w", type=int, default=16)
    parser.add_argument("--fm-buffer-kb", type=int, default=1024, help="FM capacity in KiB")
    parser.add_argument("--minimum-fps", type=float, default=30.0)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if min(args.tile_h, args.tile_w, args.fm_buffer_kb) <= 0:
        parser.error("tile dimensions and FM capacity must be positive")
    if not 0 <= args.minimum_fps < float("inf"):
        parser.error("minimum FPS must be finite and nonnegative")
    result = run_yolov8n_pipeline(
        args.yolo_profile.resolve(), hardware_config=MODEL_DIR / "yolov8n_200mhz.json",
        tile_h=args.tile_h, tile_w=args.tile_w, fm_buffer_kb=args.fm_buffer_kb,
        minimum_fps=args.minimum_fps, stage4_timing_mode="analytical",
        objective="ema-opt", boundary_policy="conservative-dram", out_dir=args.out_dir,
    )
    summary = result["summary"]
    print(f"Activation EMA: {summary['stage4_activation_ema_B']:,} B")
    print(f"Stage 4: {summary['stage4_total_cycles']:,} cycles, {summary['stage4_fps']:.3f} modeled FPS")
    print(f"Results: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
