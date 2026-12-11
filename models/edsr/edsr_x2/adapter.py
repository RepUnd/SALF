"""SALF directory entry point for EDSR-x2."""
import json
from models.edsr.edsr_x2.profiling.profile import build_edsr_x2_salf_profile
from models.edsr.edsr_x2.analysis.pipeline import check_edsr_profile, run_edsr
from common.sweep_cache import write_json_atomic


def check_profile(profile, source):
    check_edsr_profile(profile)


def run(args, source, model_dir, height, width, definition):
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
                    fm_buffer_kb=args.fm_buffer_kib, model_dir=model_dir, out_dir=args.out_dir)
