"""Check input to Stage 1 before running a tile or buffer analysis."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "demand_model"))

from salf.local_model import load_adapter, make_profile, resolve_model_path


def check(model_dir, source, resolution):
    definition = json.loads((model_dir / "model.json").read_bytes())
    if not isinstance(definition, dict) or definition.get("schema_version") != 1:
        raise ValueError("Expected model.json with schema_version 1")
    profile = json.loads(source.read_bytes()) if source else None
    if source and not isinstance(profile, dict):
        raise ValueError("Expected a JSON profile object")
    path = model_dir / "adapter.py"
    digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    adapter = load_adapter(model_dir, digest)
    pipeline = definition.get("pipeline", "local")
    if pipeline == "local":
        if source is None:
            try:
                height, width = map(int, resolution.lower().split("x"))
            except ValueError as exc:
                raise ValueError("Expected positive HEIGHTxWIDTH") from exc
            if min(height, width) < 1:
                raise ValueError("Expected positive HEIGHTxWIDTH")
            make_profile(definition, height, width, adapter)
            return
        shape = profile.get("input_shape")
        if not isinstance(shape, list) or len(shape) != 4 or any(type(n) is not int or n < 1 for n in shape):
            raise ValueError("Expected an exported local profile with positive NCHW input_shape")
        expected = make_profile(definition, *shape[-2:], adapter)
        if profile != expected:
            raise ValueError("Exported profile disagrees with local model definition")
    elif pipeline == "adapter":
        if source is None:
            raise ValueError("Adapter-based models require --profile")
        hook = getattr(adapter, "check_profile", None)
        if not callable(hook):
            raise ValueError("This model adapter has no check_profile(profile, source) rule")
        hook(profile, source)
    else:
        raise ValueError(f"Unknown pipeline {pipeline!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="Trusted SALF model directory")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--profile", type=Path, help="Input profile JSON")
    inputs.add_argument("--resolution", help="Check a declarative model.json at HEIGHTxWIDTH")
    args = parser.parse_args()
    try:
        check(resolve_model_path(args.model_dir), resolve_model_path(args.profile) if args.profile else None, args.resolution)
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        parser.exit(1, f"Profile check failed: {exc}\n")
    print(f"Profile check passed: {args.profile or args.model_dir / 'model.json'}")


if __name__ == "__main__":
    main()
