"""Local single-input model descriptors and optional model-owned rules."""
import hashlib
import json
from math import prod
from pathlib import Path
from types import ModuleType
from collections import defaultdict

from common.sweep_cache import write_json_atomic
from salf.run_state import tracked_run
from salf.stage1.segments import contiguous_segments, reject_stage1, screen_segments
from segment_level.stage2.segment_resource_feasibility import BufferDecision, evaluate_segment_strategies


class UnsupportedStructure(ValueError):
    def __init__(self, message, module=None):
        super().__init__(message)
        self.module = module


MODEL_DIRECTORIES = {
    "yolov8n": "yolov8/yolov8n",
    "edsr_x2": "edsr/edsr_x2",
    "resnet50": "resnet/resnet50",
}


def resolve_model_path(path):
    """Resolve current paths and legacy model directories or profile files."""
    path = Path(path).resolve()
    models = Path(__file__).resolve().parents[2] / "models"
    for model, directory in MODEL_DIRECTORIES.items():
        old = models / model
        if path == old and not (old / "model.json").is_file():
            return models / directory
        if path.is_relative_to(old) and not path.exists():
            return models / directory / path.relative_to(old)
    return path


def load_adapter(model_dir, digest):
    adapter = ModuleType("salf_local_adapter")
    if digest:
        path = model_dir / "adapter.py"
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Local adapter changed during analysis. Retry the run.")
        adapter.__file__ = str(path)
        exec(compile(data, str(path), "exec"), adapter.__dict__)
    return adapter


def positive_integer(value, field):
    if type(value) is not int or value < 1:
        raise ValueError(f"{field} must be a positive integer")
    return value


def module_shape(module, inputs, adapter):
    kind = module["type"]
    if kind in {"ReLU", "Add", "Conv1x1"}:
        if len(inputs) != (2 if kind == "Add" else 1) or any(v != inputs[0] for v in inputs):
            raise ValueError(f"{kind} requires matching input shape(s) and the correct number of inputs")
        allowed = {"id", "type", "inputs"}
        if kind == "Conv1x1":
            allowed.add("out_channels")
        if set(module) - allowed:
            raise UnsupportedStructure(f"unsupported {kind} attributes: {sorted(set(module) - allowed)}")
        channels = positive_integer(module.get("out_channels"), "out_channels") if kind == "Conv1x1" else inputs[0][1]
        return [1, channels, *inputs[0][2:]]
    hook = getattr(adapter, "output_shape", None)
    shape = hook(module, inputs) if hook else None
    if shape is None:
        raise UnsupportedStructure(f"missing output_shape rule for {kind}")
    if (not isinstance(shape, list) or len(shape) != 4 or shape[0] != 1
            or any(type(v) is not int or v < 1 for v in shape)):
        raise ValueError("output_shape must return a positive batch-one NCHW shape")
    return shape


def make_profile(definition, height, width, adapter):
    if not isinstance(definition, dict) or definition.get("schema_version") != 1:
        raise ValueError("expected local model schema_version 1")
    unknown = definition.keys() - {"schema_version", "name", "input_channels", "modules", "atomic_groups"}
    if unknown:
        raise UnsupportedStructure(f"unsupported model fields: {sorted(unknown)}")
    name = definition.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("model name must be a nonempty string")
    specs = definition.get("modules")
    if not isinstance(specs, list) or not specs:
        raise ValueError("provide a nonempty modules list in execution order")
    channels = positive_integer(definition.get("input_channels"), "input_channels")
    shapes = {"input": [1, channels, height, width]}
    modules, edges = [], []
    for spec in specs:
        if not isinstance(spec, dict):
            raise ValueError("each module must be an object")
        mid = spec.get("id")
        if not isinstance(mid, str) or not mid.isidentifier() or mid in shapes:
            raise ValueError(f"invalid or duplicate module id {mid!r}")
        sources = spec.get("inputs")
        if (not isinstance(sources, list) or not sources
                or any(not isinstance(src, str) or src not in shapes for src in sources)):
            raise ValueError(f"{mid}: inputs must name input or earlier modules: {sources}")
        inputs = [shapes[src] for src in sources]
        if not isinstance(spec.get("type"), str):
            raise ValueError(f"{mid}: missing module type")
        try:
            shapes[mid] = module_shape(spec, inputs, adapter)
        except UnsupportedStructure as exc:
            raise UnsupportedStructure(f"{mid} ({spec['type']}): {exc}", mid) from exc
        except ValueError as exc:
            raise ValueError(f"{mid} ({spec['type']}): {exc}") from exc
        external = {}
        for port, src in enumerate(sources):
            if src == "input":
                external[str(port)] = "input"
            else:
                edges.append(dict(source=src, target=mid, target_input_index=port))
        modules.append(dict(id=mid, module_type=spec["type"], input_shapes=inputs,
                            output_shapes=[shapes[mid]], external_inputs=external, definition=spec))
    ids = [m["id"] for m in modules]
    sinks = set(ids) - {e["source"] for e in edges}
    if sinks != {ids[-1]}:
        raise UnsupportedStructure(f"local model requires a single output module, found {sorted(sinks)}")
    groups = definition.get("atomic_groups", [])
    if not isinstance(groups, list):
        raise ValueError("atomic_groups must contain ordered module groups")
    for group in groups:
        if (not isinstance(group, list) or not group or group[0] not in ids
                or ids[ids.index(group[0]):ids.index(group[0]) + len(group)] != group):
            raise ValueError(f"invalid atomic group: {group}")
    return dict(schema_version="salf-profile-v1", model_family="local", model_name=name,
                input_shape=shapes["input"], output_shape=shapes[modules[-1]["id"]],
                activation_precision_bits=8, modules=modules, dependencies=edges, atomic_groups=groups)


def cost_segment(profile, candidate, modules, shapes, adapter, tile_h, tile_w):
    hook = getattr(adapter, "cost_segment", None)
    values = hook(profile, candidate, tile_h, tile_w) if hook else None
    if values is None:
        for mid in candidate["modules"]:
            kind = modules[mid]["module_type"]
            if kind not in {"Add", "Conv1x1", "ReLU"}:
                raise ValueError(f"Stage 2 unsupported: {mid} ({kind}) needs a cost_segment rule")
        tensors = [*candidate["inputs"], *(f"{m}:0" for m in candidate["modules"])]
        # Each distinct tile has a reserved slot for the duration of the segment.
        peak = sum(c * min(h, tile_h) * min(w, tile_w)
                   for _, c, h, w in (shapes[t] for t in tensors))
        values = dict(read_B=sum(prod(shapes[t]) for t in candidate["inputs"]),
                      write_B=sum(prod(shapes[t]) for t in candidate["outputs"]), peak_B=peak)
    fields = ("read_B", "write_B", "peak_B")
    if not isinstance(values, dict) or any(type(values.get(k)) is not int or values[k] < 0 for k in fields):
        raise ValueError(f"Stage 2 invalid cost for {candidate['candidate_id']}: expected nonnegative byte counts")
    return {k: values[k] for k in fields}


@tracked_run
def analyze_local(definition, *, model_dir, adapter_digest, height, width, tile_h, tile_w,
                  fm_buffer_kb, exported, out_dir):
    adapter = load_adapter(model_dir, adapter_digest)
    try:
        profile = make_profile(definition, height, width, adapter)
        if exported is not None and exported != profile:
            raise ValueError("exported profile disagrees with local model definition")
    except ValueError as exc:
        reject_stage1(out_dir, definition.get("name") if isinstance(definition, dict) else None,
                      str(exc), kind="unsupported" if isinstance(exc, UnsupportedStructure) else "invalid",
                      module=getattr(exc, "module", None))
    write_json_atomic(out_dir / "profile.json", profile)
    modules = {m["id"]: m for m in profile["modules"]}
    ids = list(modules)
    neighbors = defaultdict(set)
    for edge in profile["dependencies"]:
        src, dst = edge["source"], edge["target"]
        neighbors[src].add(dst)
        neighbors[dst].add(src)

    def reject(members):
        for group in profile["atomic_groups"]:
            if set(group).intersection(members) and not set(group).issubset(members):
                return f"cuts atomic group {group}"
        # Every fused interval must be connected by internal dependencies.
        seen = {members[0]}
        included = set(members)
        frontier = list(seen)
        while frontier:
            adjacent = (neighbors[frontier.pop()] & included) - seen
            seen.update(adjacent)
            frontier.extend(adjacent)
        if len(seen) != len(members):
            return "disconnected modules"
        hook = getattr(adapter, "reject_segment", None)
        reason = hook(profile, members) if hook else None
        if reason is not None and (not isinstance(reason, str) or not reason):
            raise ValueError("reject_segment must return None or a nonempty reason")
        return reason

    candidates = screen_segments(profile, contiguous_segments(ids), out_dir, reject=reject)
    order = {mid: i for i, mid in enumerate(ids)}
    reachable = {0}
    for candidate in candidates:
        members = candidate["modules"]
        if order[members[0]] in reachable:
            reachable.add(order[members[-1]] + 1)
    if len(ids) not in reachable:
        raise ValueError("Stage 1: structural rules admit no complete partition; see stage1.json")
    shapes = {"input": profile["input_shape"],
              **{f"{mid}:0": m["output_shapes"][0] for mid, m in modules.items()}}
    paths = {0: ((0, 0, 0), [])}
    for candidate in candidates:
        members = candidate["modules"]
        start, end = order[members[0]], order[members[-1]] + 1
        if start not in paths:
            continue
        row = cost_segment(profile, candidate, modules, shapes, adapter, tile_h, tile_w)
        row["traffic_B"] = row["read_B"] + row["write_B"]
        assessment, = evaluate_segment_strategies([row], capacity_bytes=fm_buffer_kb * 1024,
                                                   peak_field="peak_B", traffic_field="traffic_B")
        if assessment.decision is not BufferDecision.FITS:
            continue
        (traffic, count, peak), path = paths[start]
        score = traffic + assessment.traffic_bytes, count + 1, max(peak, assessment.peak_bytes)
        if end not in paths or score < paths[end][0]:
            paths[end] = score, [*path, (candidate, row)]
    if len(ids) not in paths:
        raise ValueError("No complete local model partition fits the Stage 1 rules and Feature Map capacity")
    (traffic, _, peak), selected = paths[len(ids)]
    segments = []
    for candidate, row in selected:
        replay = cost_segment(profile, candidate, modules, shapes, adapter, tile_h, tile_w)
        if any(row[k] != v for k, v in replay.items()):
            raise ValueError(f"Selected cost changed during replay: {candidate['candidate_id']}")
        segments.append(dict(modules=candidate["modules"], **replay))
    return {"summary": dict(model_family="local", model_name=profile["model_name"],
                            input_shape=profile["input_shape"], tile_h=tile_h, tile_w=tile_w,
                            fm_buffer_kib=fm_buffer_kb, segments=segments,
                            stage4_activation_ema_B=traffic, stage4_peak_reserved_buffer_B=peak)}
