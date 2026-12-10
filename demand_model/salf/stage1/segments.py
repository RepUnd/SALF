"""Tile-independent module candidates and the tensors crossing each cut."""
from salf.profile import validate_profile
from common.sweep_cache import write_json_atomic


def contiguous_segments(ids):
    for end in range(1, len(ids) + 1):
        for start in range(end):
            members = ids[start:end]
            yield f"{members[0]}..{members[-1]}", members


def screen_segments(profile, proposals, out_dir, *, rejections=(), reject=None):
    """Model rules propose ordered, intact module groups; Stage 1 owns their cuts."""
    try:
        validate_profile(profile)
    except ValueError as exc:
        reject_stage1(out_dir, profile.get("model_name"), str(exc), kind="invalid")
    modules = {m["id"]: m for m in profile["modules"]}
    order = {name: i for i, name in enumerate(modules)}
    drivers = {}
    consumers = {}
    for edge in profile["dependencies"]:
        src, dst = edge["source"], edge["target"]
        source = (src, edge.get("source_output_index", 0))
        target = (dst, edge.get("target_input_index", 0))
        if (order[src] >= order[dst] or target in drivers
                or not 0 <= source[1] < len(modules[src]["output_shapes"])
                or not 0 <= target[1] < len(modules[dst]["input_shapes"])):
            reject_stage1(out_dir, profile["model_name"], f"invalid dependency: {edge}", kind="invalid")
        drivers[target] = source
        consumers.setdefault(source, []).append(dst)

    candidates = []
    rejected = list(rejections)
    for name, members in proposals:
        included = set(members)
        if not members or len(included) != len(members) or not included <= modules.keys():
            reject_stage1(out_dir, profile["model_name"], f"invalid modules in {name}: {members}", kind="invalid")
        try:
            reason = reject(members) if reject else None
        except ValueError as exc:
            reject_stage1(out_dir, profile["model_name"], str(exc), kind="invalid")
        if reason:
            rejected.append(dict(candidate_id=name, modules=members, reason=reason))
            continue
        inputs, outputs = [], []
        for member in members:
            for port in range(len(modules[member]["input_shapes"])):
                source = drivers.get((member, port))
                if source is None:
                    # A model input can feed multiple local-model consumers.
                    tensor = modules[member].get("external_inputs", {}).get(str(port),
                                f"input@{member}:{port}")
                elif source[0] not in included:
                    tensor = f"{source[0]}:{source[1]}"
                else:
                    continue
                if tensor not in inputs:
                    inputs.append(tensor)
            for port in range(len(modules[member]["output_shapes"])):
                targets = consumers.get((member, port), [])
                if not targets or any(target not in included for target in targets):
                    outputs.append(f"{member}:{port}")
        candidates.append(dict(candidate_id=name, modules=members, inputs=inputs, outputs=outputs))
    write_json_atomic(out_dir / "stage1.json", dict(
        schema_version=1, model=profile["model_name"], status="complete",
        candidates=candidates, rejections=rejected))
    return candidates


def reject_stage1(out_dir, model, reason, *, kind, module=None):
    write_json_atomic(out_dir / "stage1.json", dict(
        schema_version=1, model=model, status=kind, module=module,
        reason=reason, candidates=[]))
    raise ValueError(f"Stage 1 {kind}: {reason}")
