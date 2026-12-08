# Residual model example

Run the bundled example from the SALF repository root. To define your own model, follow the [local model guide](../README.md).

```bash
python run_salf.py --model-dir models/example_residual --resolution 32x48 --tile-h 8 --tile-w 8 --fm-buffer-kb 2 --out-dir runs/local_residual
python inspect_run.py runs/local_residual
```

The example reads 4,608 Byte and writes 12,288 Byte per frame. The selected fused segment reserves 1,728 Byte for one tile. The report is in `summary.json`. Open `stage1.json` for all structural candidates, tensor inputs and outputs, and rejected cuts. Stage 1 depends on the graph and resolution and can be compared across different tile or buffer settings. For a reusable profile use `--export-profile FILE`, then replace `--resolution` with `--profile FILE` when running with the same model directory.

## Add a local rule

An optional `adapter.py` next to `model.json` is loaded as Python code when you explicitly select that directory. Use trusted local code. The following example adds a shape-preserving unary `Clamp` and its explicit tile schedule. It restricts Clamp to standalone execution so the cost rule also covers every eligible segment containing Clamp.

```python
from math import prod


def output_shape(module, input_shapes):
    if module["type"] == "Clamp":
        if len(input_shapes) != 1:
            raise ValueError("Clamp requires one input")
        return list(input_shapes[0])
    return None


def reject_segment(profile, members):
    if len(members) > 1 and any(
        m["id"] in members and m["module_type"] == "Clamp" for m in profile["modules"]
    ):
        return "Clamp is registered for standalone execution"
    return None


def cost_segment(profile, candidate, tile_h, tile_w):
    members = candidate["modules"]
    module = next(m for m in profile["modules"] if m["id"] == members[0])
    if len(members) == 1 and module["module_type"] == "Clamp":
        shape = module["output_shapes"][0]
        _, channels, height, width = shape
        tile_bytes = channels * min(tile_h, height) * min(tile_w, width)
        return dict(read_B=prod(shape), write_B=prod(shape), peak_B=2 * tile_bytes)
    return None
```

Try replacing `"type": "ReLU"` with `"type": "Clamp"` in the example. Run the same command first without the adapter and then with it. A missing structure rule identifies the module in Stage 1. A recognized custom operator with no applicable cost rule raises a Stage 2 error. A capacity failure means the selected tile and buffer admit no complete partition. Cost hooks must be deterministic and return nonnegative integer byte counts for the entire candidate, including its boundary tensors.
