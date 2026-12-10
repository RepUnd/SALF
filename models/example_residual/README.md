# Residual model example

The bundled [model.json](model.json) defines three modules: `stem` (Conv1x1), `activation` (ReLU) and `sum` (Add). The last module adds the outputs of `activation` and `stem`. SALF provides the rules for all three operators. Run the example from the repository root. To define your own model, follow the [local model guide](../README.md).

```bash
python run_salf.py --model-dir models/example_residual --resolution 32x48 --tile-h 8 --tile-w 8 --fm-buffer-kib 2 --out-dir runs/local_residual
python inspect_run.py runs/local_residual
```

The example reads 4,608 Byte and writes 12,288 Byte per frame. The selected fused segment reserves 1,728 Byte for one tile. The report is in `summary.json`. Open `stage1.json` for all structural candidates, tensor inputs and outputs, and rejected cuts. Stage 1 depends on the graph and resolution and can be compared across different tile or buffer settings. For a reusable profile use `--export-profile FILE`, then replace `--resolution` with `--profile FILE` when running with the same model directory.

## Add a local rule

To try an optional extension, copy `model.json` into a new directory such as `models/my_clamp/`. In the copy, change the type of `activation` from `ReLU` to `Clamp`. Save the Python below as `models/my_clamp/adapter.py`. SALF loads this file when you select the copied directory, so use trusted code. The adapter defines the output shape and tile schedule for `Clamp`. It restricts Clamp to standalone execution so the cost rule also covers every eligible segment containing Clamp.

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

Run the extended example from the repository root:

```bash
python run_salf.py --model-dir models/my_clamp --resolution 32x48 --tile-h 8 --tile-w 8 --fm-buffer-kib 2 --out-dir runs/my_clamp
```
A missing structure rule identifies the module in Stage 1. A recognized custom operator with no applicable cost rule raises a Stage 2 error. A capacity failure means the selected tile and buffer admit no complete partition. Cost hooks must be deterministic and return nonnegative integer byte counts for the entire candidate, including its boundary tensors.
