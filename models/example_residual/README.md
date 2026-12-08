# Define a local model

Copy this directory anywhere, edit `model.json`, then run the command from the SALF repository root.

```bash
python run_salf.py --model-dir models/example_residual --resolution 32x48 --tile-h 8 --tile-w 8 --fm-buffer-kb 2 --out-dir runs/local_residual
python inspect_run.py runs/local_residual
```

The example reads 4,608 Byte and writes 12,288 Byte per frame. The selected fused segment reserves 1,728 Byte for one tile. The report is in `summary.json`. Open `stage1.json` for all structural candidates, tensor inputs and outputs, and rejected cuts. Stage 1 depends on the graph and resolution and can be compared across different tile or buffer settings. For a reusable profile use `--export-profile FILE`, then replace `--resolution` with `--profile FILE` when running with the same model directory.

## Model description

Use schema version 1, a name, a positive input channel count and a topologically ordered list of modules. Each module needs a unique identifier, an operator type and an ordered list of inputs. The reserved name `input` denotes the single network input. Each module produces one tensor. The last module supplies the single network output. The local descriptor uses batch-one NCHW, INT8 activations and height × width input resolution. Built-in YOLOv8n and EDSR ×2 use their own architecture and cost rules.

| Local operator | Inputs | Output |
| --- | --- | --- |
| `Conv1x1` | One tensor, positive `out_channels` | Stride-one pointwise convolution, same spatial size |
| `ReLU` | One tensor | Same shape |
| `Add` | Two tensors of equal shape | Same shape |

Every module is indivisible. To keep multiple modules together, add e.g. `"atomic_groups": [["activation", "sum"]]` to the top-level JSON. Stage 1 enumerates contiguous intervals in the declared order, requires internal connectivity and records cuts through atomic groups. An external dependency remains available across a cut, including a residual input. In candidate reports `stem:0` means output port zero of `stem`.

Under the built-in pointwise schedule, a segment reads each distinct external input and writes each required output once per frame. Each input and each produced tensor has its own tile slot, reserved until the segment completes. Edge tiles are clipped. The buffer assessment counts Feature Maps; weights are separately provisioned. Among admitted partitions the local runner minimizes traffic, then segment count, then peak reservation. It re-evaluates selected segments for the report.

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
