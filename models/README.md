# Add a local model

From the SALF repository root, copy `models/example_residual/model.json` into a new directory such as `models/my_model/`. Edit the model name, input channels and modules to describe your network. The `--model-dir` option loads the directory directly and also accepts a path outside the repository. [Example model.json](example_residual/model.json)

Run the copied example before editing it to check your setup:

```bash
python run_salf.py --model-dir models/my_model --resolution 32x48 --tile-h 8 --tile-w 8 --fm-buffer-kb 2 --out-dir runs/my_model
python inspect_run.py runs/my_model
```

Inspect `stage1.json` in the run directory to check candidate boundaries and rejected cuts. For a completed run, `summary.json` contains the selected segments, external Feature Map traffic and peak buffer usage. [Expected results for the example](example_residual/README.md)

## Model description

Use schema version 1, a name, a positive input channel count and a topologically ordered list of modules. Each module needs a unique identifier, an operator type and an ordered list of inputs. The reserved name `input` denotes the single network input. Each module produces one tensor. The last module supplies the single network output. The local descriptor uses batch-one NCHW, INT8 activations and height × width input resolution. Built-in YOLOv8n and EDSR ×2 use their own architecture and cost rules.

| Local operator | Inputs | Output |
| --- | --- | --- |
| `Conv1x1` | One tensor, positive `out_channels` | Stride-one pointwise convolution, same spatial size |
| `ReLU` | One tensor | Same shape |
| `Add` | Two tensors of equal shape | Same shape |

Every module is indivisible. To keep multiple modules together, add e.g. `"atomic_groups": [["activation", "sum"]]` to the top-level JSON. Stage 1 enumerates contiguous intervals in the declared order, requires internal connectivity and records cuts through atomic groups. An external dependency remains available across a cut, including a residual input. In candidate reports `stem:0` means output port zero of `stem`.

Under the built-in pointwise schedule, a segment reads each distinct external input and writes each required output once per frame. Each input and each produced tensor has its own tile slot, reserved until the segment completes. Edge tiles are clipped. The buffer assessment counts Feature Maps; weights are separately provisioned. Among admitted partitions the local runner minimizes traffic, then segment count, then peak reservation. It re-evaluates selected segments for the report.

## Extend the model rules

For an additional operator, place an `adapter.py` alongside `model.json`. Stage 1 uses `output_shape` to recognize the operator and determine its output shape. The optional `reject_segment` hook can exclude specific module groups. Stage 2 uses `cost_segment` when a candidate needs custom read, write and peak-buffer estimates. The example guide includes a complete adapter and the expected behavior when a rule is missing. [Clamp adapter example](example_residual/README.md#add-a-local-rule)

For the bundled model commands and assumptions, see the [YOLOv8n guide](yolov8n/README.md) and [EDSR ×2 guide](edsr_x2/README.md).
