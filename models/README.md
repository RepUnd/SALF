# Model directories

Use `--model-dir PATH` for bundled and custom models. Each directory supplies a `model.json`. You can copy the complete directory outside the repository and select it under a new name.

The bundled YOLOv8n, EDSR ×2 and ResNet50 directories set `"pipeline": "adapter"` in their manifests. SALF loads their trusted `adapter.py` and calls `run(args, source, model_dir, height, width, definition)` for profile export or analysis. The adapter receives the selected directory and manifest so it can locate its profiles or cost tables. These models use their own graph and cost implementations. [YOLOv8n example](yolov8/yolov8n/README.md) · [EDSR ×2 example](edsr/edsr_x2/README.md)

See each family guide for its evaluated model and other variants: [YOLOv8](yolov8/README.md), [EDSR](edsr/README.md), and [ResNet](resnet/README.md).

## Model profiling workflow

Run the commands below from the SALF repository root using the [analysis environment](../README.md#set-up-the-analysis-environment). To check a declarative model at a given input resolution, run:

```bash
python models/check_profile.py --model-dir models/example_residual --resolution 32x48
```

The precheck reports a structural error or a missing shape rule when it detects one. A passing profile can still connect an input to the wrong tensor of the same shape. Verify each input against the upstream graph, especially at residual additions and concatenations. [Stage 1 diagnostics](../demand_model/salf/stage1/README.md#interpret-the-result)

1. **Identify the model.** Record the upstream source and revision, architecture variant, input layout and resolution, and the activation precision assumed for traffic. Document any folded or excluded operations so readers can map SALF module IDs back to the source.
2. **Choose how to obtain the graph.** If the architecture and shapes follow from the model definition, describe its operations and tensor connections statically. If execution determines the graph, capture a representative forward pass with the model's framework and record the input and execution mode. A trace covers the path that input exercised. The model guide should list the packages needed to generate the profile separately from those needed to analyze it.

   | Model | How SALF obtains the profile | Environment for profile generation |
   | --- | --- | --- |
   | YOLOv8n | Reuse a bundled resolution profile, or export a new one from a local checkpoint using a forward pass. | Standard library for bundled profiles. For checkpoint export, use the Python 3.10 environment in the [YOLOv8n guide](yolov8/yolov8n/README.md#export-a-profile-for-another-resolution). |
   | EDSR ×2 | Construct the baseline graph and infer shapes from the low-resolution input using the architecture adapter. | Standard library. See the [pinned upstream definition and variant](edsr/edsr_x2/README.md#model-source). |
   | ResNet50 | Reuse the folded 224 × 224 graph and recorded segment costs. | Standard library. [ResNet50 guide](resnet/resnet50/README.md) |
   | Declarative custom model | Describe modules and their ordered inputs in `model.json`. Supply shape and cost rules for additional operators. | Standard library for the [residual example](example_residual/README.md). Document any dependencies your adapter imports. |

3. **Export and check one profile.** Use `--model-dir DIR --resolution HEIGHTxWIDTH --export-profile FILE`. Compare the exported modules, dependencies and tensor shapes with the upstream graph for that input. Check operations that a layer list alone can miss, such as residual additions and concatenations. For EDSR ×2, check both inputs to the global residual addition and the doubling of height and width at the output. For a model with multiple output branches, check each branch.
4. **Analyze that profile and record a reference run.** Pass the exported file to the same directory with `--profile FILE`. Record the tile dimensions, buffer capacity, external Feature Map reads and writes in Byte/frame, and peak buffer in Byte. Use the same profile when varying tile or buffer size. Generate a matching profile when changing the architecture or input resolution.

From the repository root, the following commands exercise the full workflow for the custom example. Use each bundled model's guide for its reference resolution, tile and buffer.

```bash
python run_salf.py --model-dir models/example_residual --resolution 32x48 --export-profile runs/profiles/residual.json
python models/check_profile.py --model-dir models/example_residual --profile runs/profiles/residual.json
python run_salf.py --model-dir models/example_residual --profile runs/profiles/residual.json --tile-h 8 --tile-w 8 --fm-buffer-kib 2 --out-dir runs/residual_reference
python inspect_run.py runs/residual_reference
```

## Add a declarative model

From the SALF repository root, copy `models/example_residual/model.json` into a new directory such as `models/my_model/`. The `--model-dir` option loads the directory directly and also accepts a path outside the repository. [Example model.json](example_residual/model.json)

Run the copied example before editing it to check your setup:

```bash
python run_salf.py --model-dir models/my_model --resolution 32x48 --tile-h 8 --tile-w 8 --fm-buffer-kib 2 --out-dir runs/my_model
python inspect_run.py runs/my_model
```

Then edit the copied `model.json` to describe your network. Run the precheck with your directory and input resolution, and repeat the analysis with your tile dimensions, buffer capacity and a new output directory. If the precheck reports a missing operator rule, see [Extend the model rules](#extend-the-model-rules).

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

For the bundled model commands and assumptions, see the [YOLOv8n guide](yolov8/yolov8n/README.md) and [EDSR ×2 guide](edsr/edsr_x2/README.md).
