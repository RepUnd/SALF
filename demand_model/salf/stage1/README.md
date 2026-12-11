# Stage 1 profile precheck

Run `models/check_profile.py` from the repository root before implementing a new module rule or starting an analysis. It reads the selected model definition and checks its structural profile. It takes no tile or buffer parameters and writes no run files. Select a trusted model directory because the command loads its Python adapter.

## Check an existing profile

```bash
python models/check_profile.py --model-dir models/yolov8/yolov8n --profile models/yolov8/yolov8n/profiles/yolov8n_640_640_fused.json
python models/check_profile.py --model-dir models/edsr/edsr_x2 --profile models/edsr/edsr_x2/profiles/edsr_x2_1080x1920.json
```

For a new YOLO module, use a detailed profiler JSON that includes the new module and its layer records. The check uses the same registered templates as YOLOv8n analysis, reports failing modules by ID and type, and prints the reason and layer path when available. For an unregistered module it lists the recorded child paths and types. These records help locate missing rules; layer order alone cannot establish internal connections or fusion legality. After module screening passes, the check builds the operation graph. EDSR uses the analysis pipeline's comparison against the supported baseline graph.

## Check a custom model before exporting a profile

```bash
python models/check_profile.py --model-dir models/example_residual --resolution 32x48
```

Replace the directory with your model directory to check its `model.json` and optional shape rules. A failure such as `sum (WeightedAdd): missing output_shape rule for WeightedAdd` identifies the module and missing rule. Once an exported local profile exists, use `--profile FILE` to compare it with the definition at that input shape. A model that supplies its entire pipeline through an adapter can expose `check_profile(profile, source)`; return normally on success or raise `ValueError` with the reason.

## Interpret the result

A successful check prints `Profile check passed` and exits with code 0. A failed profile check prints a reason to standard error and exits with code 1. Correct the profile if its shapes or connections disagree with the model, or implement the missing rule if the recorded model is accurate. Run the same command again after the correction.

A pass confirms that the selected model's rules recognize the profile structure.

## How Stage 1 finds fusion candidates after precheck

Run the analysis to have Stage 1 automatically evaluate groups of modules. For the residual example above, use:

```bash
python run_salf.py --model-dir models/example_residual --resolution 32x48 --tile-h 8 --tile-w 8 --fm-buffer-kib 2 --out-dir runs/residual_reference
```

The model determines which groups Stage 1 examines:

- **Declarative custom models** enumerate contiguous groups in the declared execution order. Each group must be internally connected, keep atomic groups intact and pass any `reject_segment` rule supplied by its adapter.
- **YOLOv8n** proposes groups using registered patterns for linear chains, neck branches and the Detect head. When adding a module that introduces a new branch pattern, check that the candidate generator also proposes the intended group.

Open `runs/residual_reference/stage1.json`. The `candidates` entries list the modules and their boundary `inputs` and `outputs`. For example, in the group containing `stem` and `activation`, both outputs cross the boundary because the later `sum` consumes both. The `rejections` entries give reasons for rejected proposals. A group the model never proposed can be absent from both lists.

Stage 2 evaluates candidate costs against the tile and buffer configuration. Stage 3 selects a complete partition from the feasible configurations. See the [model analysis workflow](../../../models/README.md#model-profiling-workflow) for the resulting traffic and buffer reports.
